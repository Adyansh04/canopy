/**
 * @file object_fusion.cpp
 * @brief Matching each frame's detections to the mapped objects, and absorbing them.
 */

#include <algorithm>
#include <cmath>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{

using detail::shiftedKey;
using detail::thinned;

double
ObjectMap::overlap(const std::vector<std::uint64_t>& from, const std::vector<std::uint64_t>& into)
{
    if (from.empty() || into.empty())
    {
        return 0.0;
    }
    // A sample is plenty to measure a fraction, and keeps big furniture cheap.
    const std::vector<std::uint64_t> sample = thinned(from, 600);
    int                              near   = 0;
    for (const std::uint64_t key : sample)
    {
        // Its own voxel first: most samples of a match are in it.
        bool found = std::binary_search(into.begin(), into.end(), key);
        for (int dx = -1; dx <= 1 && !found; ++dx)
        {
            for (int dy = -1; dy <= 1 && !found; ++dy)
            {
                for (int dz = -1; dz <= 1 && !found; ++dz)
                {
                    found =
                        std::binary_search(into.begin(), into.end(), shiftedKey(key, dx, dy, dz));
                }
            }
        }
        near += static_cast<int>(found);
    }
    return static_cast<double>(near) / static_cast<double>(sample.size());
}

double ObjectMap::proximity(const Lifted& detection, const MappedObject& object) const
{
    const Eigen::Vector2d offset   = detection.centroid.head<2>() - object.box_centre;
    const double          c        = std::cos(object.box_yaw);
    const double          s        = std::sin(object.box_yaw);
    const double          along    = (c * offset.x()) + (s * offset.y());
    const double          across   = (-s * offset.x()) + (c * offset.y());
    const double          dx       = std::max(0.0, std::abs(along) - (0.5 * object.box_size.x()));
    const double          dy       = std::max(0.0, std::abs(across) - (0.5 * object.box_size.y()));
    const double          dz       = detection.centroid.z() < object.z_min ?
                                         object.z_min - detection.centroid.z() :
                                         std::max(0.0, detection.centroid.z() - object.z_max);
    const double          distance = std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
    return std::max(0.0, 1.0 - (distance / params_.position_tolerance));
}

double ObjectMap::similarity(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.empty() || a.size() != b.size())
    {
        return -1.0;
    }
    double dot = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        dot += static_cast<double>(a[i]) * b[i];
    }
    return dot;
}

void ObjectMap::absorb(
    MappedObject& object, const Lifted& detection, const MaskInput& mask, const FrameInput& frame,
    MaskOutcome& outcome)
{
    object.votes[mask.label] += mask.score;
    if (!mask.embedding.empty())
    {
        if (object.embedding.size() != mask.embedding.size())
        {
            object.embedding       = mask.embedding;
            object.embedding_count = 1;
        }
        else
        {
            const auto count = static_cast<float>(object.embedding_count);
            double     norm  = 0.0;
            for (std::size_t i = 0; i < object.embedding.size(); ++i)
            {
                object.embedding[i] =
                    ((object.embedding[i] * count) + mask.embedding[i]) / (count + 1.0F);
                norm += static_cast<double>(object.embedding[i]) * object.embedding[i];
            }
            const auto scale = static_cast<float>(1.0 / std::max(std::sqrt(norm), 1e-9));
            for (float& value : object.embedding)
            {
                value *= scale;
            }
            ++object.embedding_count;
        }
    }

    std::vector<std::uint64_t> merged;
    merged.reserve(object.voxels.size() + detection.voxels.size());
    std::set_union(
        object.voxels.begin(),
        object.voxels.end(),
        detection.voxels.begin(),
        detection.voxels.end(),
        std::back_inserter(merged));
    object.voxels   = thinned(merged, static_cast<std::size_t>(params_.max_voxels));
    object.top_seen = object.top_seen || detection.top_seen;

    if (object.observations == 0)
    {
        object.first_seen = frame.stamp;
        // Where the base stood: a second look stands the base there, and on a long robot the
        // camera is half a body nearer the object.
        object.seen_from =
            frame.base_from_map ?
                Eigen::Vector2d(frame.base_from_map->inverse().translation().head<2>()) :
                Eigen::Vector2d(frame.map_from_camera.translation().head<2>());
    }
    // Two cameras of one render, or two masks of one frame, are one sighting: confirming wants a
    // second look.
    if (object.observations == 0 ||
        isNewSighting(object.sighting_stamps, frame.stamp, params_.sighting_gap_s))
    {
        ++object.observations;
        recordSighting(object.sighting_stamps, frame.stamp);
    }
    object.last_seen = std::max(object.last_seen, frame.stamp);
    object.misses    = 0;
    object.state     = ObjectState::kActive;

    // Big, central and whole beats small, peripheral or cut off by the frame edge.
    const Intrinsics& k          = frame.intrinsics;
    const double      centre_u   = mask.x + (0.5 * mask.width);
    const double      centre_v   = mask.y + (0.5 * mask.height);
    const double      centrality = CoverageMap::edgeWeight(
        (centre_u - k.cx) / (0.5 * k.width),
        (centre_v - k.cy) / (0.5 * k.height));
    const bool clipped = mask.x <= 1 || mask.y <= 1 || mask.x + mask.width >= k.width - 1 ||
                         mask.y + mask.height >= k.height - 1;
    const double view_score = static_cast<double>(mask.width) * mask.height * centrality *
                              (clipped ? params_.clipped_view : 1.0) * mask.score;
    if (view_score > object.best_view_score)
    {
        object.best_view_score = view_score;
        outcome.best_view      = true;
    }
    refreshShape(object);
}

std::vector<MaskOutcome>
ObjectMap::integrate(const std::vector<MaskInput>& masks, const FrameInput& frame)
{
    ++version_;
    ++frames_;
    std::vector<std::optional<Lifted>> lifted;
    lifted.reserve(masks.size());
    for (const MaskInput& mask : masks)
    {
        lifted.push_back(lift(mask, frame));
    }

    struct Pair
    {
        double      score;
        std::size_t mask;
        std::size_t object;
    };
    std::vector<Pair> pairs;
    for (std::size_t m = 0; m < masks.size(); ++m)
    {
        if (!lifted[m])
        {
            continue;
        }
        const Lifted& detection = *lifted[m];
        for (std::size_t o = 0; o < objects_.size(); ++o)
        {
            const MappedObject& object = objects_[o];
            if (object.state == ObjectState::kRemoved)
            {
                continue;
            }
            const double reach = params_.match_radius + (0.5 * object.box_size.maxCoeff());
            if ((object.centroid - detection.centroid).head<2>().norm() > reach)
            {
                continue;
            }
            const double shared = overlap(detection.voxels, object.voxels);
            float        total  = 0.0F;
            for (const auto& [label, weight] : object.votes)
            {
                total += weight;
            }
            const auto   vote        = object.votes.find(masks[m].label);
            const double label_share = vote == object.votes.end() || total <= 0.0F ?
                                           0.0 :
                                           static_cast<double>(vote->second) / total;
            const double geometric =
                std::max(shared, label_share > 0.0 ? proximity(detection, object) : 0.0);
            const double cosine   = similarity(masks[m].embedding, object.embedding);
            const double semantic = std::max(
                label_share,
                std::clamp((cosine - params_.embedding_floor) / params_.embedding_span, 0.0, 1.0));
            const double score =
                (params_.geometry_weight * geometric) + (params_.semantic_weight * semantic);
            // Overlap alone decides only between comparable sizes: a mug's few voxels all sit
            // within a voxel of the table top it stands on.
            const bool strong =
                shared >= params_.strong_overlap &&
                static_cast<double>(detection.voxels.size()) >=
                    params_.strong_share * static_cast<double>(object.voxels.size());
            // Without a shared label only a close embedding makes them one kind of thing:
            // overlap alone would put a book on a shelf into the shelf whose mask took it in.
            const bool kin = label_share > 0.0 || cosine >= params_.kin_similarity;
            if ((kin && score >= params_.min_match && geometric >= params_.min_geometric) || strong)
            {
                pairs.push_back({ score + (strong ? 1.0 : 0.0), m, o });
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        return a.score > b.score;
    });

    std::vector<MaskOutcome> outcomes(masks.size());
    std::vector<bool>        object_taken(objects_.size(), false);
    std::vector<bool>        mask_taken(masks.size(), false);
    for (const Pair& pair : pairs)
    {
        if (mask_taken[pair.mask] || object_taken[pair.object])
        {
            continue;
        }
        mask_taken[pair.mask]      = true;
        object_taken[pair.object]  = true;
        MappedObject& object       = objects_[pair.object];
        outcomes[pair.mask].object = object.id;
        absorb(object, *lifted[pair.mask], masks[pair.mask], frame, outcomes[pair.mask]);
    }
    for (std::size_t m = 0; m < masks.size(); ++m)
    {
        if (mask_taken[m] || !lifted[m] || masks[m].score < params_.min_score)
        {
            continue;
        }
        MappedObject object;
        object.id          = next_id_++;
        outcomes[m].object = object.id;
        absorb(object, *lifted[m], masks[m], frame, outcomes[m]);
        objects_.push_back(std::move(object));
    }

    std::vector<int> matched;
    for (const MaskOutcome& outcome : outcomes)
    {
        if (outcome.object != 0)
        {
            matched.push_back(outcome.object);
        }
    }
    checkAbsence(frame, matched);
    if (params_.merge_every > 0 && frames_ % params_.merge_every == 0)
    {
        // Merge first: two glimpses of one object confirm each other, where pruning first would
        // drop the older before the newer could join it.
        mergeDuplicates();
        pruneUnconfirmed(frame.stamp);
    }
    relateSupports();
    noteChanges(frame.stamp);
    return outcomes;
}

}  // namespace canopy
