/**
 * @file object_cleanup.cpp
 * @brief Merging duplicates, pruning glimpses that never came back, and the clean-up pass.
 */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <limits>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{

using detail::thinned;
using detail::touching;

namespace
{

/// Whether the smaller footprint's centre lies within the larger, whatever their heights: a bed's
/// legs seen alone sit under it, too low to touch it.
bool nested(const MappedObject& a, const MappedObject& b)
{
    const bool a_smaller = a.box_size.prod() <= b.box_size.prod();
    return detail::within((a_smaller ? b : a).box(), (a_smaller ? a : b).box_centre);
}

/// Longest side of the axis-aligned box around both footprints.
double jointExtent(const MappedObject& a, const MappedObject& b)
{
    Eigen::Vector2d low  = Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector2d high = -low;
    for (const MappedObject* object : { &a, &b })
    {
        for (const Eigen::Vector2d& corner : corners(object->box()))
        {
            low  = low.cwiseMin(corner);
            high = high.cwiseMax(corner);
        }
    }
    return (high - low).maxCoeff();
}

/// Whether @p old was looked for since it was last seen, most of its place in view, and not found
/// there, and @p found turned up only after that sighting: they are no two ends of one thing.
bool leftBehind(const MappedObject& old, const MappedObject& found)
{
    constexpr float kMostly = 0.5F;
    return found.first_seen > old.last_seen && old.look.stamp > old.last_seen &&
           old.look.shown >= kMostly;
}

}  // namespace

void ObjectMap::mergeInto(MappedObject& keep, MappedObject& drop) const
{
    keep.top_seen = keep.top_seen || drop.top_seen;
    for (const auto& [label, weight] : drop.votes)
    {
        keep.votes[label] += weight;
    }
    if (!drop.embedding.empty() && drop.embedding.size() == keep.embedding.size())
    {
        const auto a    = static_cast<float>(keep.embedding_count);
        const auto b    = static_cast<float>(drop.embedding_count);
        double     norm = 0.0;
        for (std::size_t i = 0; i < keep.embedding.size(); ++i)
        {
            keep.embedding[i] = ((keep.embedding[i] * a) + (drop.embedding[i] * b)) / (a + b);
            norm += static_cast<double>(keep.embedding[i]) * keep.embedding[i];
        }
        const auto scale = static_cast<float>(1.0 / std::max(std::sqrt(norm), 1e-9));
        for (float& value : keep.embedding)
        {
            value *= scale;
        }
        keep.embedding_count += drop.embedding_count;
    }
    else if (keep.embedding.empty())
    {
        keep.embedding       = drop.embedding;
        keep.embedding_count = drop.embedding_count;
    }
    for (const Embedding& view : drop.views)
    {
        absorbLook(keep, view);
    }
    keep.colour = drop.colour && (!keep.colour || drop.best_view_score > keep.best_view_score) ?
                      drop.colour :
                      keep.colour;
    std::vector<std::uint64_t> merged;
    std::set_union(
        keep.voxels.begin(),
        keep.voxels.end(),
        drop.voxels.begin(),
        drop.voxels.end(),
        std::back_inserter(merged));
    keep.voxels = thinned(merged, static_cast<std::size_t>(params_.max_voxels));
    keep.whole  = keep.whole || drop.whole;
    // Two fragments of one instant, one per camera, are still one sighting.
    const bool one_instant = keep.last_seen - keep.first_seen < params_.sighting_gap_s &&
                             drop.last_seen - drop.first_seen < params_.sighting_gap_s &&
                             std::abs(keep.first_seen - drop.first_seen) < params_.sighting_gap_s;
    keep.observations += one_instant ? 0 : drop.observations;
    for (const double stamp : drop.sighting_stamps)
    {
        recordSighting(keep.sighting_stamps, stamp);
    }
    // A look at a piece of it is a look at it: what a still camera saw of either is confirmed.
    keep.still_seen = keep.still_seen || drop.still_seen;
    keep.sources |= drop.sources;
    if (drop.existence.lastDetected() > keep.existence.lastDetected())
    {
        keep.existence = drop.existence;
    }
    keep.first_seen      = std::min(keep.first_seen, drop.first_seen);
    keep.last_seen       = std::max(keep.last_seen, drop.last_seen);
    keep.best_view_score = std::max(keep.best_view_score, drop.best_view_score);
    if (keep.may_be.empty())
    {
        keep.may_be = drop.may_be;
    }
    if (keep.expected.empty())
    {
        keep.expected = drop.expected;
    }
    // What an operator said about either survives the merge.
    if (keep.name.empty() || (drop.operator_named && !keep.operator_named))
    {
        keep.name           = drop.name;
        keep.caption        = drop.caption;
        keep.other_names    = drop.other_names;
        keep.operator_named = drop.operator_named;
    }
    if (keep.operator_label.empty())
    {
        keep.operator_label = drop.operator_label;
    }
    keep.checked = keep.checked || drop.checked;
    refreshShape(keep);
}

void ObjectMap::noteNeighbours(std::span<const Observation> observations, const FusionOutcome& fused)
{
    // A mask over this share of an object is over all of it: within the voxel of slack overlap()
    // allows, one over a small neighbour reaches two thirds.
    constexpr double kCovered = 0.8;
    const auto       covers   = [&](std::size_t mask, const std::vector<std::uint64_t>& voxels) {
        return overlap(voxels, detections_[mask].voxels, kCovered) >= kCovered;
    };
    const auto mask_of = [&](int id) {
        return static_cast<std::size_t>(std::distance(
            fused.outcomes.begin(),
            std::ranges::find(fused.outcomes, id, &ObservationOutcome::object)));
    };
    // One mask over all of another that has none of its own: what looked like two is one.
    for (auto& [pair, frames] : apart_)
    {
        const std::size_t   first  = mask_of(pair.first);
        const std::size_t   second = mask_of(pair.second);
        const bool          one = (first == observations.size()) != (second == observations.size());
        const MappedObject* hidden =
            one ?
                std::as_const(*this).find(first == observations.size() ? pair.first : pair.second) :
                nullptr;
        if (frames > 0 && hidden != nullptr && covers(std::min(first, second), hidden->voxels))
        {
            --frames;
        }
    }
    for (std::size_t m = 0; m < observations.size(); ++m)
    {
        for (std::size_t n = m + 1; n < observations.size(); ++n)
        {
            const int a = fused.outcomes[m].object;
            const int b = fused.outcomes[n].object;
            if (a == 0 || b == 0 || a == b || observations[m].source != observations[n].source ||
                observations[m].stamp != observations[n].stamp ||
                observations[m].label != observations[n].label)
            {
                continue;
            }
            const std::pair pair{ std::min(a, b), std::max(a, b) };
            if (const auto known = apart_.find(pair);
                known != apart_.end() && known->second == kMostFrames)
            {
                continue;
            }
            // Only what stands this close could merge, or pass for a piece of the other (glimpses).
            const MappedObject* one   = std::as_const(*this).find(a);
            const MappedObject* other = std::as_const(*this).find(b);
            if (one != nullptr && other != nullptr &&
                detail::footprintsMeet(one->box(), other->box(), neighbourGap()) &&
                !covers(m, detections_[n].voxels) && !covers(n, detections_[m].voxels))
            {
                int& frames = apart_[pair];
                frames      = std::min(frames + 1, kMostFrames);
            }
        }
    }
}

bool ObjectMap::seenApart(const MappedObject& a, const MappedObject& b) const
{
    // A table's two ends either side of a chair are two masks of one table.
    if (isSupport(a.label()))
    {
        return false;
    }
    const auto found = apart_.find({ std::min(a.id, b.id), std::max(a.id, b.id) });
    return found != apart_.end() && found->second > 0;
}

bool ObjectMap::mayBeEnds(const MappedObject& a, const MappedObject& b) const
{
    // What was measured whole has no part that stands apart.
    return !a.whole && !b.whole && a.state != ObjectState::kRemoved &&
           b.state != ObjectState::kRemoved && isSupport(a.label()) && a.label() == b.label() &&
           touching(a, b, params_.support_merge_gap) &&
           jointExtent(a, b) <= params_.max_merged_extent &&
           !open_between_.contains(std::minmax(a.id, b.id));
}

void ObjectMap::restoreOpenBetween(std::set<std::pair<int, int>> pairs)
{
    ++version_;
    open_between_ = std::move(pairs);
}

int ObjectMap::mergeDuplicates()
{
    ++version_;
    const auto forgotten = [this](const std::pair<int, int>& pair) {
        return !knows(pair.first) || !knows(pair.second);
    };
    std::erase_if(apart_, [&](const auto& entry) { return forgotten(entry.first); });
    std::erase_if(open_between_, forgotten);
    int merged = 0;
    for (std::size_t i = 0; i < objects_.size(); ++i)
    {
        for (std::size_t j = i + 1; j < objects_.size(); ++j)
        {
            MappedObject& a = objects_[i];
            MappedObject& b = objects_[j];
            // Two objects an operator labelled were told apart on purpose, as a split leaves them.
            // One whose place is a guess is found there by a look, not by what it is near.
            if (a.state == ObjectState::kRemoved || b.state == ObjectState::kRemoved ||
                a.guess() != nullptr || b.guess() != nullptr ||
                (!a.operator_label.empty() && !b.operator_label.empty()))
            {
                continue;
            }
            const bool same = a.label() == b.label();
            if (!same && !(similarity(a.embedding, b.embedding) >= params_.kin_similarity))
            {
                continue;
            }
            if (seenApart(a, b) ||
                told_apart_.contains({ std::min(a.id, b.id), std::max(a.id, b.id) }))
            {
                continue;
            }
            const bool overlapping =
                (a.centroid - b.centroid).norm() <= params_.merge_distance &&
                std::max(overlap(a.voxels, b.voxels), overlap(b.voxels, a.voxels)) >=
                    params_.merge_overlap;
            // Parts of one object share no voxels: two sides of a table touch, and a table's legs
            // and the ends either side of a chair stand apart, however far their centres, unless a
            // view looks through between them. Two that were measured whole are two objects.
            const bool stand_apart = mayBeEnds(a, b) && !leftBehind(a, b) && !leftBehind(b, a);
            const bool parts       = same && !(a.whole && b.whole) &&
                               (touching(a, b, params_.merge_gap) || nested(a, b) || stand_apart);
            if (!overlapping && !parts)
            {
                continue;
            }
            // The one an operator worked on keeps its id, else the better established.
            const bool          keep_a = a.touchedByOperator() != b.touchedByOperator() ?
                                             a.touchedByOperator() :
                                             a.observations >= b.observations;
            const MappedObject& gone   = keep_a ? b : a;
            if (noted_.erase(gone.id) > 0)
            {
                record({ .stamp  = std::max(a.last_seen, b.last_seen),
                         .id     = gone.id,
                         .kind   = ObjectEvent::Kind::kMerged,
                         .label  = gone.label(),
                         .at     = gone.box_centre,
                         .other  = (keep_a ? a : b).id,
                         .detail = {},
                         .from   = std::nullopt,
                         .source = kNoSource });
            }
            inheritOpenings(gone.id, (keep_a ? a : b).id);
            mergeInto(keep_a ? a : b, keep_a ? b : a);
            objects_.erase(objects_.begin() + static_cast<std::ptrdiff_t>(keep_a ? j : i));
            ++merged;
            j = i;  // Restart the inner scan: `a` changed, or `i` now holds another object.
        }
    }
    return merged;
}

int ObjectMap::pruneUnconfirmed(double now)
{
    ++version_;
    const auto before = objects_.size();
    std::erase_if(objects_, [&](const MappedObject& object) {
        // Too few sightings, or none from a still camera: a second look had confirm_s to settle it.
        const bool drop = !confirmed(object) && now - object.first_seen > params_.confirm_s;
        if (drop)
        {
            dropped_.push_back(object.label());
        }
        return drop;
    });
    return static_cast<int>(before - objects_.size());
}

std::vector<std::string> ObjectMap::cleanUp(const CleanupParams& params)
{
    ++version_;
    const auto weight = [](const MappedObject& object) {
        double sum = 0.0;
        for (const auto& [label, votes] : object.votes)
        {
            sum += votes;
        }
        return sum;
    };
    const auto live = [](const MappedObject& object) {
        return object.state != ObjectState::kRemoved;
    };
    std::map<int, std::string> why;
    for (const MappedObject& object : objects_)
    {
        if (!live(object) || object.touchedByOperator())
        {
            continue;
        }
        std::string name = object.name;
        std::ranges::transform(name, name.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        const bool flat =
            std::ranges::find(params.flat_labels, object.label()) != params.flat_labels.end();
        if (object.z_max < params.floor_top && object.box_size.maxCoeff() >= params.floor_extent &&
            (!flat || name.ends_with("floor")))
        {
            why[object.id] = "the floor";
        }
    }
    // Two things standing on the floor cannot fill one space: the far weaker one is a piece of the
    // other. Anything higher may rest on or in it, as a mug on a table or a book in a shelf.
    for (const MappedObject& inner : objects_)
    {
        if (!live(inner) || inner.touchedByOperator() || why.contains(inner.id) ||
            inner.z_min > params.floor_standing)
        {
            continue;
        }
        for (const MappedObject& outer : objects_)
        {
            const double reach = 0.5 * (inner.box_size.norm() + outer.box_size.norm());
            if (&outer == &inner || !live(outer) || why.contains(outer.id) ||
                outer.z_min > params.floor_standing ||
                weight(inner) * params.fragment_ratio > weight(outer) ||
                (inner.box_centre - outer.box_centre).norm() > reach)
            {
                continue;
            }
            if (overlap(inner.voxels, outer.voxels) >= params.fragment_share)
            {
                why[inner.id] = std::format("inside O{}", outer.id);
                break;
            }
        }
    }
    std::vector<std::string> removed;
    for (MappedObject& object : objects_)
    {
        if (const auto found = why.find(object.id); found != why.end())
        {
            object.state      = ObjectState::kRemoved;
            object.removed_by = "clean-up: " + found->second;
            removed.push_back(std::format("{} {} ({})", object.id, object.label(), found->second));
        }
    }
    relateSupports();
    return removed;
}

}  // namespace canopy
