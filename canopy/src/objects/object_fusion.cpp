/**
 * @file object_fusion.cpp
 * @brief Matching each frame's detections to the mapped objects, and absorbing them.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <variant>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"
#include "canopy/observations/voxel_keys.hpp"

namespace canopy
{

using detail::thinned;

namespace
{

/// The index of no object: a detection that joined none.
constexpr std::size_t kNoObject = std::numeric_limits<std::size_t>::max();

/// Two sightings of one thing are hardly ever less alike than this, by embedding and by colours.
constexpr double kUnlikeLooks   = 0.7;
constexpr double kUnlikeColours = 0.5;

/// Sightings that settle what an object is called and looks like.
constexpr int kEstablished = 3;

}  // namespace

double ObjectMap::overlap(
    const std::vector<std::uint64_t>& from, const std::vector<std::uint64_t>& into, double enough)
{
    if (from.empty() || into.empty())
    {
        return 0.0;
    }
    // A sample is plenty to measure a fraction, and keeps big furniture cheap.
    const std::vector<std::uint64_t> sample = thinned(from, 600);
    const auto                       count  = static_cast<double>(sample.size());
    std::size_t                      near   = sample.size();  // Counting on those to come.
    // The columns of three voxels in and around a sample, its own first: most samples of a match
    // are in it.
    constexpr std::array<std::uint64_t, 9> kColumns{
        VoxelGrid::beside(0, 0),  VoxelGrid::beside(0, -1), VoxelGrid::beside(0, 1),
        VoxelGrid::beside(-1, 0), VoxelGrid::beside(1, 0),  VoxelGrid::beside(-1, -1),
        VoxelGrid::beside(-1, 1), VoxelGrid::beside(1, -1), VoxelGrid::beside(1, 1)
    };
    std::array<std::size_t, kColumns.size()> at{};
    for (const std::uint64_t key : sample)
    {
        bool found = false;
        for (std::size_t column = 0; column < kColumns.size() && !found; ++column)
        {
            const std::uint64_t middle = key + kColumns[column];
            at[column]                 = boundFrom(into, at[column], middle - 1);
            found                      = at[column] < into.size() && into[at[column]] <= middle + 1;
        }
        if (!found && static_cast<double>(--near) / count < enough)
        {
            return 0.0;
        }
    }
    return static_cast<double>(near) / count;
}

double ObjectMap::proximity(const Detection& detection, const MappedObject& object) const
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

double ObjectMap::similarity(std::span<const float> a, std::span<const float> b)
{
    if (a.empty() || a.size() != b.size())
    {
        return -1.0;
    }
    const auto size = static_cast<Eigen::Index>(a.size());
    return Eigen::Map<const Eigen::VectorXf>(a.data(), size)
        .dot(Eigen::Map<const Eigen::VectorXf>(b.data(), size));
}

bool ObjectMap::voxelise(
    const Observation& observation, const Eigen::Isometry3d* shift, Detection& detection) const
{
    const VoxelGrid grid(params_.voxel);
    detection.voxels.clear();
    const auto take = [&](const auto& moved) {
        for (const Eigen::Vector3f& point : observation.points)
        {
            detection.voxels.push_back(grid.key(moved(point.cast<double>())));
        }
    };
    if (shift != nullptr)
    {
        take([shift](const Eigen::Vector3d& point) -> Eigen::Vector3d { return *shift * point; });
    }
    else
    {
        take([](const Eigen::Vector3d& point) -> const Eigen::Vector3d& { return point; });
    }
    // What a camera lifted comes in the voxels' own order, unless it was moved.
    if (!std::ranges::is_sorted(detection.voxels))
    {
        std::ranges::sort(detection.voxels);
    }
    detection.voxels.erase(
        std::unique(detection.voxels.begin(), detection.voxels.end()),
        detection.voxels.end());
    if (static_cast<int>(detection.voxels.size()) < params_.min_voxels)
    {
        return false;
    }
    detection.centroid = Eigen::Vector3d::Zero();
    double top         = std::numeric_limits<double>::lowest();
    for (const std::uint64_t key : detection.voxels)
    {
        const Eigen::Vector3d centre = grid.centre(key);
        detection.centroid += centre;
        top = std::max(top, centre.z());
    }
    detection.centroid /= static_cast<double>(detection.voxels.size());
    if (observation.top_seen)
    {
        detection.top_seen = *observation.top_seen;
        return true;
    }
    // Without an image to tell, the top was seen when the top layer is a surface at least three
    // voxels deep along its length, and not the edge a front face ends in.
    const auto index = [](std::uint64_t key, unsigned shift) {
        return static_cast<int>((key >> shift) & kVoxelKeyMask);
    };
    const int     top_z       = index(grid.key(Eigen::Vector3d(0.0, 0.0, top)), 0U);
    int           x_low       = std::numeric_limits<int>::max();
    int           x_high      = std::numeric_limits<int>::min();
    int           y_low       = std::numeric_limits<int>::max();
    int           y_high      = std::numeric_limits<int>::min();
    int           columns     = 0;
    std::uint64_t last_column = ~std::uint64_t{ 0 };
    for (const std::uint64_t key : detection.voxels)
    {
        if (index(key, 0U) < top_z - 1 || (key >> 21U) == last_column)
        {
            continue;
        }
        last_column = key >> 21U;
        ++columns;
        x_low  = std::min(x_low, index(key, 42U));
        x_high = std::max(x_high, index(key, 42U));
        y_low  = std::min(y_low, index(key, 21U));
        y_high = std::max(y_high, index(key, 21U));
    }
    detection.top_seen = columns >= 3 * (std::max(x_high - x_low, y_high - y_low) + 1);
    return true;
}

void ObjectMap::absorb(
    MappedObject& object, const Detection& detection, const Observation& observation)
{
    object.votes[std::string(observation.label)] += observation.score;
    if (!observation.embedding.empty())
    {
        if (object.embedding.size() != observation.embedding.size())
        {
            object.embedding.assign(observation.embedding.begin(), observation.embedding.end());
            object.embedding_count = 1;
        }
        else
        {
            const auto count = static_cast<float>(object.embedding_count);
            double     norm  = 0.0;
            for (std::size_t i = 0; i < object.embedding.size(); ++i)
            {
                object.embedding[i] =
                    ((object.embedding[i] * count) + observation.embedding[i]) / (count + 1.0F);
                norm += static_cast<double>(object.embedding[i]) * object.embedding[i];
            }
            const auto scale = static_cast<float>(1.0 / std::max(std::sqrt(norm), 1e-9));
            for (float& value : object.embedding)
            {
                value *= scale;
            }
            ++object.embedding_count;
        }
        if (observation.motion == FrameMotion::kStill)
        {
            absorbLook(object, observation.embedding);
        }
    }
    if (object.guess() != nullptr)
    {
        object.voxels.clear();  // Where it stood was a guess; this is where it stands.
        object.whole = false;
        object.words.clear();
    }
    settlePlaces(object.expected, observation.stamp);
    object.look = {};
    if (observation.whole)
    {
        // All of it is there: what is mapped anywhere else is where it stood before.
        object.voxels.clear();
        object.whole = true;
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
        object.first_seen = observation.stamp;
        object.existence  = ExistenceBelief({}, observation.stamp);
        // Where the base stood: a second look stands the base there, and on a long robot the
        // camera is half a body nearer the object.
        const Eigen::Vector3f from = observation.base_origin.value_or(observation.sensor_origin);
        object.seen_from           = from.head<2>().cast<double>();
    }
    // Two cameras of one render, or two masks of one frame, are one sighting: confirming wants a
    // second look.
    if (object.observations == 0 ||
        isNewSighting(object.sighting_stamps, observation.stamp, params_.sighting_gap_s))
    {
        ++object.observations;
        recordSighting(object.sighting_stamps, observation.stamp);
    }
    object.last_seen  = std::max(object.last_seen, observation.stamp);
    object.still_seen = object.still_seen || observation.motion == FrameMotion::kStill;
    object.sources |= observation.source < 32U ? (1U << observation.source) : 0U;
    object.touched_by = observation.source;
    object.seen_by    = observation.source;
    object.existence.setPrior(params_.existence.priorFor(object.label()));
    object.existence.observe(observation.stamp, true, reliabilityOf(observation.source));
    object.state = ObjectState::kActive;
    refreshShape(object);
}

void ObjectMap::absorbLook(MappedObject& object, std::span<const float> embedding)
{
    // A view this like one already kept shows no new side.
    constexpr double kSameSide = 0.92;
    const auto       likest_of = [&](std::size_t view, std::span<const float> to) {
        double likest = -1.0;
        for (std::size_t other = 0; other < object.views.size(); ++other)
        {
            likest = other == view ? likest : std::max(likest, similarity(object.views[other], to));
        }
        return likest;
    };
    std::vector<Embedding>& views  = object.views;
    const double            likest = likest_of(views.size(), embedding);
    if (likest >= kSameSide)
    {
        return;
    }
    if (views.size() < kMaxViews)
    {
        views.emplace_back(embedding.begin(), embedding.end());
        return;
    }
    // In place of the one the others show best, if the new one shows more.
    std::size_t replaced = 0;
    double      shown    = -1.0;
    for (std::size_t view = 0; view < views.size(); ++view)
    {
        const double by_others = likest_of(view, views[view]);
        if (by_others > shown)
        {
            replaced = view;
            shown    = by_others;
        }
    }
    if (likest < shown)
    {
        views[replaced].assign(embedding.begin(), embedding.end());
    }
}

void ObjectMap::absorbView(
    MappedObject& object, const Observation& observation, ObservationOutcome& outcome) const
{
    // A frame taken while moving is blurred: no view worth keeping.
    if (!observation.crop || observation.motion == FrameMotion::kMoving)
    {
        return;
    }
    // Big, central and whole beats small, peripheral or cut off by the frame edge.
    const CropView& crop       = *observation.crop;
    const double    centre_u   = crop.x + (0.5 * crop.width);
    const double    centre_v   = crop.y + (0.5 * crop.height);
    const double    centrality = CoverageMap::edgeWeight(
        (centre_u - crop.cx) / (0.5 * crop.image_width),
        (centre_v - crop.cy) / (0.5 * crop.image_height));
    const bool clipped = crop.x <= 1 || crop.y <= 1 ||
                         crop.x + crop.width >= crop.image_width - 1 ||
                         crop.y + crop.height >= crop.image_height - 1;
    const double view_score = static_cast<double>(crop.width) * crop.height * centrality *
                              (clipped ? params_.clipped_view : 1.0) * observation.score;
    outcome.view_score = view_score;
    if (view_score > object.best_view_score)
    {
        object.best_view_score = view_score;
        object.colour          = observation.colour ? observation.colour : object.colour;
        outcome.best_view      = true;
    }
}

bool ObjectMap::contradicts(const Observation& seen, const MappedObject& object)
{
    if (object.observations < kEstablished || object.touchedByOperator() ||
        object.guess() != nullptr || detail::labelShare(object, std::string(seen.label)) > 0.0)
    {
        return false;
    }
    const bool looks   = !seen.embedding.empty() && !object.embedding.empty();
    const bool colours = seen.colour && object.colour;
    double     likest  = similarity(seen.embedding, object.embedding);
    for (const Embedding& view : object.views)
    {
        likest = std::max(likest, similarity(seen.embedding, view));
    }
    // By the name alone it may be the same thing, taken for something else.
    return (looks || colours) && (!looks || likest < kUnlikeLooks) &&
           (!colours || colourLikeness(*seen.colour, *object.colour) < kUnlikeColours);
}

std::vector<std::size_t>
ObjectMap::match(std::span<const Observation> observations, const std::vector<bool>& usable) const
{
    struct Pair
    {
        double      score;
        bool        strong;
        std::size_t observation;
        std::size_t object;
    };
    std::vector<Pair> pairs;
    for (std::size_t m = 0; m < observations.size(); ++m)
    {
        if (!usable[m])
        {
            continue;
        }
        const Detection&   detection = detections_[m];
        const Observation& seen      = observations[m];
        const std::string  label(seen.label);
        for (std::size_t o = 0; o < objects_.size(); ++o)
        {
            const MappedObject& object = objects_[o];
            if (object.state == ObjectState::kRemoved)
            {
                continue;
            }
            const double reach = params_.match_radius + (0.5 * object.box_size.maxCoeff());
            if ((object.centroid - detection.centroid).head<2>().norm() > reach ||
                contradicts(seen, object))
            {
                continue;
            }
            const double label_share = detail::labelShare(object, label);
            const double cosine      = similarity(seen.embedding, object.embedding);
            // Without a shared label only a close embedding makes them one kind of thing:
            // overlap alone would put a book on a shelf into the shelf whose mask took it in.
            const bool kin = label_share > 0.0 || cosine >= params_.kin_similarity;
            if (const ExpectedPlace* guess = object.guess(); guess != nullptr)
            {
                // Expected about here: what is of its kind is it, unless it lies on an object whose
                // place is known (a strong match, above 1). One that is only near, and that this
                // frame does not show, has no better claim to it. What is no known object's and
                // right where a hand let go is it too, whatever it is taken for: the map may have
                // it under nothing but a task's words for it.
                const bool   any_kind = guess->why == ExpectedPlace::Why::kPutDown;
                const double reach_m  = kin      ? params_.expectation.reach_m :
                                        any_kind ? 0.5 * params_.expectation.reach_m :
                                                   0.0;
                const double off      = (detection.centroid.head<2>() - object.box_centre).norm();
                if (off < reach_m)
                {
                    pairs.push_back({ (kin ? 1.0 : 0.5) - (1e-3 * off), false, m, o });
                }
                continue;
            }
            const double shared = overlap(detection.voxels, object.voxels);
            const double geometric =
                std::max(shared, label_share > 0.0 ? proximity(detection, object) : 0.0);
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
            if ((kin && score >= params_.min_match && geometric >= params_.min_geometric) || strong)
            {
                pairs.push_back({ score + (strong ? 1.0 : 0.0), strong, m, o });
            }
        }
    }
    std::ranges::sort(pairs, std::ranges::greater{}, &Pair::score);
    std::vector<bool>        object_taken(objects_.size(), false);
    std::vector<std::size_t> object_of(observations.size(), kNoObject);
    for (const Pair& pair : pairs)
    {
        if (object_of[pair.observation] == kNoObject && !object_taken[pair.object])
        {
            object_of[pair.observation] = pair.object;
            object_taken[pair.object]   = true;
        }
    }
    // Small neighbours lie within the voxel of slack overlap() allows, so the best scores can give
    // them each other's masks. Where overlap tells them apart no better, distance does.
    const auto pair_of = [&](std::size_t m, std::size_t o) {
        return std::ranges::find_if(pairs, [&](const Pair& pair) {
            return pair.observation == m && pair.object == o;
        });
    };
    const auto off = [&](std::size_t m, std::size_t o) {
        return (objects_[o].centroid - detections_[m].centroid).squaredNorm();
    };
    const auto crossed = [&](std::size_t m, std::size_t n) {
        // A swap has to gain more than rounding can, m^2, or swapping might never end.
        constexpr double  kGain = 1e-9;
        const std::size_t a     = object_of[m];
        const std::size_t b     = object_of[n];
        if (a == kNoObject || b == kNoObject || observations[m].label != observations[n].label ||
            off(m, b) + off(n, a) + kGain >= off(m, a) + off(n, b))
        {
            return false;
        }
        const auto mb = pair_of(m, b);
        const auto na = pair_of(n, a);
        return mb != pairs.end() && na != pairs.end() &&
               static_cast<int>(mb->strong) + static_cast<int>(na->strong) >=
                   static_cast<int>(pair_of(m, a)->strong) +
                       static_cast<int>(pair_of(n, b)->strong);
    };
    for (bool swapped = true; swapped;)
    {
        swapped = false;
        for (std::size_t m = 0; m < observations.size(); ++m)
        {
            for (std::size_t n = m + 1; n < observations.size(); ++n)
            {
                if (crossed(m, n))
                {
                    std::swap(object_of[m], object_of[n]);
                    swapped = true;
                }
            }
        }
    }
    return object_of;
}

Eigen::Isometry3d ObjectMap::alignFrame(const ObservationBatch& batch, std::vector<bool>& usable)
{
    // A big thing seen in part has its middle elsewhere than it is mapped: only small things tell
    // a decimetre. Farther off than kSearchM, or with two that would do, one tells nothing.
    constexpr double kLargestM = 0.8;
    constexpr double kSearchM  = 0.8;
    // A shift is taken only when it lays the things on their mapped places by so much more, as a
    // share of what is seen of them.
    constexpr double kLeastGain = 0.15;

    const std::span<const Observation> observations = batch.observations();
    std::vector<SeenAndMapped>         things;
    std::vector<std::size_t>           seen;    // The detection of each thing...
    std::vector<const MappedObject*>   mapped;  // ...and the object it is taken for.
    for (std::size_t m = 0; m < observations.size(); ++m)
    {
        const bool in_frame = std::ranges::any_of(batch.views(), [&](const SourceView& view) {
            const auto* depth = std::get_if<DepthView>(&view);
            return depth != nullptr && depth->source == observations[m].source &&
                   depth->stamp == observations[m].stamp;
        });
        if (!usable[m] || !in_frame)
        {
            continue;
        }
        const Eigen::Vector2d at    = detections_[m].centroid.head<2>();
        const MappedObject*   taken = nullptr;
        int                   would = 0;
        for (const MappedObject& object : objects_)
        {
            if (object.state != ObjectState::kRemoved && object.guess() == nullptr &&
                (object.centroid.head<2>() - at).norm() <= kSearchM &&
                object.box_size.maxCoeff() <= kLargestM && confirmed(object) &&
                object.label() == observations[m].label)
            {
                taken = &object;
                ++would;
            }
        }
        if (would == 1)
        {
            things.push_back({ .seen   = at,
                               .mapped = taken->centroid.head<2>(),
                               .base   = taken->support != 0 ? taken->support : taken->id });
            seen.push_back(m);
            mapped.push_back(taken);
        }
    }
    const auto found = sharedShift(things, params_.alignment);
    if (!found)
    {
        return Eigen::Isometry3d::Identity();
    }
    Eigen::Isometry3d shift              = Eigen::Isometry3d::Identity();
    shift.linear().topLeftCorner<2, 2>() = found->linear();
    shift.translation().head<2>()        = found->translation();
    const auto lie_on                    = [&] {
        double share = 0.0;
        for (std::size_t n = 0; n < seen.size(); ++n)
        {
            share += overlap(detections_[seen[n]].voxels, mapped[n]->voxels) /
                     static_cast<double>(seen.size());
        }
        return share;
    };
    const auto move_all = [&](const Eigen::Isometry3d* by) {
        for (std::size_t m = 0; m < observations.size(); ++m)
        {
            usable[m] = usable[m] && voxelise(observations[m], by, detections_[m]);
        }
    };
    const double before = lie_on();
    move_all(&shift);
    if (lie_on() < before + kLeastGain)
    {
        shift = Eigen::Isometry3d::Identity();
        move_all(nullptr);
    }
    return shift;
}

FusionOutcome ObjectMap::integrate(const ObservationBatch& batch, double now)
{
    ++version_;
    step_events_.clear();
    missed_.clear();
    const std::span<const Observation> observations = batch.observations();
    if (detections_.size() < observations.size())
    {
        detections_.resize(observations.size());
    }
    std::vector<bool> usable(observations.size(), false);
    FusionOutcome     fused;
    fused.outcomes.resize(observations.size());
    // What a hand holds, or held when a late frame was taken, is no new object and none on the map.
    for (std::size_t m = 0; m < observations.size(); ++m)
    {
        usable[m] = voxelise(observations[m], nullptr, detections_[m]);
        if (!usable[m])
        {
            continue;
        }
        if (HeldObject* held = heldIn(detections_[m], observations[m]))
        {
            held->object.last_seen = std::max(held->object.last_seen, observations[m].stamp);
            usable[m]              = false;
        }
        else if (beforePlacing(detections_[m], observations[m]))
        {
            usable[m] = false;
        }
    }
    // The hands are where the frame's own pose has them; the things on the map may be beside it.
    fused.shift                              = alignFrame(batch, usable);
    const std::vector<std::size_t> object_of = match(observations, usable);
    for (std::size_t m = 0; m < observations.size(); ++m)
    {
        if (object_of[m] == kNoObject)
        {
            continue;
        }
        MappedObject&       object  = objects_[object_of[m]];
        ObservationOutcome& outcome = fused.outcomes[m];
        outcome.object              = object.id;
        // A frame taken while moving is too loose in pose to reshape what is confirmed.
        if (observations[m].motion == FrameMotion::kMoving && confirmed(object))
        {
            continue;
        }
        absorb(object, detections_[m], observations[m]);
        absorbView(object, observations[m], outcome);
    }
    for (std::size_t m = 0; m < observations.size(); ++m)
    {
        if (object_of[m] != kNoObject || !usable[m] || observations[m].score < params_.min_score)
        {
            continue;
        }
        MappedObject object;
        object.id                = next_id_++;
        object.still_seen        = false;
        fused.outcomes[m].object = object.id;
        absorb(object, detections_[m], observations[m]);
        absorbView(object, observations[m], fused.outcomes[m]);
        objects_.push_back(std::move(object));
    }
    for (const ObservationOutcome& outcome : fused.outcomes)
    {
        if (outcome.object != 0)
        {
            fused.changed_ids.push_back(outcome.object);
        }
    }
    noteNeighbours(observations, fused);
    // A camera's frame looks for what is gone, sparing what the same source saw in it.
    for (const SourceView& view : batch.views())
    {
        if (const auto* scan = std::get_if<ScanView>(&view))
        {
            clearScan(*scan);
            continue;
        }
        const auto* depth = std::get_if<DepthView>(&view);
        if (depth == nullptr)
        {
            continue;
        }
        std::vector<int> matched;
        for (std::size_t m = 0; m < observations.size(); ++m)
        {
            if (fused.outcomes[m].object != 0 && observations[m].source == depth->source &&
                observations[m].stamp == depth->stamp)
            {
                matched.push_back(fused.outcomes[m].object);
            }
        }
        DepthView aligned       = *depth;
        aligned.map_from_camera = fused.shift * depth->map_from_camera;
        clearView(aligned, matched);
    }
    if (!last_housekeeping_ || now - *last_housekeeping_ >= params_.housekeeping_period_s)
    {
        // Merge first: two glimpses of one object confirm each other, where pruning first would
        // drop the older before the newer could join it.
        if (last_housekeeping_)
        {
            mergeDuplicates();
            pruneUnconfirmed(now);
            // Time wears every belief down, seen or not.
            for (MappedObject& object : objects_)
            {
                settle(object, now);
            }
        }
        last_housekeeping_ = now;
    }
    followSupports();
    // An object found again elsewhere keeps its id: what the batch saw of it is the old object's.
    for (const auto& [dropped, kept] : linkMoves(now))
    {
        for (ObservationOutcome& outcome : fused.outcomes)
        {
            outcome.object = outcome.object == dropped ? kept : outcome.object;
        }
        std::ranges::replace(fused.changed_ids, dropped, kept);
    }
    relateSupports();
    noteChanges(now);
    fused.events = std::exchange(step_events_, {});
    std::ranges::sort(fused.changed_ids);
    fused.changed_ids.erase(
        std::unique(fused.changed_ids.begin(), fused.changed_ids.end()),
        fused.changed_ids.end());
    fused.missed   = missed_;
    fused.in_doubt = static_cast<int>(
        missed_.size() + std::ranges::count_if(glimpses(), [&](const auto* glimpse) {
            return std::ranges::binary_search(fused.changed_ids, glimpse->id);
        }));
    return fused;
}

}  // namespace canopy
