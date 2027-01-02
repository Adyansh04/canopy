/**
 * @file object_map.cpp
 * @brief The object map's core: an object's label and shape, supports, lookup and restore.
 */

#include "canopy/objects/object_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/observations/voxel_keys.hpp"

namespace canopy
{

using detail::thinned;
using detail::touching;
using detail::trimmedRange;

double MappedObject::standsSince() const
{
    double since = first_seen;
    for (const ExpectedPlace& place : expected)
    {
        since = place.why == ExpectedPlace::Why::kStoodHere ? std::max(since, place.since) : since;
    }
    return since;
}

const ExpectedPlace* MappedObject::cameFrom() const
{
    const ExpectedPlace* last = nullptr;
    for (const ExpectedPlace& place : expected)
    {
        if (place.why == ExpectedPlace::Why::kStoodHere &&
            (last == nullptr || place.since > last->since))
        {
            last = &place;
        }
    }
    return last;
}

const std::string& MappedObject::label() const
{
    static const std::string none;
    if (!operator_label.empty())
    {
        return operator_label;
    }
    const auto best =
        std::max_element(votes.begin(), votes.end(), [](const auto& a, const auto& b) {
            return a.second < b.second;
        });
    return best == votes.end() ? none : best->first;
}

float MappedObject::confidence() const
{
    if (!operator_label.empty())
    {
        return 1.0F;
    }
    float total = 0.0F;
    float best  = 0.0F;
    for (const auto& [label, weight] : votes)
    {
        total += weight;
        best = std::max(best, weight);
    }
    return total > 0.0F ? best / total : 0.0F;
}

ObjectMap::ObjectMap(ObjectMapParams params)
  : params_(std::move(params))
  , supports_(params_.support_labels.begin(), params_.support_labels.end())
{}

std::uint64_t ObjectMap::keyOf(const Eigen::Vector3d& point) const
{
    return VoxelGrid(params_.voxel).key(point);
}

Eigen::Vector3d ObjectMap::centreOf(std::uint64_t key) const
{
    return VoxelGrid(params_.voxel).centre(key);
}

SurvivalPrior ExistenceParams::priorFor(std::string_view label) const
{
    for (std::size_t i = 0; i < labels.size() && i < mean_life_s.size(); ++i)
    {
        if (labels[i] == label)
        {
            return { .mean_life_s = mean_life_s[i], .staying = staying_share };
        }
    }
    return { .mean_life_s = default_mean_life_s, .staying = staying_share };
}

void ObjectMap::setReliabilities(std::vector<SensorReliability> reliabilities)
{
    reliabilities_ = std::move(reliabilities);
}

SensorReliability ObjectMap::reliabilityOf(SourceId source) const
{
    return source < reliabilities_.size() ? reliabilities_[source] : SensorReliability{};
}

void ObjectMap::settle(MappedObject& object, double now) const
{
    if (object.state == ObjectState::kRemoved)
    {
        return;  // Gone for good, unless an operator brings it back.
    }
    // Missing means looked at and not found: time alone lowers the belief, and the low belief
    // becomes a state only once a look has seen through the object's place since it was detected.
    if (!object.existence.missedSinceDetected())
    {
        object.state = ObjectState::kActive;
        return;
    }
    const double belief = object.existence.probability(now);
    object.state        = belief < params_.existence.remove_below ? ObjectState::kRemoved :
                          belief < params_.existence.stale_below  ? ObjectState::kStale :
                                                                    ObjectState::kActive;
}

LiftParams ObjectMap::liftParams() const
{
    return { .voxel      = params_.voxel,
             .min_depth  = params_.min_depth,
             .max_depth  = params_.max_depth,
             .floor_cut  = params_.floor_cut,
             .max_points = params_.max_points,
             .min_voxels = params_.min_voxels,
             .self_box   = params_.self_box };
}

void ObjectMap::setFrame(double yaw)
{
    ++version_;
    frame_yaw_ = yaw;
    for (MappedObject& object : objects_)
    {
        refreshShape(object);
    }
}

void ObjectMap::refreshShape(MappedObject& object) const
{
    if (object.voxels.empty())
    {
        return;
    }
    const std::vector<std::uint64_t> sample = thinned(object.voxels, 5000);
    std::vector<cv::Point2f>         footprint;
    footprint.reserve(sample.size());
    Eigen::Vector3d sum   = Eigen::Vector3d::Zero();
    double          z_min = std::numeric_limits<double>::max();
    double          z_max = std::numeric_limits<double>::lowest();
    for (const std::uint64_t key : sample)
    {
        const Eigen::Vector3d centre = centreOf(key);
        sum += centre;
        z_min = std::min(z_min, centre.z());
        z_max = std::max(z_max, centre.z());
        footprint.emplace_back(static_cast<float>(centre.x()), static_cast<float>(centre.y()));
    }
    object.centroid = sum / static_cast<double>(sample.size());
    object.z_min    = z_min - (0.5 * params_.voxel);
    object.z_max    = z_max + (0.5 * params_.voxel);
    // A mug's edge the table's mask took in stands above the table: its top is the highest layer
    // with a good share of the voxels of the densest one in the band clutter stands in. A shelf's
    // front face fills every layer alike, so its top stays its highest voxel.
    std::vector<int> layers(
        static_cast<std::size_t>(std::lround((z_max - z_min) / params_.voxel)) + 1,
        0);
    for (const std::uint64_t key : sample)
    {
        ++layers[static_cast<std::size_t>(std::lround((centreOf(key).z() - z_min) / params_.voxel))];
    }
    const auto band =
        static_cast<std::size_t>(std::lround(params_.top_clutter_height / params_.voxel));
    const auto lowest = layers.size() - 1 - std::min(band, layers.size() - 1);
    const int  densest =
        *std::max_element(layers.begin() + static_cast<std::ptrdiff_t>(lowest), layers.end());
    std::size_t top = layers.size() - 1;
    while (top > lowest && layers[top] < params_.top_layer_share * densest)
    {
        --top;
    }
    object.top = z_min + (static_cast<double>(top) + 0.5) * params_.voxel;
    if (object.box_pinned)
    {
        return;
    }

    // Along the walls unless the tightest box is much smaller: a partial or round footprint
    // fits the walls as well as any angle, and must not turn diagonal for a sliver.
    const auto fit = [&](double yaw) {
        const double        c = std::cos(yaw);
        const double        s = std::sin(yaw);
        std::vector<double> along;
        std::vector<double> across;
        along.reserve(footprint.size());
        across.reserve(footprint.size());
        for (const cv::Point2f& point : footprint)
        {
            along.push_back((point.x * c) + (point.y * s));
            across.push_back((point.y * c) - (point.x * s));
        }
        // Order statistics, so a few stray voxels do not stretch the box.
        const auto trim =
            static_cast<std::size_t>(params_.box_trim * static_cast<double>(footprint.size()));
        const auto [along_low, along_high]   = trimmedRange(along, trim);
        const auto [across_low, across_high] = trimmedRange(across, trim);
        const double mid_along               = 0.5 * (along_low + along_high);
        const double mid_across              = 0.5 * (across_low + across_high);
        object.box_yaw                       = yaw;
        object.box_centre                    = { (mid_along * c) - (mid_across * s),
                                                 (mid_along * s) + (mid_across * c) };
        object.box_size                      = { along_high - along_low + params_.voxel,
                                                 across_high - across_low + params_.voxel };
    };
    fit(frame_yaw_);
    const cv::RotatedRect tightest = cv::minAreaRect(footprint);
    const double          tightest_area =
        (tightest.size.width + params_.voxel) * (tightest.size.height + params_.voxel);
    if (tightest_area < params_.turned_area_ratio * object.box_size.x() * object.box_size.y())
    {
        fit(tightest.angle * std::numbers::pi / 180.0);
    }
}

std::vector<const MappedObject*> ObjectMap::glimpses() const
{
    std::vector<const MappedObject*> out;
    for (const MappedObject& object : objects_)
    {
        // One sighting from a moving frame is a blur's worth of evidence: worth a walk back once a
        // second sighting, still or moving, agrees.
        if (object.state == ObjectState::kRemoved || confirmed(object) ||
            (!object.still_seen && object.observations < 2))
        {
            continue;
        }
        const bool piece = std::ranges::any_of(objects_, [&](const MappedObject& other) {
            // Beside it in one frame and about as large, it is another of its kind, as in a row of
            // cubes; much smaller, as a leg beside its bed, it stays a piece.
            const auto another = [&] {
                return seenApart(object, other) &&
                       object.box_size.maxCoeff() > 0.4 * other.box_size.maxCoeff();
            };
            return other.state != ObjectState::kRemoved && confirmed(other) &&
                   other.label() == object.label() &&
                   touching(object, other, params_.position_tolerance) && !another();
        });
        if (!piece)
        {
            out.push_back(&object);
        }
    }
    return out;
}

void ObjectMap::relocate(MappedObject& object, const Eigen::Isometry3d& to) const
{
    for (std::uint64_t& key : object.voxels)
    {
        key = keyOf(to * centreOf(key));
    }
    std::ranges::sort(object.voxels);
    object.voxels.erase(
        std::unique(object.voxels.begin(), object.voxels.end()),
        object.voxels.end());
    if (object.box_pinned)
    {
        const Eigen::Vector3d centre(object.box_centre.x(), object.box_centre.y(), 0.0);
        object.box_centre = (to * centre).head<2>();
        object.box_yaw += std::atan2(to.linear()(1, 0), to.linear()(0, 0));
    }
    refreshShape(object);
}

double ObjectMap::bottomOf(const MappedObject& object)
{
    heights_.clear();
    for (const std::uint64_t key : object.voxels)
    {
        heights_.push_back(centreOf(key).z());
    }
    if (heights_.empty())
    {
        return object.z_min;
    }
    const auto tenth = heights_.begin() + static_cast<std::ptrdiff_t>(heights_.size() / 10);
    std::nth_element(heights_.begin(), tenth, heights_.end());
    return std::max(object.z_min, *tenth - (0.5 * params_.voxel));
}

bool ObjectMap::restsOn(const Footprint& box, double bottom, const MappedObject& under) const
{
    return isSupport(under.label()) && under.box_size.prod() > box.size.prod() &&
           bottom >= under.top - params_.support_below &&
           bottom <= under.top + params_.support_above &&
           detail::within(under.box(), box.centre, params_.support_margin);
}

int ObjectMap::supportOf(const Footprint& box, double bottom) const
{
    double best_top = -1.0;
    int    support  = 0;
    for (const MappedObject& under : objects_)
    {
        // An object has a footprint no larger than its own, so it is no support of itself.
        if (under.state != ObjectState::kRemoved && under.top > best_top &&
            restsOn(box, bottom, under))
        {
            best_top = under.top;
            support  = under.id;
        }
    }
    return support;
}

void ObjectMap::relateSupports()
{
    ++version_;
    for (MappedObject& object : objects_)
    {
        object.support = supportOf(object.box(), bottomOf(object));
    }
}

bool ObjectMap::isSupport(std::string_view label) const
{
    // An "office desk" is a desk and a "desk chair" a chair: the last words say what a thing is.
    while (!supports_.contains(label))
    {
        const std::size_t space = label.find(' ');
        if (space == std::string_view::npos)
        {
            return false;
        }
        label.remove_prefix(space + 1);
    }
    return true;
}

std::vector<Surface> ObjectMap::surfaces() const
{
    std::vector<Surface> out;
    for (const MappedObject& object : objects_)
    {
        // A top no view has taken in is where a camera stopped looking, not a surface.
        if (object.state == ObjectState::kRemoved || !isSupport(object.label()) ||
            object.height() < 0.2 || !object.top_seen)
        {
            continue;
        }
        Surface surface;
        surface.id     = object.id;
        surface.height = object.top;
        for (const Eigen::Vector2d& corner : corners(object.box()))
        {
            surface.footprint.emplace_back(corner.x(), corner.y());
        }
        out.push_back(std::move(surface));
    }
    return out;
}

MappedObject* ObjectMap::find(int id)
{
    // The caller may change what it finds.
    ++version_;
    const auto found = std::find_if(objects_.begin(), objects_.end(), [id](const MappedObject& o) {
        return o.id == id;
    });
    return found == objects_.end() ? nullptr : &*found;
}

const MappedObject* ObjectMap::find(int id) const
{
    const auto found = std::find_if(objects_.begin(), objects_.end(), [id](const MappedObject& o) {
        return o.id == id;
    });
    return found == objects_.end() ? nullptr : &*found;
}

void ObjectMap::restore(std::vector<MappedObject> objects, int next_id)
{
    ++version_;
    objects_ = std::move(objects);
    next_id_ = std::max(next_id, 1);
    for (MappedObject& object : objects_)
    {
        next_id_ = std::max(next_id_, object.id + 1);
        std::sort(object.voxels.begin(), object.voxels.end());
        refreshShape(object);
        // Lifetimes are configuration, not saved: each belief takes its label's.
        object.existence.setPrior(params_.existence.priorFor(object.label()));
    }
    held_.clear();
    // Neighbours detectors give one label were told apart before they were saved, or they would be
    // one; a label an operator gave since is no such sign.
    apart_.clear();
    open_between_.clear();
    for (std::size_t i = 0; i < objects_.size(); ++i)
    {
        for (std::size_t j = i + 1; j < objects_.size(); ++j)
        {
            const MappedObject& a = objects_[i];
            const MappedObject& b = objects_[j];
            if (confirmed(a) && confirmed(b) && a.label() == b.label() &&
                a.operator_label.empty() && b.operator_label.empty() &&
                detail::touching(a, b, neighbourGap()))
            {
                apart_[{ std::min(a.id, b.id), std::max(a.id, b.id) }] = 1;
            }
        }
    }
    // What rests on what is not saved: re-derived here, as integrate() would on the next frame.
    relateSupports();
    // The history goes on from the objects as restored: nothing has happened to them yet.
    noted_.clear();
    for (const MappedObject& object : objects_)
    {
        if (confirmed(object))
        {
            noted_.emplace(object.id, Noted{ object.state, object.box() });
        }
    }
}

void ObjectMap::restoreEvents(std::vector<ObjectEvent> events)
{
    ++version_;
    events_.assign(std::make_move_iterator(events.begin()), std::make_move_iterator(events.end()));
    while (events_.size() > static_cast<std::size_t>(std::max(params_.max_events, 0)))
    {
        events_.pop_front();
    }
}

}  // namespace canopy
