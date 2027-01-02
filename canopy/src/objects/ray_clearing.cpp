/**
 * @file ray_clearing.cpp
 * @brief What a depth view shows of the objects in it: voxels it sees through, and absence.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{
namespace
{

/// How likely a view past the spot an object is taken to be at unseen, as where a hand let go,
/// misses it beside that spot: as likely as not, so that it takes more than one to call it gone.
constexpr double kMissedBeside = 0.5;

/// The frames of one stop all miss such a spot the same way: they count once in this long, s.
constexpr double kGuessLookS = 5.0;

/// What a view shows of the parts of a place, by how many of them.
struct PlaceSight
{
    int past   = 0;  ///< Seen past.
    int there  = 0;  ///< Something shows about there.
    int behind = 0;  ///< Of those, how many show what lies behind the whole place: offBox().

    [[nodiscard]] int shown() const { return past + there; }

    /// Whether the view finds the place empty: it sees past most of what could tell, and past a
    /// third of all it shows.
    [[nodiscard]] bool empty() const
    {
        return past > 0 && past >= (7 * (shown() - behind)) / 10 && 3 * past >= shown();
    }
};

/// How far behind what is @p extent m across, or that high if it is lower, a view must see to see
/// past it, m.
double marginBehind(double extent, const ObjectMapParams& params)
{
    return std::clamp(0.25 * extent, 0.75 * params.voxel, params.miss_margin);
}

/// A view must see at least this many voxels past a thing for what shows off its box to be no part
/// of it: a smaller thing may show there as well, in a view whose pose is a little off.
constexpr double kSureMargin = 2.0;

/// What shows above the top an object stands on by less than this is that top, m: depth is that
/// rough a few metres away, and hardly anything worth mapping is thinner.
constexpr double kTopRoughness = 0.01;

/// What a view shows at one point.
enum class Sight : std::uint8_t
{
    kUnseen,  ///< Nothing: outside the picture, too near, or where the view has no depth.
    kHidden,  ///< Something nearer.
    kThere,   ///< Something about there.
    kPast,    ///< What lies behind it, all around as far as the pose may be off.
};

/// How far a view's pose may be off and what of its picture counts.
struct SightLimits
{
    double pose_error_rad = 0.0;
    double voxel          = 0.04;  ///< A point stands for whatever lies this near, m.
    double min_depth      = 0.25;  ///< Nearer than this the view tells nothing, m.
};

/// A depth view, asked about points of the map.
class ViewedDepth
{
public:
    ViewedDepth(const DepthView& view, SightLimits limits)
      : view_(&view)
      , limits_(limits)
      , camera_from_map_(view.map_from_camera.inverse())
      , up_(view.map_from_camera.linear().row(2).transpose())
      , height_(view.map_from_camera.translation().z())
      , border_u_(view.intrinsics.width / 20)
      , border_v_(view.intrinsics.height / 20)
    {}

    [[nodiscard]] const DepthView& view() const { return *view_; }

    /// Where the camera stands, m above the map's floor.
    [[nodiscard]] double height() const { return height_; }

    /// A point of the map in the camera's frame.
    [[nodiscard]] Eigen::Vector3d inCamera(const Eigen::Vector3d& point) const
    {
        return camera_from_map_ * point;
    }

    /// The height of the point that pixel (u, v) shows @p depth_m away.
    [[nodiscard]] double heightAt(int u, int v, double depth_m) const
    {
        return height_ + (depth_m * up_.dot(ray(u, v)));
    }

    /// The point that pixel (u, v) shows @p depth_m away, map frame.
    [[nodiscard]] Eigen::Vector3d pointAt(int u, int v, double depth_m) const
    {
        return view_->map_from_camera * (depth_m * ray(u, v));
    }

    /// What the view shows where @p point, in the camera's frame, would be, map frame.
    [[nodiscard]] std::optional<Eigen::Vector3d> shownAt(const Eigen::Vector3d& point) const
    {
        const Intrinsics& k = view_->intrinsics;
        if (point.z() < limits_.min_depth)
        {
            return std::nullopt;
        }
        const int u = static_cast<int>(std::lround((k.fx * point.x() / point.z()) + k.cx));
        const int v = static_cast<int>(std::lround((k.fy * point.y() / point.z()) + k.cy));
        if (u < 0 || v < 0 || u >= k.width || v >= k.height)
        {
            return std::nullopt;
        }
        const float measured = view_->depth.at(u, v);
        return std::isfinite(measured) && measured > 0.0F ? std::optional(pointAt(u, v, measured)) :
                                                            std::nullopt;
    }

    /**
     * @brief What the view shows at @p point, in the camera's frame.
     * @details What shows no higher than @p ground(), m in the map, is what the thing there stood
     * on, and lies behind it however near.
     *
     * @param margin How far behind the point a view must see to see past it, m.
     * @param[out] past How far away the nearest thing behind it shows, m, for kPast.
     */
    template <typename Ground>
    [[nodiscard]] Sight
    at(const Eigen::Vector3d& point, double margin, const Ground& ground, float& past) const
    {
        const Intrinsics& k = view_->intrinsics;
        if (point.z() < limits_.min_depth)
        {
            return Sight::kUnseen;
        }
        const int u = static_cast<int>(std::lround((k.fx * point.x() / point.z()) + k.cx));
        const int v = static_cast<int>(std::lround((k.fy * point.y() / point.z()) + k.cy));
        // Off the image border, where the detector itself cuts objects off.
        if (u < border_u_ || v < border_v_ || u >= k.width - border_u_ || v >= k.height - border_v_)
        {
            return Sight::kUnseen;
        }
        const float measured = view_->depth.at(u, v);
        if (!std::isfinite(measured) || measured <= 0.0F)
        {
            return Sight::kUnseen;
        }
        // A point stands for whatever lies in its voxel, a small object's top half a voxel below
        // its centre: all of it must be seen past, and as far round as the view's pose may be off.
        const int radius = static_cast<int>(
            std::ceil((limits_.pose_error_rad + (0.5 * limits_.voxel / point.z())) * k.fx));
        const bool beyond = measured > point.z() + margin ||
                            (measured > point.z() && heightAt(u, v, measured) <= ground());
        if (beyond && allPast(u, v, radius, point.z() + margin, ground, past))
        {
            return Sight::kPast;
        }
        return measured > point.z() - margin ? Sight::kThere : Sight::kHidden;
    }

private:
    [[nodiscard]] Eigen::Vector3d ray(int u, int v) const
    {
        const Intrinsics& k = view_->intrinsics;
        return { (u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0 };
    }

    /// Whether every pixel within @p radius of (u, v) that has depth sees farther than @p beyond_m,
    /// as a pose that far off would have, or something no higher than @p ground(); @p nearest is
    /// then the nearest of them, infinity where no pixel there has depth.
    template <typename Ground>
    [[nodiscard]] bool
    allPast(int u, int v, int radius, double beyond_m, const Ground& ground, float& nearest) const
    {
        const DepthImage& depth = view_->depth;
        const int         step  = std::max(1, radius / 2);
        nearest                 = std::numeric_limits<float>::infinity();
        for (int dv = -radius; dv <= radius; dv += step)
        {
            for (int du = -radius; du <= radius; du += step)
            {
                const int   x        = std::clamp(u + du, 0, depth.width - 1);
                const int   y        = std::clamp(v + dv, 0, depth.height - 1);
                const float measured = depth.at(x, y);
                if (!std::isfinite(measured) || measured <= 0.0F)
                {
                    continue;
                }
                if (measured <= beyond_m && heightAt(x, y, measured) > ground())
                {
                    return false;
                }
                nearest = std::min(nearest, measured);
            }
        }
        return true;
    }

    const DepthView*  view_;
    SightLimits       limits_;
    Eigen::Isometry3d camera_from_map_;
    Eigen::Vector3d   up_;
    double            height_;
    int               border_u_;
    int               border_v_;
};

/**
 * @brief The height of the top @p object stands on, as @p seen shows it right around the object.
 * @details Measured in this one view, it is free of the view's own pose error and of the voxels'
 * coarseness: the map may have the same top a voxel higher or lower. What the view shows on
 * @p object itself or on one of @p others, the footprints of what stands on tops, is no top.
 * @return Its height in the map, m; nullopt where too little of it shows, as from below it.
 */
std::optional<double> topAround(
    const ViewedDepth& seen, const MappedObject& object, std::span<const Footprint> others,
    double voxel)
{
    constexpr int            kPerSide = 6;
    constexpr std::size_t    kLeast   = 6;
    const Intrinsics&        k        = seen.view().intrinsics;
    const Eigen::Vector2d    half     = (0.5 * object.box_size).array() + (1.5 * voxel);
    const Eigen::Rotation2Dd turned(object.box_yaw);
    std::array<double, std::size_t{ 4 } * kPerSide> shown{};
    std::size_t                                     count = 0;
    for (int n = 0; n < 4 * kPerSide; ++n)
    {
        // Along the four sides of its box, a little outside: one place on each, then the next.
        const int             step  = n / 4;
        const double          along = (2.0 * (step + 0.5) / kPerSide) - 1.0;
        const double          side  = n % 4 < 2 ? 1.0 : -1.0;
        const Eigen::Vector2d rim   = n % 2 == 0 ?
                                          Eigen::Vector2d(along * half.x(), side * half.y()) :
                                          Eigen::Vector2d(side * half.x(), along * half.y());
        Eigen::Vector3d       place;
        place << object.box_centre + (turned * rim), object.z_min + (0.5 * voxel);
        const Eigen::Vector3d point = seen.inCamera(place);
        if (point.z() <= 0.0)
        {
            continue;
        }
        const int u = static_cast<int>(std::lround((k.fx * point.x() / point.z()) + k.cx));
        const int v = static_cast<int>(std::lround((k.fy * point.y() / point.z()) + k.cy));
        if (u < 0 || v < 0 || u >= k.width || v >= k.height)
        {
            continue;
        }
        const float depth = seen.view().depth.at(u, v);
        if (!std::isfinite(depth) || depth <= 0.0F)
        {
            continue;
        }
        // Not the object itself or a neighbour in front of that place, which a low view shows
        // there, nor the floor past the top's edge.
        const Eigen::Vector3d shown_at = seen.pointAt(u, v, depth);
        const auto            on       = [&](const Footprint& box) {
            return detail::within(box, shown_at.head<2>(), 0.5 * voxel);
        };
        if (std::abs(shown_at.z() - place.z()) <= 1.5 * voxel && !on(object.box()) &&
            std::ranges::none_of(others, on))
        {
            shown[count++] = shown_at.z();
        }
    }
    if (count < kLeast)
    {
        return std::nullopt;
    }
    const std::span<double> heights_shown = std::span(shown).first(count);
    std::ranges::nth_element(
        heights_shown,
        heights_shown.begin() + static_cast<std::ptrdiff_t>(count / 2));
    return heights_shown[count / 2];
}

/**
 * @brief How many of @p points, in the camera's frame, show what lies behind all of the space over
 * @p box from @p z_min to @p z_max that they are parts of, as the wall that a thing stood against.
 * @details It is too near to see past a point there, and yet no sign of what filled the space.
 */
int offBox(
    const ViewedDepth& seen, std::span<const Eigen::Vector3d> points, const Footprint& box,
    double z_min, double z_max, double voxel)
{
    const double grow = 0.5 * voxel;
    return static_cast<int>(std::ranges::count_if(points, [&](const Eigen::Vector3d& point) {
        const std::optional<Eigen::Vector3d> at = seen.shownAt(point);
        const bool in_box = at && at->z() >= z_min - grow && at->z() <= z_max + grow &&
                            detail::within(box, at->head<2>(), grow);
        return at && !in_box && seen.inCamera(*at).z() > point.z();
    }));
}

/// Whether @p other was measured as a box where it stands since @p object was last seen: it is
/// another thing, or the object itself, moved there.
bool measuredSince(const MappedObject& other, const MappedObject& object)
{
    return other.id != object.id && other.whole && other.state != ObjectState::kRemoved &&
           other.guess() == nullptr && other.standsSince() > object.last_seen;
}

/// Whether @p point, map frame, lies in the box of @p thing grown by @p grow on every side, m.
bool isPartOf(const MappedObject& thing, const Eigen::Vector3d& point, double grow)
{
    return point.z() >= thing.z_min - grow && point.z() <= thing.z_max + grow &&
           detail::within(thing.box(), point.head<2>(), grow);
}

/// The space in the box that an object was measured as, which an open table fills with little more
/// than a top and legs: whatever shows in it may be the object.
class MeasuredSpace
{
public:
    MeasuredSpace(
        const MappedObject& object, std::span<const MappedObject> objects, Eigen::Vector3d eye,
        double voxel)
      : box_(object.box())
      , bottom_(object.z_min + kOffFloorM)
      , top_(object.z_max + (0.5 * voxel))
      , eye_(std::move(eye))
      , grow_(0.5 * voxel)
    {
        // A chair left under it is no table, nor is one measured there since. The same table under
        // another name may be it.
        const auto stands_there = [&](const MappedObject& other) {
            return other.id != object.id && other.state != ObjectState::kRemoved &&
                   other.guess() == nullptr && detail::footprintsMeet(other.box(), box_, grow_);
        };
        for (const MappedObject& other : objects)
        {
            const bool smaller = other.box_size.prod() < 0.5 * object.box_size.prod();
            const bool since   = measuredSince(other, object);
            if ((smaller || since) && stands_there(other))
            {
                others_.push_back(&other);
            }
        }
    }

    /// Whether @p shown, a point of the map that the eye sees, lies in it.
    [[nodiscard]] bool holds(const Eigen::Vector3d& shown) const
    {
        const Eigen::Vector3d deeper = shown + (kBeforeFarSideM * (shown - eye_).normalized());
        return shown.z() >= bottom_ && shown.z() <= top_ &&
               detail::within(box_, shown.head<2>(), grow_) &&
               detail::within(box_, deeper.head<2>()) &&
               std::ranges::none_of(others_, [&](const MappedObject* other) {
                   return isPartOf(*other, shown, grow_);
               });
    }

private:
    /// Lower than this over where it stands the floor itself may show, and nearer than this to its
    /// far side the wall behind it, by an error of the pose or the box, m.
    static constexpr double kOffFloorM      = 0.1;
    static constexpr double kBeforeFarSideM = 0.1;

    Footprint                        box_;
    double                           bottom_;
    double                           top_;
    Eigen::Vector3d                  eye_;
    double                           grow_;
    std::vector<const MappedObject*> others_;
};

/// Whether @p seen shows @p place empty: at least half of it, and most of that seen past.
bool showsEmpty(const ViewedDepth& seen, const ExpectedPlace& place, const ObjectMapParams& params)
{
    // Points through the space the object would fill, less its bottom layer, where it would touch
    // what it stands on.
    constexpr double kSpacing = 0.05;
    const auto       steps    = [](double length, int least, int most) {
        return std::clamp(static_cast<int>(std::ceil(length / kSpacing)), least, most);
    };
    const double bottom = std::min(place.z_min + params.voxel, 0.5 * (place.z_min + place.z_max));
    const double margin =
        marginBehind(std::min(place.box.size.maxCoeff(), place.z_max - place.z_min), params);
    const int                along  = steps(place.box.size.x(), 2, 12);
    const int                across = steps(place.box.size.y(), 2, 12);
    const int                up     = steps(place.z_max - bottom, 1, 4);
    const Eigen::Rotation2Dd turned(place.box.yaw);
    const auto               no_ground = [] { return -std::numeric_limits<double>::infinity(); };
    PlaceSight               shows;
    std::vector<Eigen::Vector3d> there;
    for (int n = 0; n < along * across * up; ++n)
    {
        const int             layer = n / (along * across);
        const int             row   = (n / along) % across;
        const Eigen::Array2d  share(((n % along) + 0.5) / along, (row + 0.5) / across);
        const Eigen::Vector2d offset = (share - 0.5) * place.box.size.array();
        const double          level  = (layer + 0.5) / up;
        Eigen::Vector3d       point;
        point << place.box.centre + (turned * offset), bottom + (level * (place.z_max - bottom));
        point              = seen.inCamera(point);
        float       beyond = 0.0F;
        const Sight sight  = seen.at(point, margin, no_ground, beyond);
        shows.past += sight == Sight::kPast ? 1 : 0;
        if (sight == Sight::kThere)
        {
            there.push_back(point);
        }
    }
    shows.there = static_cast<int>(there.size());
    if (margin >= kSureMargin * params.voxel)
    {
        shows.behind = offBox(seen, there, place.box, place.z_min, place.z_max, params.voxel);
    }
    return 2 * shows.shown() >= along * across * up && shows.empty();
}

/// Whether a look at a place is worth keeping over the one before it: it showed more of the place, or
/// as much a while later. Each one kept makes another copy of the object in the world's snapshot.
bool tellsMore(const PlaceLook& look, const PlaceLook& before)
{
    constexpr float  kMore  = 0.1F;
    constexpr double kLater = 10.0;
    return look.shown + look.hidden > 0.0F &&
           (look.shown > before.shown + kMore || before.stamp <= 0.0 ||
            (look.stamp - before.stamp > kLater && look.shown + kMore > before.shown));
}

/// Whether @p seen looks past the space between @p a and @p b, tables or shelves, where one top
/// that has them for its ends would span it: they are two.
bool looksBetween(
    const ViewedDepth& seen, const MappedObject& a, const MappedObject& b,
    const ObjectMapParams& params)
{
    // Around the height of a top: one a few centimetres off its mapped height still stops a view of
    // one of these, from above as from below.
    constexpr std::array<double, 4> kLevels{ -1.5, -0.5, 0.5, 1.5 };
    constexpr int                   kLeast = 3;  // Places between them, a voxel or more apart.
    constexpr int                   kMost  = 8;
    const Eigen::Vector2d           to =
        detail::nearestWithin(b.box(), detail::nearestWithin(a.box(), b.box_centre));
    const Eigen::Vector2d from = detail::nearestWithin(a.box(), to);
    // Their edges may be a voxel off.
    const double wide   = (to - from).norm() - (2.0 * params.voxel);
    const int    places = std::min(kMost, static_cast<int>(wide / params.voxel));
    if (places < kLeast)
    {
        return false;
    }
    const auto no_ground = [] { return -std::numeric_limits<double>::infinity(); };
    const auto is_past   = [&](const Eigen::Vector2d& at, double height) {
        const Eigen::Vector3d point  = seen.inCamera({ at.x(), at.y(), height });
        float                 beyond = 0.0F;
        return point.z() <= params.max_depth &&
               seen.at(point, params.miss_margin, no_ground, beyond) == Sight::kPast;
    };
    int open = 0;
    for (int place = 0; place < places; ++place)
    {
        const double share =
            (params.voxel + (wide * (place + 0.5) / places)) / (wide + (2.0 * params.voxel));
        const Eigen::Vector2d at = from + (share * (to - from));
        open += std::ranges::all_of(
                    kLevels,
                    [&](double level) {
                        return is_past(at, a.top + (level * params.voxel)) &&
                               is_past(at, b.top + (level * params.voxel));
                    }) ?
                    1 :
                    0;
    }
    return open >= kLeast;
}

/// The id of the one of @p objects that shows where most of the @p hidden points would be, in the
/// camera's frame; 0 when none does for at least half of them.
int hiderOf(
    int id, std::span<const Eigen::Vector3d> hidden, const ViewedDepth& seen,
    std::span<const MappedObject> objects, double voxel)
{
    constexpr std::size_t kAsked = 16;
    const std::size_t     step   = std::max<std::size_t>(1, hidden.size() / kAsked);
    std::map<int, int>    shows;
    int                   asked = 0;
    for (std::size_t n = 0; n < hidden.size(); n += step)
    {
        const std::optional<Eigen::Vector3d> at = seen.shownAt(hidden[n]);
        if (!at)
        {
            continue;
        }
        ++asked;
        // The smallest it lies in: a cup on a table is in the table's box too.
        const MappedObject* shown = nullptr;
        for (const MappedObject& object : objects)
        {
            if (object.id != id && object.state != ObjectState::kRemoved &&
                object.guess() == nullptr && at->z() >= object.z_min - voxel &&
                at->z() <= object.z_max + voxel &&
                detail::within(object.box(), at->head<2>(), voxel) &&
                (shown == nullptr || object.box_size.prod() < shown->box_size.prod()))
            {
                shown = &object;
            }
        }
        shows[shown == nullptr ? 0 : shown->id] += 1;
    }
    const auto most = std::ranges::max_element(shows, {}, &std::pair<const int, int>::second);
    return most != shows.end() && 2 * most->second >= asked ? most->first : 0;
}

/// Marks the places @p object is expected at, other than the one it is taken to be at, that @p seen
/// shows empty.
void lookAtPlaces(MappedObject& object, const ViewedDepth& seen, const ObjectMapParams& params)
{
    const double now = seen.view().stamp;
    for (ExpectedPlace& place : object.expected)
    {
        if (place.isGuess() || !place.room.empty() ||
            now - place.last_empty < params.view_absence_gap_s)
        {
            continue;
        }
        const Eigen::Vector3d centre(
            place.box.centre.x(),
            place.box.centre.y(),
            0.5 * (place.z_min + place.z_max));
        const double away = seen.inCamera(centre).z();
        if (away >= params.min_depth && away <= params.miss_range && showsEmpty(seen, place, params))
        {
            place.last_empty = now;
        }
    }
}

}  // namespace

bool ObjectMap::replaces(const MappedObject& other, const MappedObject& object) const
{
    // Surface on surface, either way round: what merely stands there, on or around it, is no proof.
    constexpr double kSamePlace = 0.6;
    return other.id != object.id && confirmed(other) && !isSupport(other.label()) &&
           !alike(other, object) && other.standsSince() > object.last_seen &&
           overlap(object.voxels, other.voxels, kSamePlace) >= kSamePlace &&
           overlap(other.voxels, object.voxels, kSamePlace) >= kSamePlace;
}

void ObjectMap::miss(
    MappedObject& object, double stamp, SourceId source, SensorReliability reliability)
{
    object.existence.observe(stamp, false, reliability);
    object.touched_by = source;
    settle(object, stamp);
    if (object.state != ObjectState::kRemoved)
    {
        missed_.push_back(object.id);
    }
}

double ObjectMap::missMargin(const MappedObject& object) const
{
    return marginBehind(std::min(object.box_size.maxCoeff(), object.height()), params_);
}

void ObjectMap::clearView(const DepthView& view, std::span<const int> matched)
{
    ++version_;
    if (view.depth.data == nullptr || view.depth.width != view.intrinsics.width ||
        view.depth.height != view.intrinsics.height)
    {
        return;
    }
    const bool can_clear = view.motion == FrameMotion::kStill;
    // How far the view's pose may be off; only what it saw through all around counts as gone.
    const ViewedDepth seen(
        view,
        { .pose_error_rad = can_clear ? params_.still_pose_error_rad : params_.moving_pose_error_rad,
          .voxel     = params_.voxel,
          .min_depth = params_.min_depth });
    // What stands on the tops, which a view may show where it measures a top's height.
    std::vector<Footprint> standing;
    for (const MappedObject& object : objects_)
    {
        if (object.state != ObjectState::kRemoved && !isSupport(object.label()) &&
            (object.centroid - view.map_from_camera.translation()).norm() <=
                params_.miss_range + params_.miss_margin)
        {
            standing.push_back(object.box());
        }
    }
    std::vector<const MappedObject*> supports;
    for (const MappedObject& object : objects_)
    {
        if (can_clear && object.state != ObjectState::kRemoved && isSupport(object.label()))
        {
            supports.push_back(&object);
        }
    }
    for (std::size_t i = 0; i < supports.size(); ++i)
    {
        for (const MappedObject* other : std::span(supports).subspan(i + 1))
        {
            if (mayBeEnds(*supports[i], *other) && looksBetween(seen, *supports[i], *other, params_))
            {
                open_between_.insert(std::minmax(supports[i]->id, other->id));
            }
        }
    }
    std::vector<const MappedObject*> found;
    for (const int id : matched)
    {
        if (const MappedObject* object = std::as_const(*this).find(id); object != nullptr)
        {
            found.push_back(object);
        }
    }
    std::vector<std::uint64_t>   kept;
    std::vector<Eigen::Vector3d> hidden;  // Where the object's hidden voxels are, for its hider.
    std::vector<Eigen::Vector3d> there;   // And those that show something about there.
    for (MappedObject& object : objects_)
    {
        if (can_clear)
        {
            lookAtPlaces(object, seen, params_);
        }
        if (object.state == ObjectState::kRemoved)
        {
            continue;
        }
        // What the view detected is there: it can only lose the voxels the view sees past. Where a
        // hand put something down is a guess, for a still view that would find it beside to judge.
        const bool detected = std::ranges::find(matched, object.id) != matched.end();
        // One taken before that says nothing of it.
        const ExpectedPlace* guess = object.guess();
        if (((detected || guess != nullptr) && !can_clear) ||
            (guess != nullptr && view.stamp <= guess->since))
        {
            continue;
        }
        const Eigen::Vector3d centre = seen.inCamera(object.centroid);
        if (centre.z() < params_.min_depth || centre.z() > params_.miss_range)
        {
            continue;
        }
        const double margin = missMargin(object);
        // Its bottom layer is where it touched what it stood on, which is still there; with
        // nothing above it, the base itself is all the evidence there is.
        const double bottom = object.z_min + params_.voxel;
        const auto   above =
            static_cast<int>(std::ranges::count_if(object.voxels, [&](std::uint64_t key) {
                return centreOf(key).z() > bottom;
            }));
        // What shows where it stood once it is gone is the top it stood on, as near as the edge of
        // anything there: no sign of it. A camera below that top sees its front, not it. Measured
        // only for an object that something shows just behind.
        std::optional<double> measured_ground;
        const auto            ground = [&] {
            if (!measured_ground)
            {
                const auto top  = topAround(seen, object, standing, params_.voxel);
                measured_ground = top && seen.height() > *top + (2.0 * params_.voxel) ?
                                                 *top + kTopRoughness :
                                                 -std::numeric_limits<double>::infinity();
            }
            return *measured_ground;
        };
        PlaceSight shows;
        kept.clear();
        hidden.clear();
        there.clear();
        for (const std::uint64_t key : object.voxels)
        {
            const Eigen::Vector3d voxel = centreOf(key);
            const Eigen::Vector3d point = seen.inCamera(voxel);
            float                 past  = 0.0F;
            // On the base, what shows is what it stood on as much as the object.
            const Sight sight = above > 0 && voxel.z() <= bottom ?
                                    Sight::kUnseen :
                                    seen.at(point, margin, ground, past);
            shows.past += sight == Sight::kPast ? 1 : 0;
            if (sight == Sight::kThere)
            {
                there.push_back(point);
            }
            else if (sight == Sight::kHidden)
            {
                hidden.push_back(point);
            }
            // Free space needs the full margin: a voxel at an object's silhouette sees what stands
            // just behind it.
            if (!can_clear || sight != Sight::kPast || past <= point.z() + params_.miss_margin)
            {
                kept.push_back(key);
            }
        }
        shows.there        = static_cast<int>(there.size());
        const int evidence = shows.shown();
        const int counted  = above > 0 ? above : static_cast<int>(object.voxels.size());
        // Half of a small object, and of a large one as much: the rim of one in a corner of the
        // picture, which is all that a camera close above its neighbour has of it, tells nothing.
        const int needed = std::max(3, std::min(counted, 24) / 2);
        // Mostly seen through, it is gone from here, or what the view shows of it is: its voxels
        // stay, or what remained would read as present. Seen well enough, that is an absence.
        if (!detected && shows.past > 0 && margin >= kSureMargin * params_.voxel)
        {
            shows.behind =
                offBox(seen, there, object.box(), object.z_min, object.top, params_.voxel);
        }
        // The faces of a measured box may be air: it is gone once nothing shows in the box either.
        const auto shows_within = [&] {
            constexpr double    kLeastShare = 0.02;
            const MeasuredSpace space(
                object,
                objects_,
                view.map_from_camera.translation(),
                params_.voxel);
            int shown  = 0;
            int within = 0;
            for (const std::uint64_t key : object.voxels)
            {
                if (const auto at = seen.shownAt(seen.inCamera(centreOf(key))))
                {
                    ++shown;
                    within += space.holds(*at) ? 1 : 0;
                }
            }
            return within >= std::max(3.0, kLeastShare * shown);
        };
        const bool past = !detected && shows.empty() && !(object.whole && shows_within());
        if (past || (!detected && can_clear && std::ranges::any_of(found, [&](const auto* other) {
                return replaces(*other, object);
            })))
        {
            const double gap = object.guess() != nullptr ?
                                   std::max(params_.view_absence_gap_s, kGuessLookS) :
                                   params_.view_absence_gap_s;
            if (evidence >= needed && (!object.existence.missedSinceDetected() ||
                                       view.stamp - object.existence.lastAbsent() >= gap))
            {
                SensorReliability reliability = reliabilityOf(view.source);
                if (object.guess() != nullptr)
                {
                    reliability.p_miss = std::max(reliability.p_miss, kMissedBeside);
                }
                miss(object, view.stamp, view.source, reliability);
            }
            continue;
        }
        if (!detected && can_clear && view.stamp > object.existence.lastDetected())
        {
            const auto      whole = static_cast<float>(counted);
            const PlaceLook look{ .stamp  = view.stamp,
                                  .shown  = static_cast<float>(evidence) / whole,
                                  .hidden = static_cast<float>(hidden.size()) / whole,
                                  .behind = 0 };
            if (tellsMore(look, object.look))
            {
                object.look        = look;
                object.look.behind = hiderOf(object.id, hidden, seen, objects_, params_.voxel);
            }
        }
        if (kept.size() != object.voxels.size() && (detected || !object.whole) &&
            static_cast<int>(kept.size()) >= params_.min_voxels)
        {
            object.voxels.assign(kept.begin(), kept.end());
            refreshShape(object);
        }
    }
}

void ObjectMap::clearScan(const ScanView& scan)
{
    if (scan.points.empty() || !scan.steady)
    {
        return;
    }
    const double bin     = std::max(params_.scan_bin_rad, 1e-3);
    const int    columns = static_cast<int>(std::ceil(2.0 * std::numbers::pi / bin));
    const int    rows    = static_cast<int>(std::ceil(std::numbers::pi / bin));
    struct Bin
    {
        int column;
        int row;
    };
    const auto bin_of = [&](const Eigen::Vector3d& offset, double range) {
        const double azimuth = std::atan2(offset.y(), offset.x()) + std::numbers::pi;
        const double elevation =
            std::asin(std::clamp(offset.z() / range, -1.0, 1.0)) + (0.5 * std::numbers::pi);
        return Bin{ .column = std::min(columns - 1, static_cast<int>(azimuth / bin)),
                    .row    = std::min(rows - 1, static_cast<int>(elevation / bin)) };
    };
    const auto nearest_in = [&](Bin at) -> float& {
        return scan_nearest_
            [(static_cast<std::size_t>(at.row) * static_cast<std::size_t>(columns)) +
             static_cast<std::size_t>(at.column)];
    };
    // The nearest return in each direction: a voxel is gone only where every ray past it went on.
    scan_nearest_.assign(
        static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows),
        std::numeric_limits<float>::infinity());
    const Eigen::Vector3d origin = scan.origin.cast<double>();
    for (const Eigen::Vector3f& point : scan.points)
    {
        const Eigen::Vector3d offset = point.cast<double>() - origin;
        const double          range  = offset.norm();
        if (range >= params_.min_depth)
        {
            float& nearest = nearest_in(bin_of(offset, range));
            nearest        = std::min(nearest, static_cast<float>(range));
        }
    }
    // Whether every ray within `around` bins of a direction went on past `beyond`.
    const auto all_past = [&](Bin at, int around, double beyond) {
        for (int row = std::max(0, at.row - around); row <= std::min(rows - 1, at.row + around);
             ++row)
        {
            for (int step = -around; step <= around; ++step)
            {
                if (nearest_in({ .column = (at.column + step + columns) % columns, .row = row }) <=
                    beyond)
                {
                    return false;
                }
            }
        }
        return true;
    };
    bool changed = false;
    for (MappedObject& object : objects_)
    {
        const double away = (object.centroid - origin).norm();
        if (object.state == ObjectState::kRemoved || !confirmed(object) ||
            object.guess() != nullptr || away > params_.miss_range ||
            scan.stamp - object.existence.lastAbsent() < params_.scan_absence_gap_s)
        {
            continue;
        }
        // A scan names nothing: a small thing a little beside its mapped place, as after a map was
        // loaded, would read as gone. The cameras judge it, which see that it is there.
        if (object.box_size.minCoeff() <= params_.position_tolerance)
        {
            continue;
        }
        // A scan has a ray or two for a small thing, which can pass just beside it, and comes
        // whether the robot stands or walks: as far round as a moving view, all of it must go on.
        const int around = static_cast<int>(std::ceil(
            (params_.moving_pose_error_rad +
             (0.5 * params_.voxel / std::max(away, params_.min_depth))) /
            bin));
        // What a ray hits that near behind a thing may be the thing, a little off its mapped place.
        const double margin = std::max(missMargin(object), params_.position_tolerance);
        const double bottom = object.z_min + params_.voxel;
        const auto   above =
            static_cast<int>(std::ranges::count_if(object.voxels, [&](std::uint64_t key) {
                return centreOf(key).z() > bottom;
            }));
        // The same table a little farther on, measured since, is within the margin too.
        std::vector<const MappedObject*> since;
        for (const MappedObject& other : objects_)
        {
            if (object.whole && measuredSince(other, object) &&
                detail::footprintsMeet(other.box(), object.box(), margin))
            {
                since.push_back(&other);
            }
        }
        PlaceSight shows;
        for (const std::uint64_t key : object.voxels)
        {
            const Eigen::Vector3d voxel = centreOf(key);
            if (above > 0 && voxel.z() <= bottom)
            {
                continue;  // What it stood on is still there.
            }
            const Eigen::Vector3d offset = voxel - origin;
            const double          range  = offset.norm();
            if (range < params_.min_depth)
            {
                continue;
            }
            const Bin    at      = bin_of(offset, range);
            const double nearest = nearest_in(at);
            if (!std::isfinite(nearest))
            {
                continue;  // No ray that way.
            }
            if (nearest > range + margin)
            {
                shows.past += all_past(at, around, range + margin) ? 1 : 0;
                continue;
            }
            // Its near side hides its far one from the scan: that is the object too.
            const Eigen::Vector3d hit = origin + (offset * (nearest / range));
            const bool own = hit.z() >= object.z_min && hit.z() <= object.z_max + margin &&
                             detail::within(object.box(), hit.head<2>(), margin) &&
                             std::ranges::none_of(since, [&](const MappedObject* other) {
                                 return isPartOf(*other, hit, 0.5 * params_.voxel);
                             });
            shows.there += own ? 1 : 0;
        }
        const int counted = above > 0 ? above : static_cast<int>(object.voxels.size());
        const int needed  = std::min(6, std::max(3, std::min(counted, 24) / 2));
        if (shows.shown() < needed || !shows.empty())
        {
            continue;
        }
        if (object.whole)
        {
            constexpr int       kLeast = 3;
            const MeasuredSpace space(object, objects_, origin, params_.voxel);
            if (std::ranges::count_if(scan.points, [&](const Eigen::Vector3f& point) {
                    return space.holds(point.cast<double>());
                }) >= kLeast)
            {
                continue;  // It passes between the legs of a table.
            }
        }
        miss(object, scan.stamp, scan.source, reliabilityOf(scan.source));
        changed = true;
    }
    version_ += changed ? 1 : 0;
}

}  // namespace canopy
