/**
 * @file ray_clearing.cpp
 * @brief What a depth view shows of the objects in it: voxels it sees through, and absence.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{
namespace
{

/// How likely a view past the spot where a hand let go misses the object, which came to rest beside
/// it: as likely as not, so that it takes more than one such view to call it gone.
constexpr double kMissedBeside = 0.5;

/// The nearest depth among the pixels within @p radius of (u, v), once every one that has depth
/// sees farther than @p beyond_m, as a pose that far off would have; nullopt at the first that
/// does not. Infinity where no pixel there has depth.
std::optional<float> nearestPast(const DepthImage& depth, int u, int v, int radius, double beyond_m)
{
    const int step    = std::max(1, radius / 2);
    float     nearest = std::numeric_limits<float>::infinity();
    for (int dv = -radius; dv <= radius; dv += step)
    {
        for (int du = -radius; du <= radius; du += step)
        {
            const float measured = depth.at(
                std::clamp(u + du, 0, depth.width - 1),
                std::clamp(v + dv, 0, depth.height - 1));
            if (std::isfinite(measured) && measured > 0.0F)
            {
                if (measured <= beyond_m)
                {
                    return std::nullopt;
                }
                nearest = std::min(nearest, measured);
            }
        }
    }
    return nearest;
}

}  // namespace

void ObjectMap::clearView(const DepthView& view, std::span<const int> matched)
{
    ++version_;
    if (view.depth.data == nullptr || view.depth.width != view.intrinsics.width ||
        view.depth.height != view.intrinsics.height)
    {
        return;
    }
    const Intrinsics&       k               = view.intrinsics;
    const Eigen::Isometry3d camera_from_map = view.map_from_camera.inverse();
    // Off the image border, where the detector itself cuts objects off.
    const int  border_u  = k.width / 20;
    const int  border_v  = k.height / 20;
    const bool can_clear = view.motion == FrameMotion::kStill;
    // How far the view's pose may be off; only what it saw through all around counts as gone.
    const double pose_error =
        can_clear ? params_.still_pose_error_rad : params_.moving_pose_error_rad;
    std::vector<std::uint64_t> kept;
    for (MappedObject& object : objects_)
    {
        if (object.state == ObjectState::kRemoved)
        {
            continue;
        }
        // What the view detected is there: it can only lose the voxels the view sees past. Where a
        // hand put something down is a guess, for a still view that would find it beside to judge.
        const bool detected = std::ranges::find(matched, object.id) != matched.end();
        if ((detected || object.placed) && !can_clear)
        {
            continue;
        }
        const Eigen::Vector3d centre = camera_from_map * object.centroid;
        if (centre.z() < params_.min_depth || centre.z() > params_.miss_range)
        {
            continue;
        }
        // Small objects need a small margin to be missed: a mug gone from a table leaves the
        // table top only a few centimetres behind where the mug was.
        const double extent =
            std::max({ object.box_size.x(), object.box_size.y(), object.height() });
        const double margin = std::clamp(0.25 * extent, 0.75 * params_.voxel, params_.miss_margin);
        // Its bottom layer is where it touched what it stood on, which is still there; with
        // nothing above it, the base itself is all the evidence there is.
        const double bottom = object.z_min + params_.voxel;
        const auto   above =
            static_cast<int>(std::ranges::count_if(object.voxels, [&](std::uint64_t key) {
                return centreOf(key).z() > bottom;
            }));
        int through = 0;
        int present = 0;
        kept.clear();
        for (const std::uint64_t key : object.voxels)
        {
            const Eigen::Vector3d voxel   = centreOf(key);
            const bool            on_base = above > 0 && voxel.z() <= bottom;
            const Eigen::Vector3d point   = camera_from_map * voxel;
            bool                  free    = false;
            if (point.z() >= params_.min_depth)
            {
                const int u = static_cast<int>(std::lround((k.fx * point.x() / point.z()) + k.cx));
                const int v = static_cast<int>(std::lround((k.fy * point.y() / point.z()) + k.cy));
                if (u >= border_u && v >= border_v && u < k.width - border_u &&
                    v < k.height - border_v)
                {
                    const float measured = view.depth.at(u, v);
                    if (std::isfinite(measured) && measured > 0.0F && !on_base)
                    {
                        // A voxel stands for whatever lies in it, a small object's top half a
                        // voxel below its centre: all of it must be seen past, and as far round
                        // as the view's pose may be off.
                        const int radius = static_cast<int>(
                            std::ceil((pose_error + (0.5 * params_.voxel / point.z())) * k.fx));
                        const std::optional<float> past =
                            measured > point.z() + margin ?
                                nearestPast(view.depth, u, v, radius, point.z() + margin) :
                                std::nullopt;
                        const bool seen_through = past.has_value();
                        // Free space needs the full margin: a voxel at an object's silhouette
                        // sees what stands just behind it.
                        free = can_clear && seen_through && *past > point.z() + params_.miss_margin;
                        through += seen_through ? 1 : 0;
                        present += !seen_through && measured > point.z() - margin ? 1 : 0;
                    }
                }
            }
            if (!free)
            {
                kept.push_back(key);
            }
        }
        const int evidence = through + present;
        const int counted  = above > 0 ? above : static_cast<int>(object.voxels.size());
        const int needed   = std::min(6, std::max(3, std::min(counted, 24) / 2));
        // Mostly seen through, it is gone from here, or what the view shows of it is: its voxels
        // stay, or what remained would read as present. Seen well enough, that is an absence.
        if (!detected && through > 0 && through >= (7 * evidence) / 10)
        {
            if (evidence >= needed &&
                view.stamp - object.existence.lastAbsent() >= params_.view_absence_gap_s)
            {
                SensorReliability reliability = reliabilityOf(view.source);
                if (object.placed)
                {
                    reliability.p_miss = std::max(reliability.p_miss, kMissedBeside);
                }
                object.existence.observe(view.stamp, false, reliability);
                object.touched_by = view.source;
                settle(object, view.stamp);
                if (object.state != ObjectState::kRemoved)
                {
                    missed_.push_back(object.id);
                }
            }
            continue;
        }
        if (kept.size() != object.voxels.size() &&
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
        if (object.state == ObjectState::kRemoved || !confirmed(object) || object.placed ||
            away > params_.miss_range ||
            scan.stamp - object.existence.lastAbsent() < params_.scan_absence_gap_s)
        {
            continue;
        }
        // A scan has a ray or two for a small thing, which can pass just beside it, and comes
        // whether the robot stands or walks: as far round as a moving view, all of it must go on.
        const int    around = static_cast<int>(std::ceil(
            (params_.moving_pose_error_rad +
             (0.5 * params_.voxel / std::max(away, params_.min_depth))) /
            bin));
        const double extent =
            std::max({ object.box_size.x(), object.box_size.y(), object.height() });
        const double margin = std::clamp(0.25 * extent, 0.75 * params_.voxel, params_.miss_margin);
        const double bottom = object.z_min + params_.voxel;
        const auto   above =
            static_cast<int>(std::ranges::count_if(object.voxels, [&](std::uint64_t key) {
                return centreOf(key).z() > bottom;
            }));
        int through = 0;
        int present = 0;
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
                through += all_past(at, around, range + margin) ? 1 : 0;
                continue;
            }
            // Its near side hides its far one from the scan: that is the object too.
            const Eigen::Vector3d hit = origin + (offset * (nearest / range));
            const bool own = hit.z() >= object.z_min && hit.z() <= object.z_max + margin &&
                             detail::within(object.box(), hit.head<2>(), margin);
            present += own ? 1 : 0;
        }
        const int evidence = through + present;
        const int counted  = above > 0 ? above : static_cast<int>(object.voxels.size());
        const int needed   = std::min(6, std::max(3, std::min(counted, 24) / 2));
        if (evidence >= needed && through >= (7 * evidence) / 10)
        {
            object.existence.observe(scan.stamp, false, reliabilityOf(scan.source));
            object.touched_by = scan.source;
            settle(object, scan.stamp);
            if (object.state != ObjectState::kRemoved)
            {
                missed_.push_back(object.id);
            }
            changed = true;
        }
    }
    version_ += changed ? 1 : 0;
}

}  // namespace canopy
