/**
 * @file object_lifting.cpp
 * @brief The absence a clear view of an empty spot shows.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{

using detail::thinned;

void ObjectMap::checkAbsence(const DepthView& view, std::span<const int> matched)
{
    ++version_;
    if (view.depth.data == nullptr || view.depth.width != view.intrinsics.width ||
        view.depth.height != view.intrinsics.height)
    {
        return;
    }
    const Intrinsics&       k               = view.intrinsics;
    const Eigen::Isometry3d camera_from_map = view.map_from_camera.inverse();
    for (MappedObject& object : objects_)
    {
        if (object.state == ObjectState::kRemoved ||
            std::ranges::find(matched, object.id) != matched.end())
        {
            continue;
        }
        const Eigen::Vector3d centre = camera_from_map * object.centroid;
        if (centre.z() < params_.min_depth || centre.z() > params_.miss_range)
        {
            continue;
        }
        // Small objects need a small margin: a mug gone from a table leaves the table top only a
        // few centimetres behind where the mug was. Its bottom layer is left out: that is where
        // it touched the table, and the table is still there.
        const double extent =
            std::max({ object.box_size.x(), object.box_size.y(), object.height() });
        const double margin = std::clamp(0.25 * extent, 0.75 * params_.voxel, params_.miss_margin);
        std::vector<std::uint64_t> above;
        for (const std::uint64_t key : object.voxels)
        {
            if (centreOf(key).z() > object.z_min + params_.voxel)
            {
                above.push_back(key);
            }
        }
        const std::vector<std::uint64_t> sample =
            thinned(above.empty() ? object.voxels : above, 24);
        // A mug has a handful of voxels; demand half of them, at least three and at most six.
        const int needed  = std::min(6, std::max(3, static_cast<int>(sample.size()) / 2));
        int       through = 0;
        int       present = 0;
        for (const std::uint64_t key : sample)
        {
            const Eigen::Vector3d point = camera_from_map * centreOf(key);
            if (point.z() < params_.min_depth)
            {
                continue;
            }
            const int u = static_cast<int>(std::lround((k.fx * point.x() / point.z()) + k.cx));
            const int v = static_cast<int>(std::lround((k.fy * point.y() / point.z()) + k.cy));
            // Keep off the border, where the detector itself cuts objects off.
            if (u < k.width / 20 || v < k.height / 20 || u >= k.width - (k.width / 20) ||
                v >= k.height - (k.height / 20))
            {
                continue;
            }
            const float measured = view.depth.at(u, v);
            if (!std::isfinite(measured) || measured <= 0.0F)
            {
                continue;
            }
            if (measured > point.z() + margin)
            {
                ++through;
            }
            else if (measured > point.z() - margin)
            {
                ++present;
            }
        }
        const int evidence = through + present;
        if (evidence < needed)
        {
            continue;
        }
        if (through >= (7 * evidence) / 10)
        {
            ++object.misses;
            if (object.misses >= params_.remove_after)
            {
                object.state = ObjectState::kRemoved;
            }
            else if (object.misses >= params_.stale_after)
            {
                object.state = ObjectState::kStale;
            }
        }
    }
}

}  // namespace canopy
