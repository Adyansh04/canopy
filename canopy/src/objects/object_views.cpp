/**
 * @file object_views.cpp
 * @brief Where an object shows in a camera frame, for a crop of one no mask has outlined.
 */

#include <algorithm>
#include <cmath>

#include "canopy/objects/object_map.hpp"

namespace canopy
{

std::optional<ObjectSilhouette>
ObjectMap::silhouette(const MappedObject& object, const DepthView& view, int min_size_px) const
{
    const Intrinsics& k = view.intrinsics;
    if (object.voxels.empty() || view.depth.data == nullptr || view.depth.width != k.width ||
        view.depth.height != k.height)
    {
        return std::nullopt;
    }
    const Eigen::Isometry3d camera_from_map = view.map_from_camera.inverse();
    // Its own front stands before its back: only depth nearer than its whole extent occludes it.
    const double extent =
        std::max({ object.box_size.x(), object.box_size.y(), object.height(), params_.voxel });
    struct Splat
    {
        int u;
        int v;
        int radius;
    };
    std::vector<Splat> splats;
    splats.reserve(object.voxels.size());
    int x0 = k.width;
    int y0 = k.height;
    int x1 = -1;
    int y1 = -1;
    for (const std::uint64_t key : object.voxels)
    {
        const Eigen::Vector3d point = camera_from_map * centreOf(key);
        if (point.z() < params_.min_depth)
        {
            return std::nullopt;  // Partly behind the camera: not a whole view.
        }
        const int u = static_cast<int>(std::lround((k.fx * point.x() / point.z()) + k.cx));
        const int v = static_cast<int>(std::lround((k.fy * point.y() / point.z()) + k.cy));
        if (u < 0 || v < 0 || u >= k.width || v >= k.height)
        {
            return std::nullopt;  // Cut off by the frame's edge.
        }
        const float measured = view.depth.at(u, v);
        if (!std::isfinite(measured) || measured <= 0.0F)
        {
            continue;
        }
        if (measured < point.z() - extent)
        {
            return std::nullopt;  // Something stands in front of it.
        }
        const int radius =
            std::max(1, static_cast<int>(std::lround(0.5 * params_.voxel * k.fx / point.z())));
        splats.push_back({ u, v, radius });
        x0 = std::max(0, std::min(x0, u - radius));
        y0 = std::max(0, std::min(y0, v - radius));
        x1 = std::min(k.width - 1, std::max(x1, u + radius));
        y1 = std::min(k.height - 1, std::max(y1, v + radius));
    }
    if (splats.size() * 2 < object.voxels.size() || x1 - x0 + 1 < min_size_px ||
        y1 - y0 + 1 < min_size_px)
    {
        return std::nullopt;
    }
    ObjectSilhouette out{ .x = x0, .y = y0, .width = x1 - x0 + 1, .height = y1 - y0 + 1, .mask = {} };
    out.mask.assign(static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height), 0);
    for (const Splat& splat : splats)
    {
        for (int v = std::max(y0, splat.v - splat.radius);
             v <= std::min(y1, splat.v + splat.radius);
             ++v)
        {
            for (int u = std::max(x0, splat.u - splat.radius);
                 u <= std::min(x1, splat.u + splat.radius);
                 ++u)
            {
                out.mask[(static_cast<std::size_t>(v - y0) * out.width) + (u - x0)] = 255;
            }
        }
    }
    return out;
}

}  // namespace canopy
