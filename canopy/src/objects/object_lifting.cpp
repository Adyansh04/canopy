/**
 * @file object_lifting.cpp
 * @brief Masks and depth into voxels, and the absence a clear view of an empty spot shows.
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

using detail::depthAt;
using detail::shiftedKey;
using detail::thinned;

std::optional<ObjectMap::Lifted>
ObjectMap::lift(const MaskInput& mask, const FrameInput& frame) const
{
    const Intrinsics& k = frame.intrinsics;
    if (mask.mask == nullptr || mask.width <= 0 || mask.height <= 0 || frame.depth.data == nullptr)
    {
        return std::nullopt;
    }

    // Mask pixels two pixels in from its edge: the rim straddles depth edges and drags in the
    // background. Small masks keep their rim; they have little else.
    const bool erode  = mask.width * mask.height > 400;
    const auto inside = [&mask](int u, int v) {
        return u >= 0 && v >= 0 && u < mask.width && v < mask.height &&
               mask.mask[(static_cast<std::size_t>(v) * mask.width) + u] != 0;
    };
    std::vector<std::pair<int, int>> pixels;
    for (int v = 0; v < mask.height; ++v)
    {
        for (int u = 0; u < mask.width; ++u)
        {
            if (!inside(u, v))
            {
                continue;
            }
            if (erode &&
                !(inside(u - 2, v) && inside(u + 2, v) && inside(u, v - 2) && inside(u, v + 2)))
            {
                continue;
            }
            pixels.emplace_back(u + mask.x, v + mask.y);
        }
    }
    pixels = thinned(pixels, static_cast<std::size_t>(params_.max_points));

    std::vector<std::uint64_t>                 keys;
    std::vector<std::pair<std::uint64_t, int>> rows;  // Each point's voxel and image row.
    keys.reserve(pixels.size());
    for (const auto& [u, v] : pixels)
    {
        if (u < 0 || v < 0 || u >= frame.depth.width || v >= frame.depth.height)
        {
            continue;
        }
        const float z = depthAt(frame.depth, u, v);
        if (!std::isfinite(z) || z < params_.min_depth || z > params_.max_depth)
        {
            continue;
        }
        const Eigen::Vector3d in_camera((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z);
        const Eigen::Vector3d point = frame.map_from_camera * in_camera;
        if (point.z() < params_.floor_cut ||
            (frame.base_from_map && params_.self_box.contains(*frame.base_from_map * point)))
        {
            continue;
        }
        keys.push_back(keyOf(point));
        rows.emplace_back(keys.back(), v);
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    if (static_cast<int>(keys.size()) < params_.min_voxels)
    {
        return std::nullopt;
    }

    // Largest 26-connected cluster: whatever the mask caught behind the object falls away.
    std::vector<int> parent(keys.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto find = [&parent](int node) {
        while (parent[static_cast<std::size_t>(node)] != node)
        {
            auto& up = parent[static_cast<std::size_t>(node)];
            up       = parent[static_cast<std::size_t>(up)];
            node     = up;
        }
        return node;
    };
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            for (int dy = -1; dy <= 1; ++dy)
            {
                for (int dz = -1; dz <= 1; ++dz)
                {
                    const std::uint64_t neighbour = shiftedKey(keys[i], dx, dy, dz);
                    if (neighbour <= keys[i])
                    {
                        continue;  // Each pair once, from its lower key.
                    }
                    const auto found = std::lower_bound(keys.begin(), keys.end(), neighbour);
                    if (found != keys.end() && *found == neighbour)
                    {
                        const int a = find(static_cast<int>(i));
                        const int b = find(static_cast<int>(found - keys.begin()));
                        parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
                    }
                }
            }
        }
    }
    std::vector<int> size(keys.size(), 0);
    int              largest = 0;
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        const int root = find(static_cast<int>(i));
        if (++size[static_cast<std::size_t>(root)] > size[static_cast<std::size_t>(largest)])
        {
            largest = root;
        }
    }

    Lifted lifted;
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        if (find(static_cast<int>(i)) == largest)
        {
            lifted.voxels.push_back(keys[i]);
            lifted.centroid += centreOf(keys[i]);
        }
    }
    if (static_cast<int>(lifted.voxels.size()) < params_.min_voxels)
    {
        return std::nullopt;
    }
    lifted.centroid /= static_cast<double>(lifted.voxels.size());

    // The view went past the object's top when its highest points are not all in the image's
    // top rows: a shelf taller than the camera looks is cut off there, a table's top runs down.
    double top = std::numeric_limits<double>::lowest();
    for (const std::uint64_t key : lifted.voxels)
    {
        top = std::max(top, centreOf(key).z());
    }
    const int edge  = frame.depth.height / 10;
    lifted.top_seen = std::ranges::any_of(rows, [&](const auto& point) {
        return point.second >= edge && centreOf(point.first).z() >= top - params_.voxel &&
               std::binary_search(lifted.voxels.begin(), lifted.voxels.end(), point.first);
    });
    return lifted;
}

void ObjectMap::checkAbsence(const FrameInput& frame, const std::vector<int>& matched)
{
    ++version_;
    if (frame.depth.data == nullptr || frame.depth.width != frame.intrinsics.width ||
        frame.depth.height != frame.intrinsics.height)
    {
        return;
    }
    const Intrinsics&       k               = frame.intrinsics;
    const Eigen::Isometry3d camera_from_map = frame.map_from_camera.inverse();
    for (MappedObject& object : objects_)
    {
        if (object.state == ObjectState::kRemoved ||
            std::find(matched.begin(), matched.end(), object.id) != matched.end())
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
            const float measured = depthAt(frame.depth, u, v);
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
