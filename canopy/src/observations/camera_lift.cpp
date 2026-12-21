/**
 * @file camera_lift.cpp
 * @brief Masks over depth into points, clustered so what the mask caught behind the object falls
 *        away.
 */

#include "canopy/observations/camera_lift.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <utility>

#include "canopy/observations/voxel_keys.hpp"

namespace canopy
{
namespace
{

/// Returns a batch's scratch memory when the lift ends, however it ends.
class ScratchScope
{
public:
    explicit ScratchScope(ObservationBatch& batch)
      : batch_(batch)
    {}
    ScratchScope(const ScratchScope&)            = delete;
    ScratchScope& operator=(const ScratchScope&) = delete;
    ScratchScope(ScratchScope&&)                 = delete;
    ScratchScope& operator=(ScratchScope&&)      = delete;
    ~ScratchScope() { batch_.releaseScratch(); }

private:
    ObservationBatch& batch_;
};

}  // namespace

std::optional<Observation> liftMask(
    const MaskInput& mask, const FrameInput& frame, const LiftParams& params,
    ObservationBatch& batch)
{
    const Intrinsics& k = frame.intrinsics;
    if (mask.mask == nullptr || mask.width <= 0 || mask.height <= 0 || frame.depth.data == nullptr)
    {
        return std::nullopt;
    }
    const VoxelGrid            grid(params.voxel);
    const ScratchScope         scope(batch);
    std::pmr::memory_resource* scratch = batch.scratch();

    // Locals for what the loops read: through the references, every store would force a reload.
    const int                 width  = mask.width;
    const int                 height = mask.height;
    const std::uint8_t* const bits   = mask.mask;
    // Mask pixels two pixels in from its edge: the rim straddles depth edges and drags in the
    // background. Small masks keep their rim; they have little else.
    const bool erode  = width * height > 400;
    const auto inside = [width, height, bits](int u, int v) {
        return u >= 0 && v >= 0 && u < width && v < height &&
               bits[(static_cast<std::size_t>(v) * width) + u] != 0;
    };
    // Every pixel read, as v << 16 | u, then evenly thinned: the first, and every step-th after.
    std::pmr::vector<std::uint32_t> pixels(scratch);
    pixels.reserve(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    for (int v = 0; v < height; ++v)
    {
        for (int u = 0; u < width; ++u)
        {
            if (!inside(u, v) || (erode && !(inside(u - 2, v) && inside(u + 2, v) &&
                                             inside(u, v - 2) && inside(u, v + 2))))
            {
                continue;
            }
            pixels.push_back((static_cast<std::uint32_t>(v) << 16U) | static_cast<std::uint32_t>(u));
        }
    }
    const auto        limit = static_cast<std::size_t>(std::max(params.max_points, 1));
    const std::size_t step  = pixels.size() <= limit ? 1 : (pixels.size() + limit - 1) / limit;

    const DepthImage        depth           = frame.depth;
    const Eigen::Isometry3d map_from_camera = frame.map_from_camera;
    const bool              self            = frame.base_from_map.has_value();
    const Eigen::Isometry3d base_from_map =
        self ? *frame.base_from_map : Eigen::Isometry3d::Identity();
    const Eigen::AlignedBox3d                       self_box  = params.self_box;
    const double                                    min_depth = params.min_depth;
    const double                                    max_depth = params.max_depth;
    const double                                    floor_cut = params.floor_cut;
    const double                                    fx        = k.fx;
    const double                                    fy        = k.fy;
    const double                                    cx        = k.cx;
    const double                                    cy        = k.cy;
    const int                                       x0        = mask.x;
    const int                                       y0        = mask.y;
    std::pmr::vector<std::uint64_t>                 keys(scratch);
    std::pmr::vector<std::pair<std::uint64_t, int>> rows(scratch);  // Each point's voxel and row.
    keys.reserve((pixels.size() / step) + 1);
    rows.reserve((pixels.size() / step) + 1);
    for (std::size_t index = 0; index < pixels.size(); index += step)
    {
        const int pu = static_cast<int>(pixels[index] & 0xFFFFU) + x0;
        const int pv = static_cast<int>(pixels[index] >> 16U) + y0;
        if (pu < 0 || pv < 0 || pu >= depth.width || pv >= depth.height)
        {
            continue;
        }
        const float z = depth.at(pu, pv);
        if (!std::isfinite(z) || z < min_depth || z > max_depth)
        {
            continue;
        }
        const Eigen::Vector3d in_camera((pu - cx) * z / fx, (pv - cy) * z / fy, z);
        const Eigen::Vector3d point = map_from_camera * in_camera;
        if (point.z() < floor_cut || (self && self_box.contains(base_from_map * point)))
        {
            continue;
        }
        keys.push_back(grid.key(point));
        rows.emplace_back(keys.back(), pv);
    }
    std::ranges::sort(keys);
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    if (static_cast<int>(keys.size()) < params.min_voxels)
    {
        return std::nullopt;
    }

    // Largest 26-connected cluster: whatever the mask caught behind the object falls away.
    std::pmr::vector<int> parent(keys.size(), scratch);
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
                    const std::uint64_t neighbour = VoxelGrid::shifted(keys[i], dx, dy, dz);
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
    std::pmr::vector<int> size(keys.size(), 0, scratch);
    int                   largest = 0;
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        const int root = find(static_cast<int>(i));
        if (++size[static_cast<std::size_t>(root)] > size[static_cast<std::size_t>(largest)])
        {
            largest = root;
        }
    }
    std::pmr::vector<std::uint64_t> cluster(scratch);
    cluster.reserve(static_cast<std::size_t>(size[static_cast<std::size_t>(largest)]));
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        if (find(static_cast<int>(i)) == largest)
        {
            cluster.push_back(keys[i]);
        }
    }
    if (static_cast<int>(cluster.size()) < params.min_voxels)
    {
        return std::nullopt;
    }

    Observation observation;
    observation.stamp                       = frame.stamp;
    observation.label                       = batch.keepText(mask.label);
    observation.score                       = mask.score;
    const std::span<Eigen::Vector3f> points = batch.allocatePoints(cluster.size());
    double                           top    = std::numeric_limits<double>::lowest();
    for (std::size_t i = 0; i < cluster.size(); ++i)
    {
        const Eigen::Vector3d centre = grid.centre(cluster[i]);
        points[i]                    = centre.cast<float>();
        top                          = std::max(top, centre.z());
    }
    observation.points = points;
    if (!mask.embedding.empty())
    {
        const std::span<float> embedding = batch.allocateFloats(mask.embedding.size());
        std::ranges::copy(mask.embedding, embedding.begin());
        observation.embedding = embedding;
    }
    // The view went past the object's top when its highest points are not all in the image's
    // top rows: a shelf taller than the camera looks is cut off there, a table's top runs down.
    const int edge            = frame.depth.height / 10;
    observation.top_seen      = std::ranges::any_of(rows, [&](const auto& point) {
        return point.second >= edge && grid.centre(point.first).z() >= top - params.voxel &&
               std::ranges::binary_search(cluster, point.first);
    });
    observation.sensor_origin = frame.map_from_camera.translation().cast<float>();
    if (frame.base_from_map)
    {
        observation.base_origin = frame.base_from_map->inverse().translation().cast<float>();
    }
    return observation;
}

bool holdsAny(
    std::span<const Eigen::Vector3f> points, std::span<const Eigen::Vector3f> places, float margin_m)
{
    if (points.empty() || places.empty())
    {
        return false;
    }
    Eigen::AlignedBox3f box;
    for (const Eigen::Vector3f& point : points)
    {
        box.extend(point);
    }
    return std::ranges::any_of(places, [&](const Eigen::Vector3f& place) {
        return box.squaredExteriorDistance(place) <= margin_m * margin_m;
    });
}

double coveredShare(const MaskInput& part, const MaskInput& whole)
{
    const auto inside = [](const MaskInput& mask, int x, int y) {
        return x >= 0 && y >= 0 && x < mask.width && y < mask.height &&
               mask.mask
                       [(static_cast<std::size_t>(y) * static_cast<std::size_t>(mask.width)) +
                        static_cast<std::size_t>(x)] != 0;
    };
    int pixels  = 0;
    int covered = 0;
    for (int y = 0; y < part.height; ++y)
    {
        for (int x = 0; x < part.width; ++x)
        {
            if (inside(part, x, y))
            {
                ++pixels;
                covered += inside(whole, part.x + x - whole.x, part.y + y - whole.y) ? 1 : 0;
            }
        }
    }
    return pixels > 0 ? static_cast<double>(covered) / pixels : 0.0;
}

}  // namespace canopy
