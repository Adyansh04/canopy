/**
 * @file camera_lift.cpp
 * @brief Masks over depth into points, clustered so what the mask caught behind the object falls
 *        away.
 */

#include "canopy/observations/camera_lift.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <span>
#include <vector>

#include "canopy/detail/disjoint_sets.hpp"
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

/// Sets @p flags to 1 for each of the @p count pixels from @p row on that are in the mask together
/// with those @p rim beside them and @p rows above and below, and to 0 for the others.
void flagInside(
    const std::uint8_t* row, std::size_t count, std::ptrdiff_t rim, std::ptrdiff_t rows,
    std::uint8_t* __restrict flags)
{
    // No branch, which would be a guess at every edge, and nothing that keeps the compiler from
    // doing sixteen at once.
    const auto in = [row](std::ptrdiff_t at) { return row[at] != 0 ? 1 : 0; };
    for (std::ptrdiff_t u = 0; u < static_cast<std::ptrdiff_t>(count); ++u)
    {
        flags[u] = static_cast<std::uint8_t>(
            in(u)&in(u - rim) & in(u + rim) & in(u - rows) & in(u + rows));
    }
}

/// The pixels of @p mask to read, as v << 16 | u, row by row: the first, and of the others as many,
/// evenly apart, as make no more than @p most.
std::pmr::vector<std::uint32_t>
pixelsToRead(const MaskInput& mask, std::size_t most, std::pmr::memory_resource* memory)
{
    const auto width  = static_cast<std::size_t>(mask.width);
    const auto height = static_cast<std::size_t>(mask.height);
    // Only those two pixels in from the mask's edge: the rim straddles depth edges and drags in the
    // background. Small masks keep their rim; they have little else.
    const std::size_t rim = width * height > 400 ? 2 : 0;
    if (width <= 2 * rim || height <= 2 * rim)
    {
        return std::pmr::vector<std::uint32_t>(memory);
    }
    std::pmr::vector<std::uint8_t> flags(width * height, 0, memory);
    for (std::size_t v = rim; v + rim < height; ++v)
    {
        const std::size_t first = (v * width) + rim;
        flagInside(
            mask.mask + first,
            width - (2 * rim),
            static_cast<std::ptrdiff_t>(rim),
            static_cast<std::ptrdiff_t>(rim * width),
            flags.data() + first);
    }
    const std::size_t count = std::accumulate(flags.begin(), flags.end(), std::size_t{ 0 });
    const std::size_t step  = count <= most ? 1 : (count + most - 1) / most;
    std::pmr::vector<std::uint32_t> pixels(memory);
    pixels.reserve((count / step) + 1);
    std::pmr::vector<std::uint32_t> columns(width, 0, memory);  // Of one row's flagged pixels.
    std::size_t                     next = 0;                   // The next to read, among them.
    for (std::size_t v = rim; v + rim < height; ++v)
    {
        const std::uint8_t* const flagged = flags.data() + (v * width);
        std::size_t               in_row  = 0;
        for (std::size_t u = rim; u + rim < width; ++u)
        {
            columns[in_row] = static_cast<std::uint32_t>(u);
            in_row += flagged[u];
        }
        for (; next < in_row; next += step)
        {
            pixels.push_back((static_cast<std::uint32_t>(v) << 16U) | columns[next]);
        }
        next -= in_row;
    }
    return pixels;
}

/// Collects the voxels that points fall in, each hardly more than once: neighbouring pixels mostly
/// share one.
class SeenVoxels
{
public:
    explicit SeenVoxels(std::pmr::memory_resource* memory)
      : all_(memory)
      , low_(memory)
    {
        lately_.fill(~std::uint64_t{ 0 });
    }

    /// Takes the voxel @p key of a point; @p below_edge when the point lies lower than the rows
    /// where the image may cut a thing off.
    void take(std::uint64_t key, bool below_edge)
    {
        const std::uint64_t entry = (key << 1U) | (below_edge ? 1U : 0U);
        std::uint64_t&      last  = lately_[(entry * std::uint64_t{ 0x9E3779B97F4A7C15 }) >> 56U];
        if (last == entry)
        {
            return;
        }
        last = entry;
        all_.push_back(key);
        if (below_edge)
        {
            low_.push_back(key);
        }
    }

    /// All of them, sorted, each once.
    [[nodiscard]] std::span<const std::uint64_t> sorted()
    {
        std::ranges::sort(all_);
        all_.erase(std::unique(all_.begin(), all_.end()), all_.end());
        return all_;
    }

    /// Those of the points below the edge, in no order.
    [[nodiscard]] std::span<const std::uint64_t> low() const { return low_; }

private:
    std::pmr::vector<std::uint64_t> all_;
    std::pmr::vector<std::uint64_t> low_;
    std::array<std::uint64_t, 256>  lately_{};  // What was taken last, by a hash of it.
};

/// The largest group of the voxels @p keys, sorted, that touch one another, corners included.
std::pmr::vector<std::uint64_t>
largestCluster(std::span<const std::uint64_t> keys, std::pmr::memory_resource* memory)
{
    // Each pair once, from its lower key: the voxel above it, then the three over one another in
    // each of the four columns beside it that sort after its own.
    detail::DisjointSets clusters(keys.size(), memory);
    for (std::size_t i = 1; i < keys.size(); ++i)
    {
        if (keys[i] == keys[i - 1] + 1)
        {
            clusters.join(i - 1, i);
        }
    }
    for (const std::uint64_t beside : { VoxelGrid::beside(0, 1),
                                        VoxelGrid::beside(1, -1),
                                        VoxelGrid::beside(1, 0),
                                        VoxelGrid::beside(1, 1) })
    {
        std::size_t at = 0;
        for (std::size_t i = 0; i < keys.size(); ++i)
        {
            const std::uint64_t middle = keys[i] + beside;
            at                         = boundFrom(keys, at, middle - 1);
            for (std::size_t n = at; n < keys.size() && keys[n] <= middle + 1; ++n)
            {
                clusters.join(i, n);
            }
        }
    }
    std::pmr::vector<int> size(keys.size(), 0, memory);
    std::size_t           largest = 0;
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        const std::size_t cluster = clusters.of(i);
        if (++size[cluster] > size[largest])
        {
            largest = cluster;
        }
    }
    std::pmr::vector<std::uint64_t> cluster(memory);
    cluster.reserve(static_cast<std::size_t>(size[largest]));
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        if (clusters.of(i) == largest)
        {
            cluster.push_back(keys[i]);
        }
    }
    return cluster;
}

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

    const auto most = static_cast<std::size_t>(std::max(params.max_points, 1));
    const std::pmr::vector<std::uint32_t> pixels = pixelsToRead(mask, most, scratch);

    // Locals for what the loop reads: through the references, every store would force a reload.
    const DepthImage        depth           = frame.depth;
    const Eigen::Isometry3d map_from_camera = frame.map_from_camera;
    const bool              self            = frame.base_from_map.has_value();
    const Eigen::Isometry3d base_from_map =
        self ? *frame.base_from_map : Eigen::Isometry3d::Identity();
    const Eigen::AlignedBox3d self_box  = params.self_box;
    const double              min_depth = params.min_depth;
    const double              max_depth = params.max_depth;
    const double              floor_cut = params.floor_cut;
    const double              fx        = k.fx;
    const double              fy        = k.fy;
    const double              cx        = k.cx;
    const double              cy        = k.cy;
    const int                 x0        = mask.x;
    const int                 y0        = mask.y;
    // Above this row a thing may be cut off by the image.
    const int  edge = depth.height / 10;
    SeenVoxels voxels(scratch);
    for (const std::uint32_t pixel : pixels)
    {
        const int pu = static_cast<int>(pixel & 0xFFFFU) + x0;
        const int pv = static_cast<int>(pixel >> 16U) + y0;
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
        voxels.take(grid.key(point), pv >= edge);
    }
    const std::span<const std::uint64_t> keys = voxels.sorted();
    if (static_cast<int>(keys.size()) < params.min_voxels)
    {
        return std::nullopt;
    }
    // Whatever the mask caught behind the object falls away.
    const std::pmr::vector<std::uint64_t> cluster = largestCluster(keys, scratch);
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
    observation.top_seen      = std::ranges::any_of(voxels.low(), [&](std::uint64_t key) {
        return grid.centre(key).z() >= top - params.voxel &&
               std::ranges::binary_search(cluster, key);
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
