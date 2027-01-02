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
#include <iterator>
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

/// The voxels that the points of a mask fall in.
class SeenVoxels
{
public:
    explicit SeenVoxels(std::pmr::memory_resource* memory)
      : keys_(memory)
      , low_(memory)
    {
        lately_.fill(~std::uint64_t{ 0 });
    }

    /// Takes the voxel @p key of a point; @p below_edge when the point lies lower than the rows
    /// where the image may cut a thing off.
    void take(std::uint64_t key, bool below_edge)
    {
        // Neighbouring pixels mostly share a voxel: one taken lately is passed over.
        const std::uint64_t entry = (key << 1U) | (below_edge ? 1U : 0U);
        std::uint64_t&      last  = lately_[(entry * std::uint64_t{ 0x9E3779B97F4A7C15 }) >> 56U];
        if (last == entry)
        {
            return;
        }
        last = entry;
        keys_.push_back(key);
        if (below_edge)
        {
            low_.push_back(key);
        }
    }

    /// Ends the taking: keys() is ready.
    void sort()
    {
        std::ranges::sort(keys_);
        keys_.erase(std::unique(keys_.begin(), keys_.end()), keys_.end());
    }

    /// All of them, sorted, each once.
    [[nodiscard]] std::span<const std::uint64_t> keys() const { return keys_; }

    /// Those of the points below the edge, in no order.
    [[nodiscard]] std::span<const std::uint64_t> low() const { return low_; }

private:
    std::pmr::vector<std::uint64_t> keys_;
    std::pmr::vector<std::uint64_t> low_;
    std::array<std::uint64_t, 256>  lately_{};  // What was taken last, by a hash of it.
};

/// Calls @p take with the voxel's key of each point that @p mask covers of @p frame, and whether
/// the point lies lower than the rows where the image may cut a thing off.
template <typename Take>
void forEachPoint(
    const MaskInput& mask, const FrameInput& frame, const LiftParams& params,
    std::pmr::memory_resource* scratch, const Take& take)
{
    const Intrinsics& k    = frame.intrinsics;
    const auto        most = static_cast<std::size_t>(std::max(params.max_points, 1));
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
    const int       edge = depth.height / 10;
    const VoxelGrid grid(params.voxel);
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
        take(grid.key(point), pv >= edge);
    }
}

/// The voxels that what @p mask covers of @p frame falls in.
SeenVoxels readVoxels(
    const MaskInput& mask, const FrameInput& frame, const LiftParams& params,
    std::pmr::memory_resource* scratch)
{
    SeenVoxels voxels(scratch);
    forEachPoint(mask, frame, params, scratch, [&voxels](std::uint64_t key, bool below_edge) {
        voxels.take(key, below_edge);
    });
    voxels.sort();
    return voxels;
}

/// The groups of the voxels @p keys, sorted, of @p mask that touch one another, corners included, the
/// one with the most points first: that one, and the others with at least @p least_share of all.
std::pmr::vector<std::pmr::vector<std::uint64_t>> groupsOf(
    std::span<const std::uint64_t> keys, double least_share, const MaskInput& mask,
    const FrameInput& frame, const LiftParams& params, std::pmr::memory_resource* memory)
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
    std::pmr::vector<std::size_t> cluster_of(keys.size(), 0, memory);
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        cluster_of[i] = clusters.of(i);
    }
    std::pmr::vector<std::pmr::vector<std::uint64_t>> groups(memory);
    if (std::ranges::all_of(cluster_of, [&](std::size_t of) { return of == cluster_of.front(); }))
    {
        groups.emplace_back(keys.begin(), keys.end());
        return groups;
    }
    // By the mask's pixels, not by the voxels: what shows past a thing is farther off, and as many
    // pixels of it fall in more voxels. Read again for it, as hardly any mask falls apart.
    std::pmr::vector<std::uint32_t> points(keys.size(), 0, memory);
    std::uint64_t                   all     = 0;
    std::uint64_t                   last    = keys.front();
    std::size_t                     last_of = cluster_of.front();
    forEachPoint(mask, frame, params, memory, [&](std::uint64_t key, bool /*below_edge*/) {
        if (key != last)
        {
            const auto place = std::ranges::lower_bound(keys, key) - keys.begin();
            last             = key;
            last_of          = cluster_of[static_cast<std::size_t>(place)];
        }
        ++points[last_of];
        ++all;
    });
    const auto most = static_cast<std::size_t>(std::ranges::max_element(points) - points.begin());
    std::pmr::vector<std::size_t> chosen({ most }, memory);
    for (std::size_t cluster = 0; cluster < points.size(); ++cluster)
    {
        if (cluster != most && points[cluster] >= least_share * static_cast<double>(all))
        {
            chosen.push_back(cluster);
        }
    }
    std::ranges::stable_sort(chosen, std::ranges::greater{}, [&](std::size_t of) {
        return points[of];
    });
    for (const std::size_t cluster : chosen)
    {
        auto& group = groups.emplace_back();
        for (std::size_t i = 0; i < keys.size(); ++i)
        {
            if (cluster_of[i] == cluster)
            {
                group.push_back(keys[i]);
            }
        }
    }
    return groups;
}

/// The observation of @p group, voxels of @p mask, with its points in @p batch.
Observation observationOf(
    std::span<const std::uint64_t> group, const SeenVoxels& voxels, const MaskInput& mask,
    const FrameInput& frame, const VoxelGrid& grid, ObservationBatch& batch)
{
    Observation observation;
    observation.stamp                       = frame.stamp;
    observation.label                       = batch.keepText(mask.label);
    observation.score                       = mask.score;
    const std::span<Eigen::Vector3f> points = batch.allocatePoints(group.size());
    double                           top    = std::numeric_limits<double>::lowest();
    for (std::size_t i = 0; i < group.size(); ++i)
    {
        const Eigen::Vector3d centre = grid.centre(group[i]);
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
        return grid.centre(key).z() >= top - grid.size() && std::ranges::binary_search(group, key);
    });
    observation.sensor_origin = frame.map_from_camera.translation().cast<float>();
    if (frame.base_from_map)
    {
        observation.base_origin = frame.base_from_map->inverse().translation().cast<float>();
    }
    return observation;
}

/// Whether what is at the inverse depth @p one, 1/m, stands clearly before what is at @p other.
bool isBefore(double one, double other)
{
    constexpr double kBy    = 0.1;   // m, and...
    constexpr double kShare = 0.04;  // ...as a share of its distance.
    return (1.0 / one) + std::max(kBy, kShare / other) < 1.0 / other;
}

}  // namespace

std::optional<Observation> liftMask(
    const MaskInput& mask, const FrameInput& frame, const LiftParams& params,
    ObservationBatch& batch)
{
    constexpr double         kOneOnly = 2.0;  // None of the others has twice all pixels.
    std::vector<Observation> parts    = liftParts(mask, frame, params, batch, kOneOnly);
    return parts.empty() ? std::nullopt : std::optional(std::move(parts.front()));
}

std::vector<Observation> liftParts(
    const MaskInput& mask, const FrameInput& frame, const LiftParams& params,
    ObservationBatch& batch, double least_share)
{
    std::vector<Observation> parts;
    if (mask.mask == nullptr || mask.width <= 0 || mask.height <= 0 || frame.depth.data == nullptr)
    {
        return parts;
    }
    const VoxelGrid            grid(params.voxel);
    const ScratchScope         scope(batch);
    std::pmr::memory_resource* scratch = batch.scratch();
    const SeenVoxels           voxels  = readVoxels(mask, frame, params, scratch);
    if (voxels.keys().empty() || static_cast<int>(voxels.keys().size()) < params.min_voxels)
    {
        return parts;
    }
    for (const auto& group : groupsOf(voxels.keys(), least_share, mask, frame, params, scratch))
    {
        if (static_cast<int>(group.size()) >= params.min_voxels)
        {
            parts.push_back(observationOf(group, voxels, mask, frame, grid, batch));
        }
    }
    return parts;
}

bool isPicture(const MaskInput& mask, const DepthImage& depth)
{
    constexpr int         kMostLines = 48;  // Read each way across the mask.
    constexpr int         kLeastEnds = 12;  // Of them that have to tell something.
    constexpr std::size_t kMostWide  = 9;
    // How much farther back than its surface what is around a thing lies, on average, m, where more
    // than kMost counts as that: one that leans on a wall is a hand's breadth before it.
    constexpr double kThing = 0.06;
    constexpr double kMost  = 0.3;

    const int shorter = std::min(mask.width, mask.height);
    if (mask.mask == nullptr || shorter <= 0 || depth.data == nullptr)
    {
        return false;
    }
    const auto inside = [&](int u, int v) {
        return u >= 0 && v >= 0 && u < mask.width && v < mask.height &&
               mask.mask
                       [(static_cast<std::size_t>(v) * static_cast<std::size_t>(mask.width)) +
                        static_cast<std::size_t>(u)] != 0;
    };
    // So far from the edge, which a mask may have off by a pixel or two, px; and as far to either
    // side of a line, whose depth is noisy. Outside a little farther: a stereo camera's depth has a
    // near thing that much wider than it is.
    const int  off     = std::clamp(shorter / 12, 2, 8);
    const int  outside = off + (depth.width / 80);
    const int  wide    = std::min(off, static_cast<int>(kMostWide / 2));
    const auto inverse = [&](int u, int v, bool along_row) {
        std::array<double, kMostWide> near{};
        std::size_t                   count = 0;
        for (int side = -wide; side <= wide; ++side)
        {
            const int x = mask.x + u + (along_row ? 0 : side);
            const int y = mask.y + v + (along_row ? side : 0);
            if (x < 0 || y < 0 || x >= depth.width || y >= depth.height)
            {
                continue;
            }
            if (const float z = depth.at(x, y); std::isfinite(z) && z > 0.0F)
            {
                near.at(count++) = 1.0 / static_cast<double>(z);
            }
        }
        if (count == 0)
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double* const middle = near.data() + (count / 2);
        std::nth_element(near.data(), middle, near.data() + count);
        return *middle;
    };
    double     farther = 0.0;
    int        ends    = 0;
    const auto take    = [&](int line, int edge, int inward, bool along_row) {
        const auto at = [&](int in) {
            const int there = edge + (in * inward);
            return along_row ? inverse(there, line, true) : inverse(line, there, false);
        };
        const double around  = at(-outside);
        const double edge_on = at(off);
        const double deeper  = at(3 * off);
        // Of a flat surface, however it is turned, the inverse depth is linear over the picture:
        // what two places inside make of the one outside.
        const double expected =
            edge_on + ((edge_on - deeper) * (off + outside) / static_cast<double>(2 * off));
        if (!std::isfinite(around) || !std::isfinite(expected) || expected <= 0.0 ||
            isBefore(edge_on, deeper))
        {
            return;
        }
        if (!isBefore(around, expected))
        {
            const double beyond = (1.0 / around) - (1.0 / expected);
            farther += std::min(beyond, kMost);
            ++ends;
        }
    };
    for (const bool along_row : { true, false })
    {
        const int lines  = along_row ? mask.height : mask.width;
        const int length = along_row ? mask.width : mask.height;
        for (int line = 0; line < lines; line += std::max(1, lines / kMostLines))
        {
            const auto in = [&](int at) { return along_row ? inside(at, line) : inside(line, at); };
            for (int begin = 0; begin < length; ++begin)
            {
                int end = begin;
                while (in(end))
                {
                    ++end;
                }
                if (end - begin > 3 * off)
                {
                    take(line, begin, 1, along_row);
                    take(line, end - 1, -1, along_row);
                }
                begin = std::max(begin, end);
            }
        }
    }
    return ends >= kLeastEnds && farther < kThing * ends;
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
