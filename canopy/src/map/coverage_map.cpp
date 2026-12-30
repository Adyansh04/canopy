/**
 * @file coverage_map.cpp
 * @brief The camera coverage layers over the map: targets, surfaces, faces, tallies and restore.
 */

#include "canopy/map/coverage_map.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace canopy
{

namespace
{

constexpr float kSameFacing = 0.7F;  // Cosine between two faces' normals: within 45 degrees.

}  // namespace

CoverageMap::CoverageMap(CoverageParams params)
  : params_(params)
{}

void CoverageMap::setMap(const cv::Mat& cells, const GridGeometry& geometry)
{
    ++version_;
    const bool        same_grid = geometry == geometry_ && !cells_.empty();
    const std::size_t count     = geometry.cellCount();
    // The faces before this map, on its grid, for a redrawn wall to take its credit from.
    std::vector<std::uint8_t> old_kind   = kind_;
    std::vector<cv::Vec2f>    old_normal = normal_;
    if (!same_grid)
    {
        ++revision_;
        // SLAM grows and shifts its map every few seconds: what was seen stays seen.
        const GridGeometry from = cells_.empty() ? GridGeometry{} : geometry_;
        old_kind                = remapLayer<std::uint8_t>(kind_, from, geometry, 0);
        old_normal       = remapLayer<cv::Vec2f>(normal_, from, geometry, cv::Vec2f(0.0F, 0.0F));
        quality_         = remapLayer<std::uint8_t>(quality_, from, geometry, 0);
        surface_quality_ = remapLayer<std::uint8_t>(surface_quality_, from, geometry, 0);
        seen_at_         = remapLayer<float>(seen_at_, from, geometry, kNeverSeen);
        surface_seen_at_ = remapLayer<float>(surface_seen_at_, from, geometry, kNeverSeen);
        flags_           = remapLayer<std::uint8_t>(flags_, from, geometry, 0);
        surface_at_.assign(count, -1);
        surface_height_.clear();
    }
    geometry_ = geometry;
    cells_    = cells.clone();
    kind_.assign(count, static_cast<std::uint8_t>(TargetKind::kNone));
    normal_.assign(count, cv::Vec2f(0.0F, 0.0F));

    const int cols = cells.cols;
    const int rows = cells.rows;
    for (int y = 0; y < rows; ++y)
    {
        const std::uint8_t* row = cells_.ptr<std::uint8_t>(y);
        for (int x = 0; x < cols; ++x)
        {
            const auto index = static_cast<std::size_t>(geometry.index(x, y));
            if (row[x] == kFree)
            {
                kind_[index] = static_cast<std::uint8_t>(TargetKind::kFloor);
                continue;
            }
            if (row[x] != kOccupied)
            {
                continue;
            }
            // A face is an obstacle cell with free space beside it; its normal points there.
            float nx          = 0.0F;
            float ny          = 0.0F;
            bool  beside_free = false;
            for (int dy = -1; dy <= 1; ++dy)
            {
                for (int dx = -1; dx <= 1; ++dx)
                {
                    if ((dx == 0 && dy == 0) || !geometry.contains(x + dx, y + dy) ||
                        cells_.at<std::uint8_t>(y + dy, x + dx) != kFree)
                    {
                        continue;
                    }
                    const float length = std::hypot(static_cast<float>(dx), static_cast<float>(dy));
                    nx += static_cast<float>(dx) / length;
                    ny += static_cast<float>(dy) / length;
                    beside_free = beside_free || dx == 0 || dy == 0;
                }
            }
            const float norm = std::hypot(nx, ny);
            if (beside_free && norm > 1e-3F)
            {
                kind_[index]   = static_cast<std::uint8_t>(TargetKind::kFace);
                normal_[index] = cv::Vec2f(nx / norm, ny / norm);
            }
        }
    }
    rebuildNearestFaces();

    // After a loop closure SLAM redraws walls a cell or two off, and a wall drawn further back
    // puts its faces on cells that were inside it and never seen: each takes the credit of an old
    // face beside it facing the same way, so a redraw does not send the camera back to faces it
    // has already seen.
    const int reach = std::max(1, geometry.cellsFor(params_.face_redraw_reach));
    const std::vector<std::uint8_t> before      = quality_;
    const std::vector<float>        before_seen = seen_at_;
    const auto                      face        = static_cast<std::uint8_t>(TargetKind::kFace);
    // A cell that changed kind keeps nothing it earned as the other kind: floor seen from above
    // says nothing of the side of a box set down on it.
    const auto own_flags = static_cast<std::uint8_t>(kUnobservableFlag | (0x07U << kAttemptShift));
    for (std::size_t index = 0; index < count; ++index)
    {
        if (kind_[index] != old_kind[index])
        {
            quality_[index] = 0;
            seen_at_[index] = kNeverSeen;
            flags_[index] &= static_cast<std::uint8_t>(~own_flags);
        }
    }
    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            const auto index = static_cast<std::size_t>(geometry.index(x, y));
            if (kind_[index] != face || old_kind[index] == face)
            {
                continue;
            }
            for (int dy = -reach; dy <= reach; ++dy)
            {
                for (int dx = -reach; dx <= reach; ++dx)
                {
                    if (!geometry.contains(x + dx, y + dy))
                    {
                        continue;
                    }
                    const auto other = static_cast<std::size_t>(geometry.index(x + dx, y + dy));
                    if (old_kind[other] == face &&
                        old_normal[other].dot(normal_[index]) >= kSameFacing)
                    {
                        quality_[index] = std::max(quality_[index], before[other]);
                        seen_at_[index] = std::max(seen_at_[index], before_seen[other]);
                    }
                }
            }
        }
    }
}

void CoverageMap::setSurfaces(const std::vector<Surface>& surfaces)
{
    ++version_;
    std::fill(surface_at_.begin(), surface_at_.end(), -1);
    surface_height_.clear();
    if (cells_.empty())
    {
        return;
    }
    cv::Mat mask(geometry_.height, geometry_.width, CV_8UC1);
    for (const Surface& surface : surfaces)
    {
        if (surface.footprint.size() < 3)
        {
            continue;
        }
        std::vector<cv::Point> polygon;
        polygon.reserve(surface.footprint.size());
        for (const cv::Point2d& corner : surface.footprint)
        {
            const CellIndex cell = geometry_.toCell(corner.x, corner.y);
            polygon.emplace_back(cell.x, cell.y);
        }
        // Only the polygon's bounds are cleared, drawn and scanned: the grid can be large.
        const cv::Rect bounds = cv::boundingRect(polygon) & cv::Rect(0, 0, mask.cols, mask.rows);
        if (bounds.empty())
        {
            continue;
        }
        mask(bounds).setTo(0);
        cv::fillConvexPoly(mask, polygon, cv::Scalar(255));
        const int slot = static_cast<int>(surface_height_.size());
        surface_height_.push_back(surface.height);
        // A top found higher than it was credited at was never seen: only views that stopped below
        // it were, and those credited the front face's upper edge.
        const auto [top, first] = surface_top_.try_emplace(surface.id, surface.height);
        const bool rose         = !first && surface.height > top->second + params_.surface_band;
        if (rose)
        {
            top->second = surface.height;
        }
        for (int y = bounds.y; y < bounds.y + bounds.height; ++y)
        {
            const std::uint8_t* row = mask.ptr<std::uint8_t>(y);
            for (int x = bounds.x; x < bounds.x + bounds.width; ++x)
            {
                if (row[x] != 0)
                {
                    const auto index   = static_cast<std::size_t>(geometry_.index(x, y));
                    surface_at_[index] = slot;
                    if (rose)
                    {
                        surface_quality_[index] = 0;
                        surface_seen_at_[index] = kNeverSeen;
                    }
                }
            }
        }
    }
    for (std::size_t index = 0; index < surface_at_.size(); ++index)
    {
        if (surface_at_[index] < 0)
        {
            surface_quality_[index] = 0;
            surface_seen_at_[index] = kNeverSeen;
        }
    }
}

void CoverageMap::rebuildNearestFaces()
{
    nearest_face_.assign(geometry_.cellCount(), -1);
    // Faces are the zeros: with DIST_LABEL_PIXEL every zero gets its own label, numbered in
    // raster order, and every cell is labelled with its nearest zero.
    cv::Mat          not_face(geometry_.height, geometry_.width, CV_8UC1, cv::Scalar(255));
    std::vector<int> face_of_label{ -1 };
    for (int y = 0; y < geometry_.height; ++y)
    {
        for (int x = 0; x < geometry_.width; ++x)
        {
            const int index = geometry_.index(x, y);
            if (kind(index) == TargetKind::kFace)
            {
                not_face.at<std::uint8_t>(y, x) = 0;
                face_of_label.push_back(index);
            }
        }
    }
    if (face_of_label.size() == 1)
    {
        return;
    }
    cv::Mat distance;
    cv::Mat labels;
    cv::distanceTransform(
        not_face,
        distance,
        labels,
        cv::DIST_L2,
        cv::DIST_MASK_5,
        cv::DIST_LABEL_PIXEL);
    const auto reach = static_cast<float>(params_.face_reach / geometry_.resolution);
    for (int y = 0; y < geometry_.height; ++y)
    {
        const auto* away  = distance.ptr<float>(y);
        const auto* label = labels.ptr<int>(y);
        for (int x = 0; x < geometry_.width; ++x)
        {
            if (away[x] <= reach && label[x] > 0 &&
                label[x] < static_cast<int>(face_of_label.size()))
            {
                nearest_face_[static_cast<std::size_t>(geometry_.index(x, y))] =
                    face_of_label[static_cast<std::size_t>(label[x])];
            }
        }
    }
}

void CoverageMap::replay(const CoverageJournal& journal)
{
    const bool same_grid = journal.revision == revision_;
    for (const auto& [mark, recorded] : journal.marks)
    {
        const int index = same_grid ? recorded : remapIndex(recorded, journal.geometry, geometry_);
        if (index < 0)
        {
            continue;
        }
        switch (mark)
        {
            case CoverageJournal::Mark::kUnobservable:
                markUnobservable(index);
                break;
            case CoverageJournal::Mark::kSurfaceUnobservable:
                markSurfaceUnobservable(index);
                break;
            case CoverageJournal::Mark::kAttempt:
                countAttempt(index);
                break;
            case CoverageJournal::Mark::kSurfaceAttempt:
                countSurfaceAttempt(index);
                break;
        }
    }
    if (journal.planned && same_grid)
    {
        setPlanned(*journal.planned);
    }
}

int CoverageMap::bumpAttempts(int index, int shift)
{
    auto&          flags    = flags_[static_cast<std::size_t>(index)];
    const unsigned mask     = 0x07U << shift;
    const int      attempts = std::min(7, static_cast<int>((flags & mask) >> shift) + 1);
    flags = static_cast<std::uint8_t>((flags & ~mask) | (static_cast<unsigned>(attempts) << shift));
    return attempts;
}

double CoverageMap::freshSince(double now_s) const
{
    return params_.max_age_s > 0.0 ? now_s - params_.max_age_s :
                                     -std::numeric_limits<double>::infinity();
}

std::vector<CoverageTally> CoverageMap::tally(const cv::Mat& labels, int count, double since) const
{
    std::vector<CoverageTally> tallies(static_cast<std::size_t>(std::max(count, 0)) + 1);
    if (labels.empty() || labels.rows != geometry_.height || labels.cols != geometry_.width)
    {
        return tallies;
    }
    for (int y = 0; y < geometry_.height; ++y)
    {
        for (int x = 0; x < geometry_.width; ++x)
        {
            const int      index = geometry_.index(x, y);
            const int      owner = std::clamp(roomOf(index, labels), 0, count);
            CoverageTally& t     = tallies[static_cast<std::size_t>(owner)];
            // Shares are of what can be seen: a written-off target counts only if seen after all.
            const bool seen = wellSeen(index) && seenAt(index) >= since;
            if (seen || !unobservable(index))
            {
                switch (kind(index))
                {
                    case TargetKind::kFloor:
                        ++t.floor;
                        t.floor_seen += static_cast<int>(seen);
                        break;
                    case TargetKind::kFace:
                        ++t.face;
                        t.face_seen += static_cast<int>(seen);
                        break;
                    default:
                        break;
                }
            }
            const bool surface_seen = surfaceWellSeen(index) && surfaceSeenAt(index) >= since;
            if (surfaceAt(index) >= 0 && (surface_seen || !surfaceUnobservable(index)))
            {
                ++t.surface;
                t.surface_seen += static_cast<int>(surface_seen);
            }
            t.unobservable += static_cast<int>(unobservable(index) || surfaceUnobservable(index));
        }
    }
    return tallies;
}

int CoverageMap::roomOf(int index, const cv::Mat& labels) const
{
    const int count = static_cast<int>(geometry_.cellCount());
    const int cell  = index >= count ? index - count : index;
    const int x     = cell % geometry_.width;
    const int y     = cell / geometry_.width;
    const int label = labels.at<int>(y, x);
    if (label != 0 || index >= count || kind(cell) != TargetKind::kFace)
    {
        return label;
    }
    const cv::Vec2f normal = normal_[static_cast<std::size_t>(cell)];
    const int       fx     = x + static_cast<int>(std::lround(normal[0]));
    const int       fy     = y + static_cast<int>(std::lround(normal[1]));
    return geometry_.contains(fx, fy) ? labels.at<int>(fy, fx) : 0;
}

std::vector<std::int8_t> CoverageMap::statusGrid() const
{
    constexpr std::int8_t    kToSee      = 90;
    constexpr std::int8_t    kWrittenOff = 99;
    std::vector<std::int8_t> grid(geometry_.cellCount(), 0);
    const auto               count   = grid.size();
    const bool               planned = planned_.size() == 2 * count;
    for (std::size_t index = 0; index < count; ++index)
    {
        const int  cell_index = static_cast<int>(index);
        const bool to_see     = pending(cell_index) && (!planned || planned_[index] != 0);
        const bool top_to_see =
            surfacePending(cell_index) && (!planned || planned_[count + index] != 0);
        if (to_see || top_to_see)
        {
            grid[index] = kToSee;
        }
        else if (
            pending(cell_index) || surfacePending(cell_index) || unobservable(cell_index) ||
            surfaceUnobservable(cell_index))
        {
            grid[index] = kWrittenOff;
        }
    }
    return grid;
}

bool CoverageMap::restoreLayers(
    const std::vector<std::uint8_t>& quality, const std::vector<std::uint8_t>& surface_quality,
    const std::vector<std::uint8_t>& flags)
{
    ++version_;
    const std::size_t count = geometry_.cellCount();
    if (quality.size() != count || surface_quality.size() != count || flags.size() != count)
    {
        return false;
    }
    quality_         = quality;
    surface_quality_ = surface_quality;
    flags_           = flags;
    return true;
}

double CoverageMap::newestSeen() const
{
    const auto newest = [](const std::vector<float>& seen) {
        return seen.empty() ? kNeverSeen : std::ranges::max(seen);
    };
    return origin_s_ + std::max(newest(seen_at_), newest(surface_seen_at_));
}

void CoverageMap::forgetBefore(double stamp_s)
{
    ++version_;
    const double since = stamp_s - origin_s_;
    for (std::size_t index = 0; index < quality_.size(); ++index)
    {
        quality_[index]         = seen_at_[index] < since ? 0 : quality_[index];
        surface_quality_[index] = surface_seen_at_[index] < since ? 0 : surface_quality_[index];
    }
}

bool CoverageMap::restoreSeen(
    double origin_s, const std::vector<float>& seen_at, const std::vector<float>& surface_seen_at)
{
    ++version_;
    const std::size_t count = geometry_.cellCount();
    if (seen_at.empty() && surface_seen_at.empty())
    {
        origin_s_   = origin_s;
        origin_set_ = true;
        for (std::size_t index = 0; index < count; ++index)
        {
            seen_at_[index]         = wellSeen(static_cast<int>(index)) ? 0.0F : kNeverSeen;
            surface_seen_at_[index] = surfaceWellSeen(static_cast<int>(index)) ? 0.0F : kNeverSeen;
        }
        return true;
    }
    if (seen_at.size() != count || surface_seen_at.size() != count)
    {
        return false;
    }
    origin_s_        = origin_s;
    origin_set_      = true;
    seen_at_         = seen_at;
    surface_seen_at_ = surface_seen_at;
    return true;
}

}  // namespace canopy
