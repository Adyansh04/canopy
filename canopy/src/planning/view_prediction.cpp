/**
 * @file view_prediction.cpp
 * @brief What a camera would see well from a position: the pending targets each ray reaches, with
 *        the quality of the view folded in all but the heading.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "canopy/planning/detail/planner_support.hpp"
#include "canopy/planning/viewpoint_planner.hpp"

namespace canopy
{

using detail::kTwoPi;

void ViewpointPlanner::castRays(
    const CoverageMap& coverage, const CameraModel& camera, double x, double y,
    std::vector<Hit>& hits, std::vector<int>& offsets) const
{
    const GridGeometry&   geometry = coverage.geometry();
    const CoverageParams& measure  = coverage.params();
    const cv::Mat&        cells    = coverage.cells();
    const int             count    = static_cast<int>(geometry.cellCount());

    const double height   = camera.height;
    const double tan_low  = std::tan(camera.pitch + (0.5 * camera.vertical_fov));
    const double tan_high = std::tan(camera.pitch - (0.5 * camera.vertical_fov));
    const double tan_half = std::tan(0.5 * camera.vertical_fov);
    const double horizontal_reach =
        std::sqrt(std::max(0.0, (measure.max_range * measure.max_range) - (height * height)));
    // With the upper edge of the image below the horizon, the floor ends where that ray lands.
    const double floor_far =
        tan_high > 1e-6 ? std::min(height / tan_high, horizontal_reach) : horizontal_reach;
    const double floor_near = height / tan_low;
    const double reach      = floor_far;

    // Quality at the image centre (edge weight 1) and the vertical image offset of a view.
    const auto predict =
        [&](double along, double drop, double cos_incidence, TargetKind kind, int target) {
            const double below = std::atan2(drop, along);
            const double rho_v = std::tan(below - camera.pitch) / tan_half;
            if (std::abs(rho_v) >= 1.0)
            {
                return;
            }
            const double range = std::hypot(along, drop);
            const float  base  = coverage.viewQuality(range, cos_incidence, 1.0, kind);
            if (base < measure.well_seen)
            {
                return;  // No heading can lift it over the bar: edge weights only lower it.
            }
            hits.push_back({ target, base, static_cast<float>(rho_v), kind });
        };

    const double step  = 0.5 * geometry.resolution;
    const int    steps = static_cast<int>(reach / step);
    // A floor cell's view depends on its distance alone: one prediction per step, shared by every
    // ray. A base of 0 is a step no heading sees well.
    std::vector<std::pair<float, float>> floor_views(
        static_cast<std::size_t>(steps) + 1,
        { 0.0F, 0.0F });
    for (int n = 1; n <= steps; ++n)
    {
        const double along = n * step;
        const double rho_v = std::tan(std::atan2(height, along) - camera.pitch) / tan_half;
        const double range = std::hypot(along, height);
        const float  base  = coverage.viewQuality(range, height / range, 1.0, TargetKind::kFloor);
        if (std::abs(rho_v) < 1.0 && base >= measure.well_seen)
        {
            floor_views[static_cast<std::size_t>(n)] = { base, static_cast<float>(rho_v) };
        }
    }
    offsets.assign(static_cast<std::size_t>(params_.ray_count) + 1, 0);
    for (int ray = 0; ray < params_.ray_count; ++ray)
    {
        offsets[static_cast<std::size_t>(ray)] = static_cast<int>(hits.size());
        const double angle                     = kTwoPi * ray / params_.ray_count;
        const double dx                        = std::cos(angle);
        const double dy                        = std::sin(angle);
        int          last                      = -1;
        CellIndex    last_cell{ -1, -1 };
        bool         floor_hidden = false;
        for (int n = 1; n <= steps; ++n)
        {
            const double    along = n * step;
            const CellIndex cell  = geometry.toCell(x + (dx * along), y + (dy * along));
            if (!geometry.contains(cell))
            {
                break;
            }
            const int index = geometry.index(cell);
            if (index == last)
            {
                continue;
            }
            // A diagonal step between two obstacle cells is a thin wall drawn corner to corner,
            // not a gap: the ray stops there.
            if (last >= 0 && cell.x != last_cell.x && cell.y != last_cell.y &&
                cells.at<std::uint8_t>(last_cell.y, cell.x) == kOccupied &&
                cells.at<std::uint8_t>(cell.y, last_cell.x) == kOccupied)
            {
                break;
            }
            last                 = index;
            last_cell            = cell;
            const auto occupancy = cells.at<std::uint8_t>(cell.y, cell.x);
            if (occupancy == kUnknown)
            {
                break;
            }

            const auto face_hit = [&] {
                if (!coverage.pending(index) || coverage.kind(index) != TargetKind::kFace)
                {
                    return;
                }
                // The part of the face in view at this distance: between the image's lower
                // and upper edges, clipped to the band the measurement credits.
                const double low  = std::max(measure.face_min_z, height - (along * tan_low));
                const double high = std::min(measure.face_max_z, height - (along * tan_high));
                if (high <= low + 0.02)
                {
                    return;
                }
                const double    middle = 0.5 * (low + high);
                const double    drop   = height - middle;
                const cv::Vec2f normal = coverage.faceNormal(index);
                const double    cos_h  = -((dx * normal[0]) + (dy * normal[1]));
                const double    range  = std::hypot(along, drop);
                // As measured: the better of the side and the top.
                predict(
                    along,
                    drop,
                    std::max(cos_h * along / range, drop / range),
                    TargetKind::kFace,
                    index);
            };

            const int slot = coverage.surfaceAt(index);
            if (slot >= 0)
            {
                if (coverage.surfacePending(index))
                {
                    const double drop = height - coverage.surfaceHeight(slot);
                    if (drop > 0.0)
                    {
                        predict(
                            along,
                            drop,
                            drop / std::hypot(along, drop),
                            TargetKind::kSurface,
                            count + index);
                    }
                }
                face_hit();
                // Where the top stands above all the camera sees at this range, the ray meets the
                // furniture's side; lower, the camera looks over it, the floor behind in shadow.
                if (coverage.surfaceHeight(slot) >= height - (along * tan_high))
                {
                    break;
                }
                floor_hidden = true;
                continue;
            }
            if (occupancy == kOccupied)
            {
                face_hit();
                break;
            }
            if (!floor_hidden && along >= floor_near && coverage.pending(index))
            {
                const auto [base, rho_v] = floor_views[static_cast<std::size_t>(n)];
                if (base > 0.0F)
                {
                    hits.push_back({ index, base, rho_v, TargetKind::kFloor });
                }
            }
        }
    }
    offsets[static_cast<std::size_t>(params_.ray_count)] = static_cast<int>(hits.size());
}

}  // namespace canopy
