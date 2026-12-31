/**
 * @file object_footprints.cpp
 * @brief Fitting each floor object's box to the map's outline of it.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <tuple>
#include <utility>

#include "canopy/objects/object_map.hpp"

namespace canopy
{

namespace
{

/// Of a box's extent, the most one side comes in for the scan's blur: a dustbin would vanish.
constexpr double kMaxBleedShare = 0.1;

}  // namespace

std::map<int, Footprint> fitToMap(
    const std::vector<MappedObject>& objects, const cv::Mat& furniture,
    const GridGeometry& geometry, const MapFitParams& params, const cv::Mat& plan)
{
    std::map<int, Footprint> fitted;
    if (furniture.empty() || furniture.rows != geometry.height || furniture.cols != geometry.width)
    {
        return fitted;
    }
    cv::Mat   labels;
    const int blobs = cv::connectedComponents(furniture != 0, labels, 8, CV_32S);

    // Who claims cells, each with its box's frame: the floor objects, and the places something has
    // left, where a saved map goes on showing it. A place takes its cells from the neighbours, who
    // would grow into it, and gets no box.
    struct Owner
    {
        const MappedObject* object;  ///< None for a place.
        Footprint           box;
        double              c;
        double              s;
        double              half_u;
        double              half_v;
        double              along_low   = std::numeric_limits<double>::max();
        double              along_high  = std::numeric_limits<double>::lowest();
        double              across_low  = std::numeric_limits<double>::max();
        double              across_high = std::numeric_limits<double>::lowest();
        int                 cells       = 0;
    };
    std::vector<Owner> owners;
    const auto         claim = [&](const MappedObject* object, const Footprint& box) {
        owners.push_back({ object,
                           box,
                           std::cos(box.yaw),
                           std::sin(box.yaw),
                           std::max(0.5 * box.size.x(), geometry.resolution),
                           std::max(0.5 * box.size.y(), geometry.resolution) });
    };
    for (const MappedObject& object : objects)
    {
        // An operator's box is where they put it, but still holds the plan's cells under it: else
        // the chair beside a table set by hand takes the table's.
        if (object.state == ObjectState::kActive && object.support == 0)
        {
            claim(&object, object.box());
        }
        // One the clean-up took for a phantom never stood there.
        else if (object.support == 0 && object.removed_by.empty())
        {
            claim(nullptr, object.box());
        }
        for (const ExpectedPlace& place : object.expected)
        {
            if (place.why == ExpectedPlace::Why::kStoodHere && place.support == 0)
            {
                claim(nullptr, place.box);
            }
        }
    }

    // A blob competes for the objects whose box, grown by the reach, touches it.
    std::vector<std::vector<std::size_t>> competitors(static_cast<std::size_t>(blobs));
    for (std::size_t slot = 0; slot < owners.size(); ++slot)
    {
        const Owner&    owner   = owners[slot];
        const auto&     centre  = owner.box.centre;
        const double    reach_u = owner.half_u + params.reach;
        const double    reach_v = owner.half_v + params.reach;
        const double    radius  = std::hypot(reach_u, reach_v);
        const CellIndex low     = geometry.toCell(centre.x() - radius, centre.y() - radius);
        const CellIndex high    = geometry.toCell(centre.x() + radius, centre.y() + radius);
        for (int y = std::max(0, low.y); y <= std::min(geometry.height - 1, high.y); ++y)
        {
            for (int x = std::max(0, low.x); x <= std::min(geometry.width - 1, high.x); ++x)
            {
                const int blob = labels.at<int>(y, x);
                auto&     list = competitors[static_cast<std::size_t>(blob)];
                if (blob == 0 || std::ranges::find(list, slot) != list.end())
                {
                    continue;
                }
                const double dx = geometry.centreX(x) - centre.x();
                const double dy = geometry.centreY(y) - centre.y();
                if (std::abs((dx * owner.c) + (dy * owner.s)) <= reach_u &&
                    std::abs((dy * owner.c) - (dx * owner.s)) <= reach_v)
                {
                    list.push_back(slot);
                }
            }
        }
    }

    // Each cell of a blob goes to the box it lies deepest in, counted in box widths, so chairs
    // under a table split its blob; outside them all, to the nearest for its size.
    for (int y = 0; y < labels.rows; ++y)
    {
        for (int x = 0; x < labels.cols; ++x)
        {
            const auto& list = competitors[static_cast<std::size_t>(labels.at<int>(y, x))];
            if (labels.at<int>(y, x) == 0 || list.empty())
            {
                continue;
            }
            const double px = geometry.centreX(x);
            const double py = geometry.centreY(y);
            // Metres outside the box, and depth in it in box widths.
            const auto place = [&](const Owner& owner) {
                const double dx = px - owner.box.centre.x();
                const double dy = py - owner.box.centre.y();
                const double u  = std::abs((dx * owner.c) + (dy * owner.s));
                const double v  = std::abs((dy * owner.c) - (dx * owner.s));
                return std::pair{
                    std::hypot(std::max(u - owner.half_u, 0.0), std::max(v - owner.half_v, 0.0)),
                    std::max(u / owner.half_u, v / owner.half_v)
                };
            };
            // What stands in a cell now comes before what has left it.
            const auto rank = [&](const Owner& owner) {
                const auto [outside, depth] = place(owner);
                return std::tuple{ outside / std::max(owner.half_u, owner.half_v),
                                   owner.object == nullptr,
                                   depth };
            };
            Owner& best = owners[*std::ranges::min_element(list, {}, [&](std::size_t candidate) {
                return rank(owners[candidate]);
            })];
            // A wall the plan fused to a wardrobe runs on well past it: not the wardrobe's.
            if (place(best).first > params.max_stretch)
            {
                continue;
            }
            const double along  = (px * best.c) + (py * best.s);
            const double across = (py * best.c) - (px * best.s);
            best.along_low      = std::min(best.along_low, along);
            best.along_high     = std::max(best.along_high, along);
            best.across_low     = std::min(best.across_low, across);
            best.across_high    = std::max(best.across_high, across);
            ++best.cells;
        }
    }

    // Voxels laid down before SLAM moved its map smear an object over floor the scan saw free.
    const cv::Mat free   = plan.empty() ? cv::Mat() : cv::Mat(plan == kFree);
    const auto    adrift = [&](const MappedObject& object) {
        if (plan.empty())
        {
            return false;
        }
        cv::Mat box(plan.size(), CV_8UC1, cv::Scalar(0));
        fillFootprint(box, geometry, object.box());
        const int area = cv::countNonZero(box);
        return area > 0 && cv::countNonZero(box & free) > params.adrift_free * area;
    };
    const double cell_area = geometry.resolution * geometry.resolution;
    for (const Owner& owner : owners)
    {
        if (owner.object == nullptr)
        {
            continue;
        }
        const double share    = owner.cells * cell_area;
        const double box_area = owner.object->box_size.x() * owner.object->box_size.y();
        const bool   drifted  = share >= params.min_adrift_share && adrift(*owner.object);
        if (owner.object->box_pinned || owner.cells == 0 || share > params.max_growth * box_area ||
            (share < params.min_share * box_area && !drifted))
        {
            continue;
        }
        const double mid_along   = 0.5 * (owner.along_low + owner.along_high);
        const double mid_across  = 0.5 * (owner.across_low + owner.across_high);
        fitted[owner.object->id] = { { (mid_along * owner.c) - (mid_across * owner.s),
                                       (mid_along * owner.s) + (mid_across * owner.c) },
                                     { owner.along_high - owner.along_low + geometry.resolution,
                                       owner.across_high - owner.across_low + geometry.resolution },
                                     owner.object->box_yaw };
    }
    return fitted;
}

void settleSides(
    std::map<int, Footprint>& fitted, const cv::Mat& plan, const cv::Mat& walls,
    const GridGeometry& geometry, const MapFitParams& params)
{
    if (plan.empty() || walls.size() != plan.size())
    {
        return;
    }
    const double res   = geometry.resolution;
    const int    reach = std::max(1, geometry.cellsFor(params.wall_reach));
    const auto   cell  = [&](const CellIndex& at) {
        return geometry.contains(at) ? plan.at<std::uint8_t>(at.y, at.x) :
                                          static_cast<std::uint8_t>(kUnknown);
    };
    for (auto& [id, box] : fitted)
    {
        const Eigen::Vector2d along(std::cos(box.yaw), std::sin(box.yaw));
        const Eigen::Vector2d across(-along.y(), along.x());
        // How far each side moves out, negative in: +along, -along, +across, -across.
        std::array<double, 4> move{};
        for (std::size_t side = 0; side < move.size(); ++side)
        {
            const bool            lengthwise = side < 2;
            const Eigen::Vector2d normal =
                (lengthwise ? along : across) * (side % 2 == 0 ? 1.0 : -1.0);
            const Eigen::Vector2d tangent      = lengthwise ? across : along;
            const double          half         = 0.5 * (lengthwise ? box.size.x() : box.size.y());
            const double          length       = lengthwise ? box.size.y() : box.size.x();
            int                   facing_floor = 0;
            std::vector<int>      to_wall;
            const int             count = std::max(1, static_cast<int>(std::lround(length / res)));
            for (int sample = 0; sample < count; ++sample)
            {
                const double          t      = ((sample + 0.5) * res) - (0.5 * length);
                const Eigen::Vector2d edge   = box.centre + (half * normal) + (t * tangent);
                const auto            beyond = [&](int step) {
                    const Eigen::Vector2d at = edge + (((step + 0.5) * res) * normal);
                    return geometry.toCell(at.x(), at.y());
                };
                if (cell(beyond(0)) == kFree)
                {
                    ++facing_floor;
                    continue;
                }
                for (int step = 0; step < reach && cell(beyond(step)) == kOccupied; ++step)
                {
                    const CellIndex at = beyond(step);
                    if (walls.at<std::uint8_t>(at.y, at.x) != 0)
                    {
                        to_wall.push_back(step);
                        break;
                    }
                }
            }
            // Most of the side has to agree before it moves.
            if (facing_floor * 10 >= count * 6)
            {
                move.at(side) = -std::min(params.edge_bleed, kMaxBleedShare * 2.0 * half);
            }
            else if (static_cast<int>(to_wall.size()) * 10 >= count * 6)
            {
                const auto middle =
                    to_wall.begin() + static_cast<std::ptrdiff_t>(to_wall.size() / 2);
                std::nth_element(to_wall.begin(), middle, to_wall.end());
                move.at(side) = *middle * res;
            }
        }
        box.size.x() = std::max(res, box.size.x() + move[0] + move[1]);
        box.size.y() = std::max(res, box.size.y() + move[2] + move[3]);
        box.centre += (0.5 * (move[0] - move[1]) * along) + (0.5 * (move[2] - move[3]) * across);
    }
}

}  // namespace canopy
