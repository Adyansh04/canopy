/**
 * @file drawn_rooms.cpp
 * @brief Rooms an operator drew, fitted to the walls the map has.
 */

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "canopy/rooms/detail/segmentation_steps.hpp"
#include "canopy/rooms/room_segmentation.hpp"

namespace canopy::detail
{
namespace
{

/// A room narrower than two slacks still has a core: the middle of it, this share of the way in.
constexpr double kCoreShare = 0.7;

/// An outline on the grid, in the window its room can reach.
struct DrawnRoom
{
    cv::Rect window;
    cv::Mat  beyond;      ///< CV_32F Cells outside the outline; negative inside it.
    float    core = 0.F;  ///< Floor at most this far beyond the outline is the room's for sure.
};

DrawnRoom
onGrid(const RoomOutline& outline, const cv::Mat& cells, const GridGeometry& geometry, int slack)
{
    std::vector<cv::Point> corners;
    corners.reserve(outline.size());
    for (const Eigen::Vector2d& corner : outline)
    {
        const CellIndex cell = geometry.toCell(corner.x(), corner.y());
        corners.emplace_back(cell.x, cell.y);
    }
    const cv::Rect box    = cv::boundingRect(corners);
    const int      margin = slack + 1;
    DrawnRoom      room;
    room.window = cv::Rect(
                      box.x - margin,
                      box.y - margin,
                      box.width + (2 * margin),
                      box.height + (2 * margin)) &
                  cv::Rect(0, 0, cells.cols, cells.rows);
    if (room.window.empty())
    {
        return room;
    }
    cv::Mat inside = cv::Mat::zeros(room.window.size(), CV_8U);
    cv::fillPoly(
        inside,
        std::vector<std::vector<cv::Point>>{ corners },
        cv::Scalar(255),
        cv::LINE_8,
        0,
        -room.window.tl());
    cv::Mat depth;
    cv::Mat away;
    cv::distanceTransform(inside, depth, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    cv::distanceTransform(~inside, away, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    double deepest = 0.0;
    cv::minMaxLoc(depth, nullptr, &deepest, nullptr, nullptr, cells(room.window) == kFree);
    room.beyond = away - depth;
    room.core   = static_cast<float>(-std::min(static_cast<double>(slack), kCoreShare * deepest));
    return room;
}

/// Whether a wall stands outward of @p at, a cell outside the outline, within the slack of it: the
/// floor up to that wall is the room's, which was drawn too small. Open floor is not.
bool wallBeyond(const DrawnRoom& room, const cv::Mat& cells, cv::Point at, int slack)
{
    const cv::Rect  window(0, 0, room.window.width, room.window.height);
    const cv::Point here = at - room.window.tl();
    const auto      away = [&](int dx, int dy) {
        const cv::Point near(here.x + dx, here.y + dy);
        return room.beyond.at<float>(window.contains(near) ? near : here);
    };
    const Eigen::Vector2f out =
        Eigen::Vector2f(away(1, 0) - away(-1, 0), away(0, 1) - away(0, -1)).normalized();
    const auto reach = static_cast<int>(static_cast<float>(slack + 1) - away(0, 0));
    for (int step = 1; step <= reach; ++step)
    {
        const cv::Point next(
            at.x + static_cast<int>(std::lround(static_cast<float>(step) * out.x())),
            at.y + static_cast<int>(std::lround(static_cast<float>(step) * out.y())));
        if (!room.window.contains(next) || cells.at<std::uint8_t>(next) != kFree)
        {
            return true;
        }
    }
    return false;
}

}  // namespace

int applyOutlines(
    cv::Mat& labels, int count, const cv::Mat& cells, const GridGeometry& geometry,
    std::span<const RoomOutline> drawn, double slack_m)
{
    const int              slack = geometry.cellsFor(slack_m);
    std::vector<DrawnRoom> rooms;
    rooms.reserve(drawn.size());
    for (const RoomOutline& outline : drawn)
    {
        rooms.push_back(onGrid(outline, cells, geometry, slack));
    }

    // The outline each cell lies in, the one it is deepest inside where two overlap.
    cv::Mat inside = cv::Mat::zeros(labels.size(), CV_32S);
    cv::Mat least  = cv::Mat::zeros(labels.size(), CV_32F);
    for (std::size_t slot = 0; slot < rooms.size(); ++slot)
    {
        const DrawnRoom& room = rooms[slot];
        for (int y = 0; y < room.window.height; ++y)
        {
            const auto* beyond = room.beyond.ptr<float>(y);
            auto*       best   = least.ptr<float>(room.window.y + y) + room.window.x;
            auto*       owner  = inside.ptr<int>(room.window.y + y) + room.window.x;
            for (int x = 0; x < room.window.width; ++x)
            {
                if (beyond[x] < best[x])
                {
                    best[x]  = beyond[x];
                    owner[x] = static_cast<int>(slot) + 1;
                }
            }
        }
    }

    const cv::Mat          by_walls = labels.clone();
    std::vector<cv::Point> taken;
    for (int y = 0; y < labels.rows; ++y)
    {
        const auto* cell  = cells.ptr<std::uint8_t>(y);
        const auto* owner = inside.ptr<int>(y);
        const auto* away  = least.ptr<float>(y);
        auto*       label = labels.ptr<int>(y);
        for (int x = 0; x < labels.cols; ++x)
        {
            if (cell[x] == kFree && owner[x] > 0 &&
                away[x] <= rooms[static_cast<std::size_t>(owner[x] - 1)].core)
            {
                label[x] = count + owner[x];
                taken.emplace_back(x, y);
            }
        }
    }
    // From its core a room takes the floor inside its outline, then that up to a wall which stands
    // further out than it was drawn. It stays in the region the walls gave the core, so it never
    // leaves through a doorway.
    for (const bool outside : { false, true })
    {
        for (std::size_t head = 0; head < taken.size(); ++head)
        {
            const cv::Point  at   = taken[head];
            const int        mine = labels.at<int>(at);
            const DrawnRoom& room = rooms[static_cast<std::size_t>(mine - count - 1)];
            for (const auto& [dx, dy] : kNeighbours4)
            {
                const cv::Point next(at.x + dx, at.y + dy);
                if (!room.window.contains(next) || cells.at<std::uint8_t>(next) != kFree ||
                    labels.at<int>(next) > count || by_walls.at<int>(next) != by_walls.at<int>(at))
                {
                    continue;
                }
                const float beyond = room.beyond.at<float>(next - room.window.tl());
                if (outside ? beyond > 0.F && beyond <= static_cast<float>(slack) &&
                                  wallBeyond(room, cells, next, slack) :
                              inside.at<int>(next) == mine - count)
                {
                    labels.at<int>(next) = mine;
                    taken.push_back(next);
                }
            }
        }
    }
    return count + static_cast<int>(drawn.size());
}

}  // namespace canopy::detail
