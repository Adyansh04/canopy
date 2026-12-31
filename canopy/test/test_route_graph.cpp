/**
 * @file test_route_graph.cpp
 * @brief Lanes through a building: wide enough everywhere, one network, through every doorway that
 *        the robot fits, and as Nav2's route server reads them.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <set>
#include <vector>

#include "canopy/detail/disjoint_sets.hpp"
#include "canopy/planning/route_graph.hpp"
#include "canopy/store/route_graph_file.hpp"

namespace canopy
{
namespace
{

constexpr double kCell = 0.05;

/// A building drawn in metres: solid until floor is cut into it.
struct Plan
{
    cv::Mat      cells;
    GridGeometry geometry;

    Plan(double width, double height)
      : cells(cv::Mat(at(height), at(width), CV_8UC1, cv::Scalar(kOccupied)))
      , geometry{ kCell, 0.0, 0.0, cells.cols, cells.rows }
    {}

    void fill(double x0, double y0, double x1, double y1, Cell cell) const
    {
        cells(cv::Rect(cv::Point(at(x0), at(y0)), cv::Point(at(x1), at(y1)))).setTo(cell);
    }

    static int at(double metres) { return static_cast<int>(std::lround(metres / kCell)); }
};

/// Two rooms of 4 x 4 m side by side, with a doorway @p door m wide between them.
Plan twoRooms(double door)
{
    Plan plan(8.6, 4.4);
    plan.fill(0.2, 0.2, 4.2, 4.2, kFree);
    plan.fill(4.4, 0.2, 8.4, 4.2, kFree);
    plan.fill(4.2, 2.0, 4.4, 2.0 + door, kFree);
    return plan;
}

/// How far each lane keeps from the nearest cell that is not free, m, measured point by point.
double narrowest(const Plan& plan, const RouteGraph& graph)
{
    double least = std::numeric_limits<double>::infinity();
    for (const RouteLane& lane : graph.lanes)
    {
        const Eigen::Vector2d& from = graph.places[static_cast<std::size_t>(lane.from)];
        const Eigen::Vector2d& to   = graph.places[static_cast<std::size_t>(lane.to)];
        for (int n = 0; n <= 20; ++n)
        {
            const Eigen::Vector2d at = from + ((n / 20.0) * (to - from));
            for (int y = 0; y < plan.cells.rows; ++y)
            {
                for (int x = 0; x < plan.cells.cols; ++x)
                {
                    if (plan.cells.at<std::uint8_t>(y, x) != kFree)
                    {
                        least = std::min(
                            least,
                            std::hypot(
                                plan.geometry.centreX(x) - at.x(),
                                plan.geometry.centreY(y) - at.y()));
                    }
                }
            }
        }
    }
    return least;
}

/// How many networks the places and lanes make.
std::size_t networks(const RouteGraph& graph)
{
    detail::DisjointSets  sets(graph.places.size());
    std::set<std::size_t> roots;
    for (const RouteLane& lane : graph.lanes)
    {
        sets.join(static_cast<std::size_t>(lane.from), static_cast<std::size_t>(lane.to));
    }
    for (std::size_t place = 0; place < graph.places.size(); ++place)
    {
        roots.insert(sets.of(place));
    }
    return roots.size();
}

bool anyPlaceIn(const RouteGraph& graph, double x0, double y0, double x1, double y1)
{
    return std::ranges::any_of(graph.places, [&](const Eigen::Vector2d& place) {
        return place.x() > x0 && place.x() < x1 && place.y() > y0 && place.y() < y1;
    });
}

constexpr RouteGraphParams kSmallRobot{ .robot_radius = 0.3 };

TEST(RouteGraph, LanesRunThroughADoorwayTheRobotFits)
{
    // Too narrow for the room to spare that lanes keep elsewhere: 0.4 m to either side.
    const Plan       plan  = twoRooms(0.8);
    const RouteGraph graph = layRoutes(plan.cells, plan.geometry, kSmallRobot);
    EXPECT_TRUE(anyPlaceIn(graph, 0.2, 0.2, 4.2, 4.2));
    EXPECT_TRUE(anyPlaceIn(graph, 4.4, 0.2, 8.4, 4.2));
    EXPECT_EQ(networks(graph), 1U);
    EXPECT_GE(narrowest(plan, graph), kSmallRobot.robot_radius - kCell);
    for (const RouteLane& lane : graph.lanes)
    {
        EXPECT_GE(lane.clearance, kSmallRobot.robot_radius);
    }
    // Through the middle of it.
    const bool centred = std::ranges::any_of(graph.lanes, [&](const RouteLane& lane) {
        const Eigen::Vector2d& a = graph.places[static_cast<std::size_t>(lane.from)];
        const Eigen::Vector2d& b = graph.places[static_cast<std::size_t>(lane.to)];
        if ((a.x() < 4.3) == (b.x() < 4.3))
        {
            return false;
        }
        const double y = a.y() + ((4.3 - a.x()) / (b.x() - a.x()) * (b.y() - a.y()));
        return std::abs(y - 2.4) <= 0.1;
    });
    EXPECT_TRUE(centred);
}

TEST(RouteGraph, FloorBehindADoorwayTooNarrowForTheRobotHasNoLanes)
{
    Plan plan = twoRooms(0.5);
    plan.fill(6.4, 0.2, 8.4, 4.2, kOccupied);  // The room behind it is the smaller one.
    const RouteGraph graph = layRoutes(plan.cells, plan.geometry, kSmallRobot);
    EXPECT_TRUE(anyPlaceIn(graph, 0.2, 0.2, 4.2, 4.2));
    EXPECT_FALSE(anyPlaceIn(graph, 4.4, 0.2, 8.4, 4.2));
    EXPECT_EQ(networks(graph), 1U);
}

TEST(RouteGraph, ANarrowRoomGetsPlacesToo)
{
    // 0.8 m wide: nowhere in it is the room to spare that open floor has.
    Plan plan(6.4, 6.4);
    plan.fill(0.2, 0.2, 4.2, 6.2, kFree);
    plan.fill(4.4, 0.2, 5.2, 6.2, kFree);
    plan.fill(4.2, 5.0, 4.4, 5.8, kFree);
    const RouteGraph graph = layRoutes(plan.cells, plan.geometry, kSmallRobot);
    EXPECT_TRUE(anyPlaceIn(graph, 4.4, 0.2, 5.2, 2.0)) << "at the far end of it";
    EXPECT_EQ(networks(graph), 1U);
    EXPECT_GE(narrowest(plan, graph), kSmallRobot.robot_radius - kCell);
}

TEST(RouteGraph, UnknownFloorAndAMapWithNoneGetNoLanes)
{
    Plan plan(8.4, 4.4);
    EXPECT_TRUE(layRoutes(plan.cells, plan.geometry, kSmallRobot).places.empty());
    plan.fill(0.2, 0.2, 4.2, 4.2, kFree);
    plan.fill(4.2, 0.2, 8.2, 4.2, kUnknown);
    const RouteGraph graph = layRoutes(plan.cells, plan.geometry, kSmallRobot);
    EXPECT_FALSE(graph.places.empty());
    EXPECT_FALSE(anyPlaceIn(graph, 4.0, 0.0, 8.4, 4.4));
}

TEST(RouteGraph, NoLaneTouchesClutter)
{
    Plan    plan(10.4, 8.4);
    cv::RNG random(5);
    plan.fill(0.2, 0.2, 10.2, 8.2, kFree);
    for (int n = 0; n < 24; ++n)
    {
        const double x = random.uniform(0.2, 9.4);
        const double y = random.uniform(0.2, 7.4);
        plan.fill(x, y, x + random.uniform(0.1, 0.8), y + random.uniform(0.1, 0.8), kOccupied);
    }
    const RouteGraph graph = layRoutes(plan.cells, plan.geometry, kSmallRobot);
    EXPECT_GT(graph.places.size(), 20U);
    EXPECT_EQ(networks(graph), 1U);
    EXPECT_GE(narrowest(plan, graph), kSmallRobot.robot_radius - kCell);
}

TEST(RouteGraph, TheFileSaysWhatNav2Reads)
{
    const RouteGraph graph{
        .places = { { 1.0, 1.0 }, { 2.0, 1.0 }, { 3.0, 1.0 } },
        .lanes  = { { .from = 0, .to = 1, .clearance = 0.5 },
                    { .from = 1, .to = 2, .clearance = 0.4 } },
    };
    const GridGeometry           geometry{ 1.0, 0.0, 0.0, 4, 2 };
    const cv::Mat                labels = (cv::Mat_<int>(2, 4) << 0, 0, 0, 0, 0, 1, 2, 2);
    const std::vector<RouteRoom> rooms{
        { .id = "R4", .type = "corridor", .speed_percent = 60.0 },
        { .id = "R7", .type = "", .speed_percent = 0.0 },
    };
    const auto  json = nlohmann::json::parse(routeGraphJson(graph, labels, geometry, rooms, "map"));
    const auto& features = json.at("features");
    ASSERT_EQ(features.size(), 7U) << "three places, and two lanes each way";
    std::set<int> ids;
    for (const auto& feature : features)
    {
        ids.insert(feature.at("properties").at("id").get<int>());
    }
    EXPECT_EQ(ids.size(), 7U);
    EXPECT_EQ(features[0].at("geometry").at("type"), "Point");
    EXPECT_EQ(features[0].at("properties").at("frame"), "map");
    EXPECT_EQ(features[0].at("properties").at("metadata").at("class"), "corridor");
    const auto& there = features[3].at("properties");
    const auto& back  = features[4].at("properties");
    EXPECT_EQ(there.at("startid"), 0);
    EXPECT_EQ(there.at("endid"), 1);
    EXPECT_EQ(back.at("startid"), 1);
    EXPECT_EQ(back.at("endid"), 0);
    EXPECT_EQ(there.at("metadata").at("room"), "R4");
    EXPECT_DOUBLE_EQ(there.at("metadata").at("speed_limit"), 60.0);
    EXPECT_DOUBLE_EQ(there.at("metadata").at("clearance"), 0.5);
    const auto& other = features[5].at("properties").at("metadata");
    EXPECT_EQ(other.at("room"), "R7");
    EXPECT_FALSE(other.contains("class"));
    EXPECT_FALSE(other.contains("speed_limit"));
}

TEST(RouteGraph, TheFileIsWrittenOnlyWhenItChanges)
{
    const auto folder = std::filesystem::temp_directory_path() / "canopy_route_graph";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    bool changed = false;
    EXPECT_EQ(writeRouteGraph(folder, "one", changed), "");
    EXPECT_TRUE(changed);
    EXPECT_EQ(writeRouteGraph(folder, "one", changed), "");
    EXPECT_FALSE(changed);
    EXPECT_EQ(writeRouteGraph(folder, "two", changed), "");
    EXPECT_TRUE(changed);
    EXPECT_NE(writeRouteGraph(folder / "missing", "one", changed), "");
    std::filesystem::remove_all(folder);
}

}  // namespace
}  // namespace canopy
