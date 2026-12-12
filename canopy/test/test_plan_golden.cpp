/**
 * @file test_plan_golden.cpp
 * @brief The coverage plans the planner makes today, recorded: its refactors must choose the
 *        same viewpoints. After an intended change, record them again with
 *        CANOPY_UPDATE_GOLDEN=1 and review the diff of test/golden/.
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <format>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/rooms/room_segmentation.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

/// Stands at @p viewpoint and integrates a frame per heading; the pose the robot ends in.
Pose2D
look(const World& world, const Camera& camera, CoverageMap& coverage, const Viewpoint& viewpoint)
{
    for (const double heading : viewpoint.headings)
    {
        const Eigen::Isometry3d  pose  = camera.pose(viewpoint.x, viewpoint.y, heading);
        const std::vector<float> depth = camera.render(world, pose);
        coverage.integrate(
            { depth.data(),
              camera.intrinsics.width,
              camera.intrinsics.height,
              static_cast<std::size_t>(camera.intrinsics.width) },
            camera.intrinsics,
            pose);
    }
    return { viewpoint.x, viewpoint.y, viewpoint.headings.back() };
}

/// The viewpoints a coverage run from @p start chooses, one line each: position and headings,
/// to 0.1 mm and 0.1 mrad, then how the run ended.
std::vector<std::string> coverageRun(const World& world, Pose2D start, int limit)
{
    const Camera       camera;
    CoverageMap        coverage;
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    coverage.setMap(world.cells, world.geometry);
    ViewpointPlanner         planner({}, camera.model);
    std::vector<std::string> lines;
    Pose2D                   robot = start;
    for (int step = 0; step < limit; ++step)
    {
        const Plan plan = planner.nextCoverage(coverage, rooms.labels, robot);
        if (plan.status != PlanStatus::kViewpoint)
        {
            lines.push_back(std::format("status {}", static_cast<int>(plan.status)));
            return lines;
        }
        std::string line = std::format("{:.4f} {:.4f}", plan.viewpoint.x, plan.viewpoint.y);
        for (const double heading : plan.viewpoint.headings)
        {
            line += std::format(" {:.4f}", heading);
        }
        lines.push_back(std::move(line));
        robot = look(world, camera, coverage, plan.viewpoint);
        planner.report(coverage, plan.viewpoint.id, true);
    }
    lines.emplace_back("limit");
    return lines;
}

/// The apartment's floor plan as a world: what the map holds occupied or unknown stands as wall.
World apartment()
{
    const cv::Mat image =
        cv::imread(std::string(CANOPY_TEST_MAPS) + "/apartment.pgm", cv::IMREAD_GRAYSCALE);
    cv::Mat flipped;
    cv::flip(image, flipped, 0);
    World world;
    world.heights = cv::Mat(flipped.size(), CV_32F, cv::Scalar(kWallHeight));
    world.heights.setTo(0.0F, flipped >= 250);
    world.finish();
    return world;
}

/// Where the floor is most open: the robot starts there.
Pose2D openest(const World& world)
{
    cv::Mat distance;
    cv::distanceTransform(world.cells == kFree, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    cv::Point best;
    cv::minMaxLoc(distance, nullptr, nullptr, nullptr, &best);
    return { world.geometry.centreX(best.x), world.geometry.centreY(best.y), 0.0 };
}

void matchGolden(const std::string& name, const std::vector<std::string>& lines)
{
    const std::string path = std::string(CANOPY_GOLDEN_DIR) + "/" + name;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, before the test starts any thread.
    if (std::getenv("CANOPY_UPDATE_GOLDEN") != nullptr)
    {
        std::ofstream out(path);
        for (const std::string& line : lines)
        {
            out << line << '\n';
        }
        GTEST_SKIP() << "recorded " << path;
    }
    std::ifstream            in(path);
    std::vector<std::string> golden;
    for (std::string line; std::getline(in, line);)
    {
        golden.push_back(line);
    }
    ASSERT_FALSE(golden.empty()) << path << " is missing; record it with CANOPY_UPDATE_GOLDEN=1";
    EXPECT_EQ(lines, golden) << name;
}

TEST(PlanGolden, TwoRoomsAndACorridor)
{
    matchGolden("two_rooms.txt", coverageRun(twoRoomsAndACorridor(), { 1.0, 0.9, 0.0 }, 60));
}

TEST(PlanGolden, TheApartmentsFirstViewpoints)
{
    const World world = apartment();
    matchGolden("apartment.txt", coverageRun(world, openest(world), 20));
}

}  // namespace
}  // namespace canopy
