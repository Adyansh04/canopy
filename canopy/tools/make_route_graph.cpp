/**
 * @file make_route_graph.cpp
 * @brief Lays a route graph for Nav2's route server over a map on disk, where no canopy keeps one:
 *        make_route_graph <map.yaml> <out.geojson> [robot radius, m].
 */

#include <yaml-cpp/yaml.h>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

#include "canopy/map/grid.hpp"
#include "canopy/planning/route_graph.hpp"
#include "canopy/store/detail/whole_file.hpp"
#include "canopy/store/route_graph_file.hpp"

namespace
{

struct Map
{
    cv::Mat              cells;  // CV_8U Cell
    canopy::GridGeometry geometry;
};

/// Reads a map as map_server does, in its trinary mode.
Map readMap(const std::filesystem::path& path)
{
    const YAML::Node            yaml  = YAML::LoadFile(path.string());
    const std::filesystem::path image = path.parent_path() / yaml["image"].as<std::string>();
    cv::Mat                     grey  = cv::imread(image.string(), cv::IMREAD_GRAYSCALE);
    if (grey.empty())
    {
        throw std::runtime_error("cannot read " + image.string());
    }
    if (yaml["negate"].as<int>(0) != 0)
    {
        grey = 255 - grey;
    }
    // Rows run from the map's highest y in the picture, and from its lowest in a grid.
    cv::flip(grey, grey, 0);
    cv::Mat occupied;
    grey.convertTo(occupied, CV_32F, -1.0 / 255.0, 1.0);
    Map map;
    map.cells = cv::Mat(grey.size(), CV_8UC1, cv::Scalar(canopy::kUnknown));
    map.cells.setTo(canopy::kFree, occupied < yaml["free_thresh"].as<double>());
    map.cells.setTo(canopy::kOccupied, occupied > yaml["occupied_thresh"].as<double>());
    map.geometry = { yaml["resolution"].as<double>(),
                     yaml["origin"][0].as<double>(),
                     yaml["origin"][1].as<double>(),
                     grey.cols,
                     grey.rows };
    return map;
}

void makeRouteGraph(const char* from, const char* to, const char* radius)
{
    const Map                map = readMap(from);
    canopy::RouteGraphParams params;
    if (radius != nullptr)
    {
        params.robot_radius = std::stod(radius);
    }
    const canopy::RouteGraph graph = canopy::layRoutes(map.cells, map.geometry, params);
    const std::string        failure =
        canopy::detail::writeWhole(to, canopy::routeGraphJson(graph, {}, map.geometry, {}, "map"));
    if (!failure.empty())
    {
        throw std::runtime_error(failure);
    }
    std::cout << std::format("{} places, {} lanes\n", graph.places.size(), graph.lanes.size());
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3 || argc > 4)
    {
        std::cerr << "usage: make_route_graph <map.yaml> <out.geojson> [robot radius, m]\n";
        return EXIT_FAILURE;
    }
    try
    {
        makeRouteGraph(argv[1], argv[2], argc == 4 ? argv[3] : nullptr);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
