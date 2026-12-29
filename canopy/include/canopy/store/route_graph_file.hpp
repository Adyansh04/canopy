#ifndef CANOPY__STORE__ROUTE_GRAPH_FILE_HPP_
#define CANOPY__STORE__ROUTE_GRAPH_FILE_HPP_

/**
 * @file route_graph_file.hpp
 * @brief The lanes through a building as the GeoJSON file that Nav2's route server loads.
 */

#include <filesystem>
#include <opencv2/core.hpp>
#include <span>
#include <string>
#include <string_view>

#include "canopy/map/grid.hpp"
#include "canopy/planning/route_graph.hpp"

namespace canopy
{

/// The file's name in a world's directory.
inline constexpr std::string_view kRouteGraphFile = "route_graph.geojson";

/// What the lanes through a room carry.
struct RouteRoom
{
    std::string id;                   ///< "R3".
    std::string type;                 ///< A room type of the table, or empty.
    double      speed_percent = 0.0;  ///< Of the robot's top speed; 0 for no limit.
};

/**
 * @brief The lanes as GeoJSON: a point per place, and per lane a line each way.
 * @details Places and lanes carry, as metadata, the room they lie in, with its type as `class` and
 * the lanes its `speed_limit`, %, where it has one: the keys that Nav2's SemanticScorer and
 * AdjustSpeedLimit read. Lanes carry their `clearance` as well, m.
 *
 * @param graph    The lanes.
 * @param labels   The room of each cell of @p geometry, CV_32S; 0 outside every room.
 * @param geometry The grid of @p labels.
 * @param rooms    The rooms, that of label n at n - 1.
 * @param frame    The frame the places are in, such as map.
 */
[[nodiscard]] std::string routeGraphJson(
    const RouteGraph& graph, const cv::Mat& labels, const GridGeometry& geometry,
    std::span<const RouteRoom> rooms, std::string_view frame);

/**
 * @brief Writes @p json as the route graph of the world in @p directory, unless it is there already.
 * @param[out] changed Whether it was written.
 * @return Why it could not be written; empty when it could.
 */
[[nodiscard]] std::string
writeRouteGraph(const std::filesystem::path& directory, std::string_view json, bool& changed);

}  // namespace canopy

#endif  // CANOPY__STORE__ROUTE_GRAPH_FILE_HPP_
