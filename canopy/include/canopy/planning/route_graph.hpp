#ifndef CANOPY__PLANNING__ROUTE_GRAPH_HPP_
#define CANOPY__PLANNING__ROUTE_GRAPH_HPP_

/**
 * @file route_graph.hpp
 * @brief Lanes through a building for a route server: along the middle of the free floor, and
 *        through every doorway that the robot fits.
 */

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <vector>

#include "canopy/map/grid.hpp"

namespace canopy
{

/// How much room lanes keep and how finely they are laid.
struct RouteGraphParams
{
    double robot_radius = 0.45;  ///< No lane comes nearer to anything than this, m.
    double margin       = 0.20;  ///< Room to spare beside a lane where the floor is open, m.
    double spacing      = 0.80;  ///< Between the places where lanes meet, on open floor, m.
    double reach        = 1.60;  ///< The longest lane, m.
};

/// A lane between two places, walked either way.
struct RouteLane
{
    int    from      = 0;    ///< Index of a place.
    int    to        = 0;    ///< Index of a place.
    double clearance = 0.0;  ///< From its narrowest point to what is nearest there, m.
};

/// Places and the lanes between them, all of them one network.
struct RouteGraph
{
    std::vector<Eigen::Vector2d> places;  ///< Map frame, m.
    std::vector<RouteLane>       lanes;
};

/**
 * @brief Lays lanes over the free floor of a map.
 * @details Lanes join places that see each other with room to spare: a controller stops short of
 * one that grazes an obstacle's inflation. Two parts of the floor that this leaves apart, as on
 * either side of a doorway, are joined through the widest way between them, as far from its sides
 * as it allows. Floor the robot cannot get to from the largest part gets no lanes.
 *
 * @param cells    Occupancy grid, CV_8U Cell values; only free cells are floor.
 * @param geometry The grid of @p cells.
 * @param params   The robot's size, and how finely the lanes are laid.
 * @return The lanes; empty where no floor is as wide as the robot.
 */
[[nodiscard]] RouteGraph
layRoutes(const cv::Mat& cells, const GridGeometry& geometry, const RouteGraphParams& params);

}  // namespace canopy

#endif  // CANOPY__PLANNING__ROUTE_GRAPH_HPP_
