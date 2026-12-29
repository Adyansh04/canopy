/**
 * @file route_graph_file.cpp
 * @brief The route graph's GeoJSON.
 */

#include "canopy/store/route_graph_file.hpp"

#include <cmath>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>

#include "canopy/store/detail/whole_file.hpp"

namespace canopy
{
namespace
{

using Json = nlohmann::ordered_json;

/// To the millimetre: a map cell is some centimetres.
double rounded(double metres) { return std::round(metres * 1e3) / 1e3; }

Json pointOf(const Eigen::Vector2d& at) { return { rounded(at.x()), rounded(at.y()) }; }

Json feature(Json properties, std::string_view shape, Json coordinates)
{
    return { { "type", "Feature" },
             { "properties", std::move(properties) },
             { "geometry",
               { { "type", std::string(shape) }, { "coordinates", std::move(coordinates) } } } };
}

}  // namespace

std::string routeGraphJson(
    const RouteGraph& graph, const cv::Mat& labels, const GridGeometry& geometry,
    std::span<const RouteRoom> rooms, std::string_view frame)
{
    const auto room_at = [&](const Eigen::Vector2d& at) -> const RouteRoom* {
        const CellIndex cell = geometry.toCell(at.x(), at.y());
        const int       label =
            !labels.empty() && geometry.contains(cell) ? labels.at<int>(cell.y, cell.x) : 0;
        return label > 0 && label <= static_cast<int>(rooms.size()) ?
                   &rooms[static_cast<std::size_t>(label - 1)] :
                   nullptr;
    };
    const auto about = [](const RouteRoom* room) {
        Json metadata = Json::object();
        if (room != nullptr)
        {
            metadata["room"] = room->id;
            if (!room->type.empty())
            {
                metadata["class"] = room->type;
            }
        }
        return metadata;
    };
    Json features = Json::array();
    int  next_id  = 0;
    for (const Eigen::Vector2d& place : graph.places)
    {
        features.push_back(feature(
            { { "id", next_id++ },
              { "frame", std::string(frame) },
              { "metadata", about(room_at(place)) } },
            "Point",
            pointOf(place)));
    }
    for (const RouteLane& lane : graph.lanes)
    {
        const Eigen::Vector2d& from     = graph.places[static_cast<std::size_t>(lane.from)];
        const Eigen::Vector2d& to       = graph.places[static_cast<std::size_t>(lane.to)];
        const RouteRoom*       room     = room_at(0.5 * (from + to));
        Json                   metadata = about(room);
        metadata["clearance"]           = rounded(lane.clearance);
        if (room != nullptr && room->speed_percent > 0.0)
        {
            metadata["speed_limit"] = room->speed_percent;
        }
        const auto add =
            [&](int start, int end, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
                features.push_back(feature(
                    { { "id", next_id++ },
                      { "startid", start },
                      { "endid", end },
                      { "metadata", metadata } },
                    "MultiLineString",
                    Json::array({ Json::array({ pointOf(a), pointOf(b) }) })));
            };
        add(lane.from, lane.to, from, to);
        add(lane.to, lane.from, to, from);
    }
    // A feature a line, as Nav2's own graphs are laid out.
    std::string text =
        R"({"type": "FeatureCollection", "name": "graph", "crs": {"type": "name", "properties": )"
        R"({"name": "urn:ogc:def:crs:EPSG::3857"}}, "features": [)";
    const char* between = "\n";
    for (const Json& one : features)
    {
        text += between;
        text += one.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        between = ",\n";
    }
    return text + "\n]}\n";
}

std::string
writeRouteGraph(const std::filesystem::path& directory, std::string_view json, bool& changed)
{
    const std::filesystem::path path = directory / kRouteGraphFile;
    std::ifstream               in(path, std::ios::binary);
    const std::string before{ std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
    changed = before != json;
    return changed ? detail::writeWhole(path, json) : std::string{};
}

}  // namespace canopy
