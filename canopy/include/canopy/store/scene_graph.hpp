#ifndef CANOPY__STORE__SCENE_GRAPH_HPP_
#define CANOPY__STORE__SCENE_GRAPH_HPP_

/**
 * @file scene_graph.hpp
 * @brief The world as a scene graph in JSON, for tools and planners outside ROS.
 */

#include <filesystem>
#include <string>
#include <string_view>

#include "canopy/world/world_snapshot.hpp"

namespace canopy
{

/// The schema every scene graph names, as `canopy/schema/scene_graph.schema.json` defines it.
inline constexpr std::string_view kSceneGraphSchema = "canopy.scene_graph/1";

/**
 * @brief The world as a scene graph: the building, its rooms and the objects in them.
 * @details Rooms carry their id, name, type, outline, area, doorways and neighbours, and the ids
 * of their objects; objects carry their id, label, name, room, state, box, existence belief, last
 * sighting and relations (`on`, the object each rests on). Only objects canopy shows are in it:
 * confirmed and not removed. Positions are in @p frame, m; times in the node's clock, s.
 *
 * @param world The world to describe.
 * @param now_s The time beliefs are read at, s.
 * @param frame The frame the positions are in, such as map.
 * @return The JSON text, two-space indented.
 */
[[nodiscard]] std::string
sceneGraphJson(const WorldSnapshot& world, double now_s, std::string_view frame);

/**
 * @brief Writes @p json as `scene_graph.json` in @p directory, through a temporary file so a
 *        reader never sees half of it.
 * @return Why it could not be written; empty when it was.
 */
[[nodiscard]] std::string
writeSceneGraph(const std::filesystem::path& directory, std::string_view json);

}  // namespace canopy

#endif  // CANOPY__STORE__SCENE_GRAPH_HPP_
