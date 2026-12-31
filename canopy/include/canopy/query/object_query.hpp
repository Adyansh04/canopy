#ifndef CANOPY__QUERY__OBJECT_QUERY_HPP_
#define CANOPY__QUERY__OBJECT_QUERY_HPP_

/**
 * @file object_query.hpp
 * @brief Questions about the mapped objects: what, where, how sure, and resting on, in or under
 *        what.
 */

#include <Eigen/Core>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "canopy/objects/object_search.hpp"
#include "canopy/world/world_snapshot.hpp"

namespace canopy
{

/// How an object stands to another.
enum class Relation : std::uint8_t
{
    kNone,
    kOn,     ///< Rests on the other, as relateSupports() found it.
    kIn,     ///< Its centre inside the other's box, as a mug in a cabinet.
    kUnder,  ///< Below the other's top, within its footprint, as a box under a table.
};

/// The relation a request names ("on", "in", "under"); nullopt for a word that is none of them.
[[nodiscard]] std::optional<Relation> relationNamed(std::string_view word);

/**
 * @brief What @p query looks for beside @p relation, which it may say a second time.
 * @details "mug on the dining table", asked `on` that table, is "mug", and "on O5" is every thing
 * there, so empty.
 *
 * @param query    The words asked for.
 * @param relation The word of the relation asked for, "on", "in" or "under".
 * @param other    The object it is asked to.
 * @return The words before that relation to @p other, or the whole query where it does not say it.
 */
[[nodiscard]] std::string
thingAsked(std::string_view query, std::string_view relation, const MappedObject& other);

/// A question about the objects, validated where it entered. Filters left at their defaults
/// let everything through.
struct ObjectQuery
{
    std::string        text;              ///< Label, name, id or free text; empty matches anything.
    std::vector<float> embedding;         ///< The text's embedding, or empty.
    const Room*        room = nullptr;    ///< Only objects in this room; null for anywhere.
    std::optional<Eigen::Vector2d> near;  ///< Only objects whose box centre is within...
    double                         near_radius_m   = 0.0;  ///< ...this of it, map frame, m.
    Relation                       relation        = Relation::kNone;
    int                            relation_object = 0;  ///< The other object of the relation.
    double seen_after_s  = -std::numeric_limits<double>::infinity();  ///< Last seen since, s.
    double min_existence = 0.0;   ///< Least belief that it is still there, at now_s.
    bool   include_stale = true;  ///< Also what was looked for and not found, at a lower score.
    double now_s         = 0.0;   ///< When the question is asked, s.
};

/**
 * @brief Answers @p query over the objects a snapshot shows, best match first.
 * @details The cheap filters run first: time, distance, belief, relation and room. What passes
 * is scored as searchObjects() scores it, a stale object at half, and one struck off after looks at
 * a quarter: the last only where the query names it and there are other places it may be at.
 *
 * @param world  The snapshot the answer comes from.
 * @param query  The question.
 * @param types  The room table, for the words it uses for each label.
 * @param params Embedding scoring and the words that name nothing.
 * @return The objects that pass every filter and score above 0, highest first.
 */
[[nodiscard]] std::vector<SearchMatch> runQuery(
    const WorldSnapshot& world, const ObjectQuery& query, const RoomTypeTable& types,
    const SearchParams& params);

/// Whether @p object stands to @p other as @p relation says; kNone always holds.
[[nodiscard]] bool relates(const MappedObject& object, Relation relation, const MappedObject& other);

}  // namespace canopy

#endif  // CANOPY__QUERY__OBJECT_QUERY_HPP_
