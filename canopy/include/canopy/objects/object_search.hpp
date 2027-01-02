#ifndef CANOPY__OBJECTS__OBJECT_SEARCH_HPP_
#define CANOPY__OBJECTS__OBJECT_SEARCH_HPP_

/**
 * @file object_search.hpp
 * @brief Finding mapped objects by what a person calls them, or by an embedding of the words.
 */

#include <Eigen/Core>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "canopy/objects/object_map.hpp"
#include "canopy/rooms/room_typing.hpp"

namespace canopy
{

/// How queries are scored.
struct SearchParams
{
    double embedding_floor = 0.05;  ///< Cosine at and below which an embedding scores nothing.
    double embedding_span  = 0.25;  ///< Cosine above the floor at which an embedding scores 1.
    double found_score     = 0.5;   ///< Best score at which a search counts as finding the thing.
    /// Words that name nothing in particular, such as "all" and "objects": a query of only these
    /// asks for everything.
    std::vector<std::string> everything_words;
};

/// Scores apart by less than this are equal: a match this close to the best is as good as it.
inline constexpr double kScoreTie = 1e-6;

/// An object a query matched, and how well, from 0 to 1.
struct SearchMatch
{
    const MappedObject* object = nullptr;
    double              score  = 0.0;
};

/// The id a mapped object is published and saved under, such as "O12".
[[nodiscard]] std::string objectId(int id);

/// Whether @p a and @p b are the same text, whatever their case.
[[nodiscard]] bool equalsIgnoringCase(std::string_view a, std::string_view b);

/// Whether @p words are among those of @p text, one after the other, whatever the case and in the
/// singular or the plural; no words never are. The first may be the end of a compound: "armchair"
/// holds "chair", but "cabinet" does not hold "bin", nor "stool" "tool".
[[nodiscard]] bool containsWord(std::string_view text, std::string_view words);

/// Whether @p name is the name of a @p kind: its words end with those of @p kind, as containsWord()
/// takes them, before any "with" or "on the". A "red mug with a lid" is a mug; a "mug rack" is none.
[[nodiscard]] bool namesA(std::string_view name, std::string_view kind);

/// The words of @p text, in lower case, split wherever it holds no letter or digit.
[[nodiscard]] std::vector<std::string> wordsOf(std::string_view text);

/// Whether @p query names nothing in particular: it is empty, or holds only @p words, as "all the
/// objects" does, whatever its case and punctuation.
[[nodiscard]] bool namesNothing(std::string_view query, const std::vector<std::string>& words);

/**
 * @brief Scores objects against a query, best first.
 * @details A query that names nothing, or an object's own id, matches fully; so does the object's
 * label or name in the room table's words. A label or name that is the name of what was asked for,
 * or a query that names what the label says, scores 0.8, another name the describer gave it 0.7,
 * the caption 0.6, and a runner-up label half its share of the votes. A thing that is only named
 * with the word, as a tool holder is for "tool", or a table for "table lamp", scores 0.4: too
 * little to be what was asked for. An embedding scores by cosine, and the better of the two counts.
 * Within the 0.8, 0.7 and 0.6 scores, each of the query's words beyond the first that the label,
 * name or caption holds adds a share of 0.1, so "green cube" ranks a cube described green over
 * other cubes. Whether an object is still where it was does not count. Equal scores go by id.
 *
 * @param candidates      The objects to score.
 * @param query           What was asked for; may be empty.
 * @param query_embedding The query's embedding, or empty.
 * @param types           The room table, for the words it uses for each label.
 * @param params          Embedding scoring and the words that name nothing.
 * @return The candidates that scored above 0, highest first.
 */
[[nodiscard]] std::vector<SearchMatch> searchObjects(
    std::span<const MappedObject* const> candidates, std::string_view query,
    const std::vector<float>& query_embedding, const RoomTypeTable& types,
    const SearchParams& params);

/// Sorts matches highest score first, equal ones by id.
void bestFirst(std::vector<SearchMatch>& matches);

/// How far from a hand the object it has just closed on may be mapped, m.
struct GraspReach
{
    double hand  = 0.30;  ///< From the hand to the middle of what it holds (objects.held_reach_m).
    double drift = 0.35;  ///< The map off by the localiser's drift (objects.position_tolerance).
    double voxel = 0.04;  ///< The map's voxel edge. Two objects this equally near are told apart by
                          ///< the words.
};

/**
 * @brief The object a hand at @p at has just closed on.
 * @details The one nearest to the hand, whatever it is called: a task and a detector seldom have
 * the same words for a thing, and a describer calls one of two red cubes pink. The words decide
 * between objects about equally near. Where nothing is at the hand, they name the one it took off
 * a map that has drifted.
 *
 * @param near    The objects that may be in it: on the map, in no hand, no table or shelf.
 * @param named   Those of them the task's words can mean, best first.
 * @param at      The hand, map frame, m.
 * @param reach   How far from it the object may be.
 * @return The object, or nullptr when the hand has something the map does not know.
 */
[[nodiscard]] const MappedObject* graspedObject(
    std::span<const MappedObject* const> near, std::span<const SearchMatch> named,
    const Eigen::Vector3d& at, const GraspReach& reach);

}  // namespace canopy

#endif  // CANOPY__OBJECTS__OBJECT_SEARCH_HPP_
