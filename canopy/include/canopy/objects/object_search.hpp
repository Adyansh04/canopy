#ifndef CANOPY__OBJECTS__OBJECT_SEARCH_HPP_
#define CANOPY__OBJECTS__OBJECT_SEARCH_HPP_

/**
 * @file object_search.hpp
 * @brief Finding mapped objects by what a person calls them, or by an embedding of the words.
 */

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

/// Whether @p haystack holds @p needle, whatever the case of either; an empty needle is never held.
[[nodiscard]] bool containsWord(std::string_view haystack, std::string_view needle);

/// Whether @p query names nothing in particular: it is empty, or holds only @p words, as "all the
/// objects" does, whatever its case and punctuation.
[[nodiscard]] bool namesNothing(std::string_view query, const std::vector<std::string>& words);

/**
 * @brief Scores objects against a query, best first.
 * @details A query that names nothing, or an object's own id, matches fully; so does the object's
 * label or name in the room table's words. A label or name that holds the query or is held by it
 * scores 0.8, the caption 0.6, and a runner-up label half its share of the votes. An embedding
 * scores by cosine, and the better of the two counts. A stale object scores half. Within the 0.8
 * and 0.6 scores, each of the query's words beyond the first that the label, name or caption
 * holds adds a share of 0.1, so "green cube" ranks a cube described green over other cubes. Equal
 * scores go by id.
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

}  // namespace canopy

#endif  // CANOPY__OBJECTS__OBJECT_SEARCH_HPP_
