#ifndef CANOPY__ROOMS__ROOM_TYPING_HPP_
#define CANOPY__ROOMS__ROOM_TYPING_HPP_

/**
 * @file room_typing.hpp
 * @brief What kind of room a region is, from the objects in it and its shape.
 *
 * Naive Bayes over the distinct labels found in the room, from a table of how often each label
 * appears in each room type. Scoring by co-occurring objects types distinctive rooms (kitchen,
 * bedroom, bathroom) well and generic ones poorly (Chen et al. 2022), so a type comes with a
 * probability: a describer is asked where it is low, and an operator can overrule it. Long narrow
 * regions with little in them are hallways whatever the table says.
 */

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace canopy
{

/// What gave a room its type.
enum class TypeSource : std::uint8_t
{
    kNone,       ///< Not typed.
    kObjects,    ///< The objects in it, through classifyRoom().
    kDescriber,  ///< A describer's answer.
    kOperator,   ///< An operator; it stands.
};

/// The word a type source is saved and published as: "", "objects", "describer" or "operator".
[[nodiscard]] std::string_view typeSourceName(TypeSource source);

/// The type source a saved or published word stands for; an unknown word is TypeSource::kNone.
[[nodiscard]] TypeSource typeSourceFrom(std::string_view name);

/// How likely each room type is to hold each object label, and the shape rule for hallways.
struct RoomTypeTable
{
    std::vector<std::string>                   types;       ///< Room type names.
    std::vector<double>                        priors;      ///< P(type), in the order of `types`.
    std::map<std::string, std::vector<double>> likelihood;  ///< label -> P(present | type).
    std::map<std::string, std::string>         synonyms;    ///< Other word -> the table's word.
    double unlisted = 0.08;  ///< P(present | type) for a label the type does not list.
    /// Types that share a room without a wall between them and still are rooms to people: a kitchen
    /// that opens onto the living room (cutByUse()).
    std::vector<std::string> open_plan;

    /// A hallway: narrower than max_width, and corridor_aspect times longer than wide, or aspect
    /// times longer with at most most_objects kinds in it. Typed with this probability.
    struct Hallway
    {
        double      max_width       = 2.2;  ///< Wider than this is no hallway, m.
        double      aspect          = 3.0;  ///< Length over width, for a room with little in it.
        std::size_t most_objects    = 2;    ///< Most distinct labels a room with `aspect` holds.
        double      corridor_aspect = 5.0;  ///< Length over width, whatever the room holds.
        double      probability     = 0.8;  ///< Confidence of the hallway typing.
    } hallway;

    /// Parses the `room_types` table, the `synonyms` and the `hallway` rule of a YAML file; throws
    /// YAML::Exception on bad input.
    static RoomTypeTable fromYaml(const std::string& path);

    /// @p word lower-cased and in the table's words: "Fridge" is "refrigerator".
    [[nodiscard]] std::string canonical(const std::string& word) const;

    /// @p words and every other word for the same things: "shelf" brings "shelving unit".
    [[nodiscard]] std::vector<std::string> withSynonyms(const std::vector<std::string>& words) const;
};

/// A room's type and how sure the typing is.
struct RoomTyping
{
    std::string type;               ///< Empty when nothing in the room says anything.
    double      probability = 0.0;  ///< Confidence in `type`, 0 to 1.
};

/**
 * @brief Types a room.
 *
 * @param table   Likelihoods.
 * @param labels  Labels of the objects in the room; repeats count once.
 * @param length  Long side of the room's minimum-area rectangle, m.
 * @param width   Short side, m.
 * @return The most likely type and its probability; an empty type when the labels say nothing.
 */
RoomTyping classifyRoom(
    const RoomTypeTable& table, const std::vector<std::string>& labels, double length, double width);

/**
 * @brief Whether the objects' typing replaces a room's current one.
 *
 * An operator's type stands. A describer is asked only while the objects leave the type in doubt,
 * so its answer stands until they settle on another: at @p settled or more, and at least as sure
 * as the describer was.
 *
 * @param objects  The objects' typing, from classifyRoom.
 * @param current  The room's type and confidence now.
 * @param source   What typed it.
 * @param settled  The confidence from which the objects leave no doubt.
 */
bool objectsRetype(
    const RoomTyping& objects, const RoomTyping& current, TypeSource source, double settled);

/**
 * @brief What to call a room: its name, or its type while the name is still the "room C" it was
 * given; underscores read as spaces.
 */
std::string roomWord(const std::string& name, const std::string& type);

}  // namespace canopy

#endif  // CANOPY__ROOMS__ROOM_TYPING_HPP_
