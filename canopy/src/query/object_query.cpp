/**
 * @file object_query.cpp
 * @brief Filters, then scoring: the one path find_objects answers by.
 */

#include "canopy/query/object_query.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace canopy
{
namespace
{

/// Whether @p point lies inside @p object's footprint, its oriented box on the floor.
bool overFootprint(const MappedObject& object, const Eigen::Vector2d& point)
{
    const Eigen::Vector2d offset = point - object.box_centre;
    const double          c      = std::cos(object.box_yaw);
    const double          s      = std::sin(object.box_yaw);
    const double          along  = (c * offset.x()) + (s * offset.y());
    const double          across = (-s * offset.x()) + (c * offset.y());
    return std::abs(along) <= 0.5 * object.box_size.x() &&
           std::abs(across) <= 0.5 * object.box_size.y();
}

}  // namespace

std::optional<Relation> relationNamed(std::string_view word)
{
    if (word.empty())
    {
        return Relation::kNone;
    }
    if (equalsIgnoringCase(word, "on"))
    {
        return Relation::kOn;
    }
    if (equalsIgnoringCase(word, "in"))
    {
        return Relation::kIn;
    }
    if (equalsIgnoringCase(word, "under"))
    {
        return Relation::kUnder;
    }
    return std::nullopt;
}

std::string thingAsked(std::string_view query, std::string_view relation, const MappedObject& other)
{
    const auto names_other = [&other](std::string_view said) {
        const std::vector<std::string> names =
            wordsOf(objectId(other.id) + " " + other.label() + " " + other.name + " the");
        return std::ranges::all_of(wordsOf(said), [&names](const std::string& word) {
            return std::ranges::find(names, word) != names.end();
        });
    };
    for (std::size_t begin = 0; begin < query.size();)
    {
        const std::size_t end = std::min(query.find(' ', begin), query.size());
        if (equalsIgnoringCase(query.substr(begin, end - begin), relation) &&
            names_other(query.substr(end)))
        {
            std::string thing(query.substr(0, begin));
            thing.erase(thing.find_last_not_of(' ') + 1);
            return thing;
        }
        begin = end + 1;
    }
    return std::string(query);
}

bool relates(const MappedObject& object, Relation relation, const MappedObject& other)
{
    switch (relation)
    {
        case Relation::kNone:
            return true;
        case Relation::kOn:
            return object.support == other.id;
        case Relation::kIn:
        {
            const Eigen::Vector2d centre = object.box_centre;
            const double          middle = 0.5 * (object.z_min + object.z_max);
            return object.id != other.id && overFootprint(other, centre) && middle >= other.z_min &&
                   middle <= other.z_max;
        }
        case Relation::kUnder:
            // Below the other's top surface, within its footprint, and not resting on it.
            return object.id != other.id && object.support != other.id &&
                   overFootprint(other, object.box_centre) && object.z_max <= other.top;
    }
    return false;
}

std::vector<SearchMatch> runQuery(
    const WorldSnapshot& world, const ObjectQuery& query, const RoomTypeTable& types,
    const SearchParams& params)
{
    const MappedObject* other = nullptr;
    if (query.relation != Relation::kNone)
    {
        for (const auto& object : world.objects)
        {
            if (object->id == query.relation_object)
            {
                other = object.get();
                break;
            }
        }
        if (other == nullptr)
        {
            return {};  // Related to nothing known: nothing can stand to it.
        }
    }
    // One struck off after looks is of interest only by its name, for the places it may be at.
    std::optional<bool> by_name;  // Read off the words once a gone object asks.
    const auto          listed = [&](const MappedObject& object) {
        if (world.shown(object))
        {
            return true;
        }
        if (!query.include_stale || !world.confirmed(object) || !object.removed_by.empty() ||
            object.expected.empty())
        {
            return false;
        }
        if (!by_name)
        {
            by_name = !namesNothing(query.text, params.everything_words);
        }
        return *by_name;
    };
    const double                     near_squared = query.near_radius_m * query.near_radius_m;
    std::vector<const MappedObject*> candidates;
    candidates.reserve(world.objects.size());
    for (const auto& held : world.objects)
    {
        const MappedObject& object = *held;
        // The cheapest first, and what leaves the fewest.
        if ((other != nullptr && !relates(object, query.relation, *other)) || !listed(object) ||
            object.last_seen < query.seen_after_s ||
            (!query.include_stale && object.state == ObjectState::kStale) ||
            (query.near && (object.box_centre - *query.near).squaredNorm() > near_squared) ||
            object.existence.probability(query.now_s) < query.min_existence ||
            (query.room != nullptr &&
             world.roomAt(object.box_centre.x(), object.box_centre.y()) != query.room))
        {
            continue;
        }
        candidates.push_back(&object);
    }
    std::vector<SearchMatch> matches =
        searchObjects(candidates, query.text, query.embedding, types, params);
    for (SearchMatch& match : matches)
    {
        // What is not where it was is a lesser answer than what is.
        const ObjectState state = match.object->state;
        match.score *= state == ObjectState::kActive ? 1.0 :
                       state == ObjectState::kStale  ? 0.5 :
                                                       0.25;
    }
    bestFirst(matches);
    return matches;
}

}  // namespace canopy
