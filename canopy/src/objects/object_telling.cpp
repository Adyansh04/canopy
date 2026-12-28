/**
 * @file object_telling.cpp
 * @brief What people say of where things are: places to look at, weaker than a look.
 */

#include <algorithm>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"
#include "canopy/objects/object_search.hpp"

namespace canopy
{
namespace
{

/// Things told of that are not on the map; the oldest goes first.
constexpr std::size_t kMaxTold = 100;

}  // namespace

bool ObjectMap::standsAt(const MappedObject& object, const ExpectedPlace& place) const
{
    if (takenForGone(object) || object.guess() != nullptr)
    {
        return false;
    }
    if (!place.room.empty())
    {
        return room_of_ && room_of_(object.box_centre).room == place.room;
    }
    return place.support != 0 ?
               object.support == place.support :
               (object.box_centre - place.box.centre).norm() <= params_.expectation.reach_m;
}

bool ObjectMap::tell(int id, ExpectedPlace place)
{
    MappedObject* object = find(id);
    if (object == nullptr || standsAt(*object, place))
    {
        return false;
    }
    record({ .stamp  = place.since,
             .id     = id,
             .kind   = ObjectEvent::Kind::kTold,
             .label  = object->label(),
             .at     = place.box.centre,
             .other  = 0,
             .detail = place.detail,
             .from   = std::nullopt,
             .source = kNoSource });
    // Said to be here now, it is not where it was said to be before.
    std::erase_if(object->expected, [](const ExpectedPlace& other) {
        return other.why == ExpectedPlace::Why::kTold;
    });
    object->existence.doubt(params_.expectation.doubted, place.since);
    expectAt(object->expected, std::move(place), params_.expectation);
    return true;
}

void ObjectMap::tell(const std::string& words, ExpectedPlace place)
{
    ++version_;
    auto known = std::ranges::find_if(told_, [&words](const ToldThing& thing) {
        return equalsIgnoringCase(thing.words, words);
    });
    if (known == told_.end())
    {
        known = told_.insert(told_.end(), { .words = words, .places = {} });
    }
    if (place.why == ExpectedPlace::Why::kTold)
    {
        std::erase_if(known->places, [](const ExpectedPlace& other) {
            return other.why == ExpectedPlace::Why::kTold;
        });
    }
    expectAt(known->places, std::move(place), params_.expectation);
    if (told_.size() > kMaxTold)
    {
        told_.erase(told_.begin());
    }
}

void ObjectMap::forgetTold(std::string_view words)
{
    ++version_;
    std::erase_if(told_, [words](const ToldThing& thing) {
        return equalsIgnoringCase(thing.words, words);
    });
}

void ObjectMap::restoreTold(std::vector<ToldThing> told)
{
    ++version_;
    told_ = std::move(told);
}

void ObjectMap::foundNoneIn(
    std::string_view room, std::span<const int> ids, std::string_view words, double since,
    double now)
{
    ++version_;
    const auto mark = [&](ExpectedPlace& place) {
        if (!place.room.empty() && place.room == room && place.since <= since)
        {
            place.last_empty = now;
        }
    };
    for (MappedObject& object : objects_)
    {
        if (std::ranges::find(ids, object.id) != ids.end())
        {
            std::ranges::for_each(object.expected, mark);
        }
    }
    for (ToldThing& thing : told_)
    {
        if (equalsIgnoringCase(thing.words, words))
        {
            std::ranges::for_each(thing.places, mark);
        }
    }
}

}  // namespace canopy
