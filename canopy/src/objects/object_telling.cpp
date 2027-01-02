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

bool ObjectMap::confirm(int id, bool there, const std::string& by, double now)
{
    MappedObject* object = find(id);
    if (object == nullptr)
    {
        return false;
    }
    ExistenceBelief::State belief = object->existence.state();
    belief.updated                = now;
    if (there)
    {
        belief.probability =
            std::max(object->existence.probability(now), params_.expectation.belief);
        belief.last_detected = std::max(belief.last_detected, now);
        object->state        = ObjectState::kActive;
        object->removed_by.clear();
        object->look = {};
    }
    else
    {
        belief.probability =
            std::min(object->existence.probability(now), params_.expectation.doubted);
        belief.last_absent = std::max(belief.last_absent, now);
    }
    object->existence = ExistenceBelief::restored(object->existence.prior(), belief);
    settle(*object, now);
    std::erase_if(object->expected, [](const ExpectedPlace& place) {
        return place.why == ExpectedPlace::Why::kTold;
    });
    noteWord(*object, there ? ObjectEvent::Kind::kTold : ObjectEvent::Kind::kMissing, by, now);
    return true;
}

bool ObjectMap::dismiss(int id, const std::string& by, double now)
{
    MappedObject* object = find(id);
    if (object == nullptr)
    {
        return false;
    }
    object->state      = ObjectState::kRemoved;
    object->removed_by = by.empty() ? "told: no such thing" : "told: no such thing, by " + by;
    noteWord(*object, ObjectEvent::Kind::kRemoved, object->removed_by, now);
    relateSupports();
    return true;
}

int ObjectMap::partMove(int id, const std::string& by, double now)
{
    const MappedObject*  moved = std::as_const(*this).find(id);
    const ExpectedPlace* stood = moved != nullptr ? moved->cameFrom() : nullptr;
    if (stood == nullptr)
    {
        return 0;
    }
    const std::ptrdiff_t place = stood - moved->expected.data();
    MappedObject         found = *moved;
    found.id                   = next_id_++;
    found.first_seen =
        found.sighting_stamps.empty() ? found.last_seen : found.sighting_stamps.front();
    found.expected.clear();
    found.may_be.clear();
    objects_.push_back(std::move(found));

    MappedObject&       old    = *find(id);
    const ExpectedPlace before = std::move(old.expected[static_cast<std::size_t>(place)]);
    old.expected.erase(old.expected.begin() + place);
    relocate(
        old,
        Eigen::Translation3d(before.box.centre.x(), before.box.centre.y(), before.z_min - old.z_min) *
            Eigen::AngleAxisd(before.box.yaw - old.box_yaw, Eigen::Vector3d::UnitZ()) *
            Eigen::Translation3d(-old.box_centre.x(), -old.box_centre.y(), 0.0));
    old.last_seen = before.since;
    old.existence = ExistenceBelief::restored(
        old.existence.prior(),
        { .probability   = params_.expectation.doubted,
          .updated       = now,
          .last_detected = before.since,
          .last_absent   = now,
          .first_absent  = now });
    settle(old, now);
    told_apart_.emplace(std::min(id, objects_.back().id), std::max(id, objects_.back().id));
    noteWord(old, ObjectEvent::Kind::kMissing, by, now);
    noteWord(objects_.back(), ObjectEvent::Kind::kAppeared, by, now);
    relateSupports();
    return objects_.back().id;
}

bool ObjectMap::joinMove(int id, int known, const std::string& by, double now)
{
    MappedObject* old = find(known);
    if (id == known || old == nullptr || find(id) == nullptr)
    {
        return false;
    }
    told_apart_.erase({ std::min(id, known), std::max(id, known) });
    old->removed_by.clear();
    old->look = {};
    linkMove(known, id, now);
    noteWord(*find(known), ObjectEvent::Kind::kTold, by, now);
    relateSupports();
    return true;
}

void ObjectMap::noteWord(
    const MappedObject& object, ObjectEvent::Kind kind, const std::string& detail, double now)
{
    record({ .stamp  = now,
             .id     = object.id,
             .kind   = kind,
             .label  = object.label(),
             .at     = object.box_centre,
             .other  = 0,
             .detail = detail,
             .from   = std::nullopt,
             .source = kNoSource });
    noted_[object.id] = Noted{ object.state, object.box() };
}

void ObjectMap::restoreToldApart(std::set<std::pair<int, int>> pairs)
{
    ++version_;
    told_apart_ = std::move(pairs);
}

void ObjectMap::forgetTold(std::string_view words, double since)
{
    ++version_;
    for (ToldThing& thing : told_)
    {
        if (equalsIgnoringCase(thing.words, words))
        {
            std::erase_if(thing.places, [since](const ExpectedPlace& place) {
                return place.why != ExpectedPlace::Why::kTold || place.since <= since;
            });
        }
    }
    std::erase_if(told_, [](const ToldThing& thing) { return thing.places.empty(); });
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
