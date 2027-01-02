/**
 * @file object_moves.cpp
 * @brief An object found somewhere new after it went missing from its old place keeps its id.
 */

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numbers>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/move_matching.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{
namespace
{

/// The least time in which an object can have been carried to its new place, between its last
/// sighting at the old one and the first at the new, as a share of the time the new one was known
/// before the old was found gone. Less likely: that it went later, and this is another.
constexpr double kCarriedShare = 0.2;

/// Two like things one look round shows, this many seconds apart or less, may be two: past that,
/// one may as well have been carried over while the robot looked elsewhere, s.
constexpr double kOneLookS = 20.0;

// What speaks for a new object being a missing one, in metres that a thing would sooner be moved
// (MovePair::worth).

/// That one of its kind is missing and one has turned up in the same open space, less the metres
/// between them, of which the last few no longer count.
constexpr double kSameSpaceWorth = 10.0;
constexpr double kFarthest       = 7.0;

/// The same in another room, for the only one of its kind, and for one of several, which says it
/// may be that one but never that it is.
constexpr double kOtherRoomWorth = 5.0;
constexpr double kOneOfManyWorth = 1.0;

/// A thing with less than this share of the missing one's sightings, all in one look round, is no
/// second one of its kind: a sliver past a door frame passes for a box across the room.
constexpr double kGlimpseShare = 0.25;

/// That it has turned up where the missing one is expected, less kExpectedWeight of the metres from
/// there: such a place is known to a hand's width, and two mugs on one table have one each.
constexpr double kExpectedWorth  = 13.0;
constexpr double kExpectedWeight = 8.0;

/// A box seen in part may be short of its true size by this much of it (as a logarithm), which
/// speaks for nothing. Twice as large or half beyond that costs kSizeWeight ln 2 on each side.
constexpr double kSizeSlack  = 0.3;
constexpr double kSizeWeight = 4.0;

/// Colours and looks as alike as two sightings of one thing are speak for nothing; less alike, they
/// cost this much, and more alike, they gain a little.
constexpr double kUsualColours = 0.8;
constexpr double kColourWeight = 12.0;
constexpr double kUsualLooks   = 0.9;
constexpr double kLooksWeight  = 25.0;
constexpr double kMostGain     = 1.0;

/// A box whose short side is more than this share of its long one says nothing about which side is
/// which after a move.
constexpr double kNearlySquare = 0.85;

/// The moves about the vertical that put the box @p from, and what stood on it, onto @p to and
/// @p lift m higher: its long side along the other's, either way round, or any quarter turn for one
/// that is nearly square. The least turn first.
std::vector<Eigen::Isometry3d> movesOnto(const Footprint& from, const Footprint& to, double lift)
{
    const auto along = [](const Footprint& box) {
        return box.yaw + (box.size.x() < box.size.y() ? 0.5 * std::numbers::pi : 0.0);
    };
    const auto square = [](const Footprint& box) {
        return box.size.minCoeff() > kNearlySquare * box.size.maxCoeff();
    };
    std::vector<double> turns;
    for (int quarter = 0; quarter < 4; quarter += square(from) || square(to) ? 1 : 2)
    {
        turns.push_back(std::remainder(
            along(to) - along(from) + (0.5 * std::numbers::pi * quarter),
            2.0 * std::numbers::pi));
    }
    std::ranges::sort(turns, {}, [](double turn) { return std::abs(turn); });
    std::vector<Eigen::Isometry3d> moves;
    moves.reserve(turns.size());
    for (const double turn : turns)
    {
        moves.emplace_back(
            Eigen::Translation3d(to.centre.x(), to.centre.y(), lift) *
            Eigen::AngleAxisd(turn, Eigen::Vector3d::UnitZ()) *
            Eigen::Translation3d(-from.centre.x(), -from.centre.y(), 0.0));
    }
    return moves;
}

}  // namespace

bool ObjectMap::alike(const MappedObject& a, const MappedObject& b) const
{
    return a.label() == b.label() || similarity(a.embedding, b.embedding) >= params_.kin_similarity;
}

std::optional<double>
ObjectMap::offExpected(const MappedObject& old, const MappedObject& fresh, bool gone) const
{
    std::optional<double> nearest;
    for (const ExpectedPlace& place : old.expected)
    {
        if (place.why == ExpectedPlace::Why::kStoodHere && !gone)
        {
            continue;
        }
        const bool   somewhere = !place.room.empty();
        const double off =
            somewhere ?
                params_.expectation.reach_m :
                (detail::nearestWithin(place.box, fresh.box_centre) - fresh.box_centre).norm();
        const bool there = somewhere ? room_of_ && room_of_(fresh.box_centre).room == place.room :
                                       off <= params_.expectation.reach_m;
        if (there && (!nearest || off < *nearest))
        {
            nearest = off;
        }
    }
    return nearest;
}

double ObjectMap::moveWorth(const MappedObject& old, const MappedObject& fresh) const
{
    if (old.id == fresh.id || fresh.first_seen < old.last_seen || !alike(old, fresh) ||
        told_apart_.contains({ std::min(old.id, fresh.id), std::max(old.id, fresh.id) }))
    {
        return 0.0;
    }
    // Found moments after the old one was last seen, and long before that was found gone, it is
    // another of its kind: one carried over would have gone in just those moments.
    const double absent  = old.existence.lastAbsent();
    const bool   another = fresh.first_seen - old.last_seen <
                         std::min(kOneLookS, kCarriedShare * (absent - fresh.first_seen));
    // Never one an operator or a clean-up removed.
    const bool gone =
        takenForGone(old) && old.removed_by.empty() && !another && !awaitsItsSupport(old);
    double worth = 0.0;
    if (const std::optional<double> off = offExpected(old, fresh, gone))
    {
        // Expected here, it is this one whatever the room and however long it has been.
        worth = kExpectedWorth - (kExpectedWeight * *off);
    }
    else if (!gone || std::abs(fresh.first_seen - absent) > params_.relink_s)
    {
        // Else counted from the look that found its place empty, not from its last sighting: a
        // world resumed hours later still links what was moved while the robot was away.
        return 0.0;
    }
    else if (!room_of_ || room_of_(old.box_centre).space == room_of_(fresh.box_centre).space)
    {
        worth = kSameSpaceWorth - std::min((old.box_centre - fresh.box_centre).norm(), kFarthest);
    }
    else
    {
        const auto glimpsed = [&](const MappedObject& other) {
            return other.last_seen - other.first_seen < kOneLookS &&
                   other.observations < kGlimpseShare * old.observations;
        };
        const bool lone = std::ranges::none_of(objects_, [&](const MappedObject& other) {
            return other.id != old.id && other.id != fresh.id && other.removed_by.empty() &&
                   confirmed(other) && !glimpsed(other) && alike(other, fresh);
        });
        worth           = lone ? kOtherRoomWorth : kOneOfManyWorth;
    }
    if (worth <= 0.0)
    {
        return 0.0;
    }
    const auto unlike = [](double a, double b) {
        return std::max(0.0, std::abs(std::log(a / b)) - kSizeSlack);
    };
    double sizes = unlike(old.box_size.maxCoeff(), fresh.box_size.maxCoeff()) +
                   unlike(old.box_size.minCoeff(), fresh.box_size.minCoeff());
    if (old.top_seen && fresh.top_seen)
    {
        sizes += unlike(old.height(), fresh.height());
    }
    worth -= kSizeWeight * sizes;
    if (old.colour && fresh.colour)
    {
        const double likeness = colourLikeness(*old.colour, *fresh.colour);
        worth += std::min(kMostGain, kColourWeight * (likeness - kUsualColours));
    }
    double looks = -1.0;
    for (const Embedding& a : old.views)
    {
        for (const Embedding& b : fresh.views)
        {
            looks = std::max(looks, similarity(a, b));
        }
    }
    if (looks > -1.0)
    {
        worth += std::min(kMostGain, kLooksWeight * (looks - kUsualLooks));
    }
    return std::max(worth, 0.0);
}

bool ObjectMap::awaitsItsLikes(const MappedObject& fresh) const
{
    const auto space_of = [this](const MappedObject& object) {
        return room_of_ ? room_of_(object.box_centre).space : 0;
    };
    return std::ranges::any_of(objects_, [&](const MappedObject& other) {
        return other.id != fresh.id && other.state == ObjectState::kActive && confirmed(other) &&
               !takenForGone(other) && other.guess() == nullptr &&
               other.last_seen < fresh.first_seen && alike(other, fresh) &&
               space_of(other) == space_of(fresh);
    });
}

bool ObjectMap::handled(int id) const
{
    return std::ranges::any_of(events_, [id](const ObjectEvent& event) {
        return event.id == id && event.kind == ObjectEvent::Kind::kPicked;
    });
}

bool ObjectMap::takenForGone(const MappedObject& object) const
{
    // One look can see past what is there, a small object's top or an edge a pose error away;
    // a belief already low needs no second look.
    return object.state != ObjectState::kActive ||
           object.existence.missesSinceDetected() >= params_.relink_misses;
}

bool ObjectMap::awaitsItsSupport(const MappedObject& object) const
{
    const MappedObject* under = object.support != 0 ? find(object.support) : nullptr;
    return under != nullptr && under->state == ObjectState::kActive &&
           under->existence.missedSinceDetected();
}

void ObjectMap::rememberPlace(MappedObject& object) const
{
    const ExpectedPlace* guess = object.guess();
    if (guess != nullptr && guess->why == ExpectedPlace::Why::kPutDown)
    {
        return;
    }
    expectAt(
        object.expected,
        { .why     = ExpectedPlace::Why::kStoodHere,
          .support = object.support,
          .box     = object.box(),
          .z_min   = object.z_min,
          .z_max   = object.z_max,
          .room    = {},
          .since   = object.last_seen,
          .detail  = {} },
        params_.expectation);
}

std::vector<int> ObjectMap::standingOn(const MappedObject& support, double elsewhere_s)
{
    std::vector<int> standing;
    if (!isSupport(support.label()))
    {
        return standing;
    }
    const auto may_have = [&](const MappedObject& object) {
        const ExistenceBelief& belief = object.existence;
        const bool             taken  = belief.missedSinceDetected() &&
                           belief.firstAbsent() <= support.existence.lastDetected();
        return object.id != support.id && confirmed(object) && object.removed_by.empty() &&
               !taken && belief.lastDetected() < elsewhere_s;
    };
    for (const MappedObject& object : objects_)
    {
        if (may_have(object) && restsOn(object.box(), bottomOf(object), support))
        {
            standing.push_back(object.id);
        }
    }
    // And what stands on those, such as a cup on a small shelf on the table.
    for (std::size_t next = 0; next < standing.size(); ++next)
    {
        for (const MappedObject& object : objects_)
        {
            if (object.support == standing[next] && may_have(object) &&
                std::ranges::find(standing, object.id) == standing.end())
            {
                standing.push_back(object.id);
            }
        }
    }
    return standing;
}

void ObjectMap::carryAlong(
    const MappedObject& support, const Footprint& was, double was_top, std::span<const int> riders,
    double now)
{
    const double reach = params_.expectation.reach_m;
    // Of the ways round its box may have been put down, the one that brings what stood on it
    // nearest to where the like has been seen since.
    const auto agreement = [&](const Eigen::Isometry3d& move) {
        double agreed = 0.0;
        for (const int id : riders)
        {
            const MappedObject&   rider   = *std::as_const(*this).find(id);
            const Eigen::Vector3d at      = move * rider.centroid;
            double                nearest = reach;
            for (const MappedObject& seen : objects_)
            {
                if (seen.first_seen > rider.last_seen && seen.state != ObjectState::kRemoved &&
                    (seen.label() == rider.label() ||
                     similarity(seen.embedding, rider.embedding) >= params_.kin_similarity))
                {
                    nearest = std::min(nearest, (seen.centroid - at).norm());
                }
            }
            agreed += 1.0 - (nearest / reach);
        }
        return agreed;
    };
    const auto               moves       = movesOnto(was, support.box(), support.top - was_top);
    const Eigen::Isometry3d& move        = *std::ranges::max_element(moves, {}, agreement);
    const auto               take_places = [&](MappedObject& object) {
        for (ExpectedPlace& place : object.expected)
        {
            if (place.support != support.id || place.isGuess())
            {
                continue;
            }
            const Eigen::Vector3d centre(place.box.centre.x(), place.box.centre.y(), 0.0);
            place.box.centre = (move * centre).head<2>();
            place.box.yaw += std::atan2(move.linear()(1, 0), move.linear()(0, 0));
            place.z_min += support.top - was_top;
            place.z_max += support.top - was_top;
        }
    };
    std::ranges::for_each(objects_, take_places);
    std::ranges::for_each(held_, take_places, &HeldObject::object);
    for (const int id : riders)
    {
        MappedObject&         rider = *find(id);
        const Eigen::Vector2d stood = rider.box_centre;
        relocate(rider, move);
        rider.state = ObjectState::kActive;
        // The looks that found its old place empty saw the move, not the object gone.
        const double seen = rider.existence.lastDetected();
        rider.existence   = ExistenceBelief::restored(
            rider.existence.prior(),
            { .probability   = params_.expectation.belief,
                .updated       = now,
                .last_detected = seen,
                .last_absent   = seen - 1.0 });
        expectAt(
            rider.expected,
            { .why        = ExpectedPlace::Why::kRodeAlong,
              .support    = support.id,
              .box        = rider.box(),
              .z_min      = rider.z_min,
              .z_max      = rider.z_max,
              .support_at = support.box_centre,
              .room       = {},
              .since      = now,
              .detail     = {} },
            params_.expectation);
        record({ .stamp  = now,
                 .id     = id,
                 .kind   = ObjectEvent::Kind::kRodeAlong,
                 .label  = rider.label(),
                 .at     = rider.box_centre,
                 .other  = support.id,
                 .detail = {},
                 .from   = stood,
                 .source = support.touched_by });
        noted_[id] = Noted{ rider.state, rider.box() };
    }
}

void ObjectMap::followSupports()
{
    for (MappedObject& object : objects_)
    {
        const auto place =
            std::ranges::find(object.expected, ExpectedPlace::Why::kRodeAlong, &ExpectedPlace::why);
        const MappedObject* under = place == object.expected.end() || !place->support_at ?
                                        nullptr :
                                        std::as_const(*this).find(place->support);
        if (under == nullptr || under->state != ObjectState::kActive)
        {
            continue;
        }
        const Eigen::Vector2d step = under->box_centre - *place->support_at;
        if (step.norm() < params_.voxel || step.norm() > params_.expectation.reach_m)
        {
            continue;  // Farther, it has been moved again, which linkMove() deals with.
        }
        relocate(object, Eigen::Isometry3d(Eigen::Translation3d(step.x(), step.y(), 0.0)));
        place->box        = object.box();
        place->support_at = under->box_centre;
        if (const auto noted = noted_.find(object.id); noted != noted_.end())
        {
            noted->second.box = object.box();
        }
    }
}

bool ObjectMap::awaited(const MappedObject& glimpse) const
{
    return glimpse.still_seen && std::ranges::any_of(objects_, [&](const MappedObject& old) {
               const ExpectedPlace* guess = old.guess();
               return guess != nullptr && old.last_seen <= glimpse.first_seen &&
                      alike(old, glimpse) &&
                      (old.box_centre - glimpse.box_centre).norm() <= params_.expectation.reach_m;
           });
}

void ObjectMap::inheritNeighbours(int from, int to)
{
    for (auto entry = apart_.begin(); entry != apart_.end();)
    {
        const auto [pair, frames] = *entry;
        if (pair.first != from && pair.second != from)
        {
            ++entry;
            continue;
        }
        entry           = apart_.erase(entry);
        const int other = pair.first == from ? pair.second : pair.first;
        if (other != to)
        {
            int& known = apart_[{ std::min(to, other), std::max(to, other) }];
            known      = std::max(known, frames);
        }
    }
    inheritOpenings(from, to);
}

void ObjectMap::inheritOpenings(int from, int to)
{
    std::set<std::pair<int, int>> open_between;
    for (auto [first, second] : open_between_)
    {
        first  = first == from ? to : first;
        second = second == from ? to : second;
        if (first != second)
        {
            open_between.insert(std::minmax(first, second));
        }
    }
    open_between_ = std::move(open_between);
}

std::vector<std::pair<int, int>> ObjectMap::linkMoves(double now)
{
    std::vector<std::pair<int, int>> linked;
    // Tables and shelves first: where one went says where what stood on it is, which counts in the
    // next weighing.
    for (const bool supports : { true, false })
    {
        for (auto moves = settledMoves(supports, now); !moves.empty();
             moves      = settledMoves(supports, now))
        {
            for (const auto& [gone, fresh] : moves)
            {
                // One told to be elsewhere may be both, and gone with an earlier link.
                if (find(gone) == nullptr || find(fresh) == nullptr)
                {
                    continue;
                }
                linkMove(gone, fresh, now);
                linked.emplace_back(fresh, gone);
            }
        }
    }
    return linked;
}

std::vector<std::pair<int, int>> ObjectMap::settledMoves(bool supports, double now)
{
    // Missing: found gone from its place, or known to be elsewhere without a look.
    std::vector<const MappedObject*> gone;
    for (const MappedObject& object : objects_)
    {
        const bool elsewhere = std::ranges::any_of(object.expected, [](const ExpectedPlace& place) {
            return place.why != ExpectedPlace::Why::kStoodHere;
        });
        if ((elsewhere || (takenForGone(object) && object.removed_by.empty())) &&
            confirmed(object) && isSupport(object.label()) == supports)
        {
            gone.push_back(&object);
        }
    }
    // One found while the other was out of sight, in either order: seen at its new place first, it
    // is linked once the old place is seen empty. What a robot has had in its hand keeps the id its
    // task knows it by.
    std::vector<MappedObject*> found;
    std::vector<MovePair>      pairs;
    for (MappedObject& object : objects_)
    {
        if (isSupport(object.label()) != supports)
        {
            continue;
        }
        object.may_be.clear();
        // One sighting is enough of what is expected right there.
        if (gone.empty() || object.state != ObjectState::kActive || object.guess() != nullptr ||
            object.existence.missedSinceDetected() || !(confirmed(object) || awaited(object)))
        {
            continue;
        }
        const std::size_t before = pairs.size();
        for (std::size_t old = 0; old < gone.size(); ++old)
        {
            if (const double worth = moveWorth(*gone[old], object); worth > 0.0)
            {
                pairs.push_back({ .gone = old, .found = found.size(), .worth = worth });
            }
        }
        if (pairs.size() > before && handled(object.id))
        {
            pairs.resize(before);
        }
        if (pairs.size() > before)
        {
            found.push_back(&object);
        }
    }
    std::vector<std::pair<int, int>> settled;
    const std::vector<MoveVerdict>   verdicts =
        weighMoves(gone.size(), found.size(), pairs, params_.move_margin_m);
    for (std::size_t one = 0; one < found.size(); ++one)
    {
        MappedObject&      fresh   = *found[one];
        const MoveVerdict& verdict = verdicts[one];
        const bool         expected =
            verdict.is && offExpected(*gone[*verdict.is], fresh, false).has_value();
        if (verdict.is &&
            (expected || now - fresh.first_seen > params_.move_settle_s || !awaitsItsLikes(fresh)))
        {
            settled.emplace_back(gone[*verdict.is]->id, fresh.id);
            continue;
        }
        const std::vector<std::size_t> doubt =
            verdict.is ? std::vector{ *verdict.is } : verdict.may_be;
        for (const std::size_t old : doubt)
        {
            fresh.may_be.push_back(gone[old]->id);
        }
    }
    return settled;
}

void ObjectMap::linkMove(int gone, int moved, double now)
{
    MappedObject&   old     = *find(gone);
    MappedObject&   fresh   = *find(moved);
    const Footprint was     = old.box();
    const double    was_top = old.top;
    const bool      stood   = detail::footprintsMeet(was, fresh.box(), 0.0);
    // Found where it was expected, it has not moved since.
    const bool as_expected = old.guess() != nullptr &&
                             (was.centre - fresh.box_centre).norm() <= params_.expectation.reach_m;
    const std::vector<int> riders = stood ? std::vector<int>{} : standingOn(old, fresh.first_seen);
    if (!stood && !as_expected)
    {
        rememberPlace(old);
    }
    settlePlaces(old.expected, fresh.last_seen);
    // Where an operator drew its box is where it stood.
    old.box_pinned = old.box_pinned && stood;
    // The sighting at its new place shows the move, also when a look at the old place in this step
    // is what took the old object for gone.
    const SourceId by = fresh.touched_by != kNoSource ? fresh.touched_by :
                        fresh.seen_by != kNoSource    ? fresh.seen_by :
                                                        old.touched_by;
    // The id stays; where it is, what it looks like and the belief are the new sighting's.
    old.voxels          = std::move(fresh.voxels);
    old.sighting_stamps = std::move(fresh.sighting_stamps);
    old.observations += fresh.observations;
    for (const auto& [label, weight] : fresh.votes)
    {
        old.votes[label] += weight;
    }
    if (!fresh.embedding.empty())
    {
        old.embedding       = std::move(fresh.embedding);
        old.embedding_count = fresh.embedding_count;
        old.views           = std::move(fresh.views);
    }
    old.colour          = fresh.colour ? fresh.colour : old.colour;
    old.last_seen       = fresh.last_seen;
    old.seen_by         = fresh.seen_by;
    old.seen_from       = fresh.seen_from;
    old.top_seen        = fresh.top_seen;
    old.whole           = fresh.whole;
    old.best_view_score = fresh.best_view_score;
    old.existence       = fresh.existence;
    old.sources |= fresh.sources;
    old.touched_by = by;
    old.state      = ObjectState::kActive;
    refreshShape(old);
    old.words.clear();
    const auto noted   = noted_.find(gone);
    const bool missing = noted != noted_.end() && noted->second.state != ObjectState::kActive;
    if (!as_expected && (!stood || missing))
    {
        record({ .stamp  = now,
                 .id     = gone,
                 .kind   = stood ? ObjectEvent::Kind::kSeenAgain : ObjectEvent::Kind::kMoved,
                 .label  = old.label(),
                 .at     = old.box_centre,
                 .other  = 0,
                 .detail = {},
                 .from   = stood ? std::nullopt : std::optional(was.centre),
                 .source = by });
    }
    noted_[gone] = Noted{ ObjectState::kActive, old.box() };
    // Already in the history under its own id, that story goes on under the old one.
    if (noted_.erase(moved) > 0)
    {
        record({ .stamp  = now,
                 .id     = moved,
                 .kind   = ObjectEvent::Kind::kMerged,
                 .label  = old.label(),
                 .at     = old.box_centre,
                 .other  = gone,
                 .detail = "moved here from elsewhere",
                 .from   = std::nullopt,
                 .source = by });
    }
    inheritNeighbours(moved, gone);
    if (!stood)
    {
        carryAlong(old, was, was_top, riders, now);
    }
    std::erase_if(objects_, [moved](const MappedObject& object) { return object.id == moved; });
}

}  // namespace canopy
