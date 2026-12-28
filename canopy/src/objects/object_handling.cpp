/**
 * @file object_handling.cpp
 * @brief Objects in robots' hands: taken off the map, carried, and put down under the same id.
 */

#include <algorithm>
#include <cmath>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{
namespace
{

/// The size an object nobody has mapped is given until a camera sees it, m.
constexpr double kUnknownSize = 0.08;

}  // namespace

bool ObjectMap::knows(int id) const
{
    return find(id) != nullptr || std::ranges::any_of(held_, [id](const HeldObject& held) {
               return held.object.id == id;
           });
}

int ObjectMap::pickUp(const Grasp& grasp)
{
    const auto had = std::ranges::find(held_, grasp.hand, &HeldObject::hand);
    if (had != held_.end() && had->object.id != grasp.id)
    {
        lose(grasp.hand, grasp.stamp);
    }
    ++version_;
    const auto handed_over =
        std::ranges::find(held_, grasp.id, [](const HeldObject& held) { return held.object.id; });
    if (handed_over != held_.end())
    {
        handed_over->hand           = grasp.hand;
        handed_over->object.held_by = grasp.robot;
        carry(grasp.hand, grasp.at);
        return grasp.id;
    }
    const auto    known = std::ranges::find(objects_, grasp.id, &MappedObject::id);
    HeldObject    held{ .object   = {},
                        .hand     = grasp.hand,
                        .at       = grasp.at,
                        .from     = grasp.at.head<2>(),
                        .picked_s = grasp.stamp,
                        .in_frame = grasp.at };
    MappedObject& object = held.object;
    if (grasp.id != 0 && known != objects_.end())
    {
        object    = std::move(*known);
        held.from = object.box_centre;
        objects_.erase(known);
        rememberPlace(object, grasp.stamp);
        settlePlaces(object.expected, grasp.stamp);
    }
    else
    {
        object.id         = next_id_++;
        object.first_seen = grasp.stamp;
        // A cube of voxels where the hand is: its shape comes with the first sighting.
        const int reach = static_cast<int>(std::ceil(0.5 * kUnknownSize / params_.voxel));
        for (int x = -reach; x < reach; ++x)
        {
            for (int y = -reach; y < reach; ++y)
            {
                for (int z = -reach; z < reach; ++z)
                {
                    object.voxels.push_back(keyOf(
                        grasp.at + (params_.voxel * Eigen::Vector3d(x + 0.5, y + 0.5, z + 0.5))));
                }
            }
        }
        std::ranges::sort(object.voxels);
        refreshShape(object);
    }
    // What the task calls it counts nearly as much as its label: a detector asked for those words
    // then finds the same object.
    float most = 0.0F;
    for (const auto& [label, weight] : object.votes)
    {
        most = std::max(most, weight);
    }
    if (!grasp.words.empty())
    {
        object.votes.try_emplace(grasp.words, most > 0.0F ? 0.9F * most : 1.0F);
    }
    // A hand around it is proof enough that it is an object.
    object.observations = std::max(object.observations, params_.min_observations);
    object.still_seen   = true;
    object.last_seen    = grasp.stamp;
    object.state        = ObjectState::kActive;
    object.support      = 0;
    object.words        = grasp.words;
    object.held_by      = grasp.robot;
    record({ .stamp  = grasp.stamp,
             .id     = object.id,
             .kind   = ObjectEvent::Kind::kPicked,
             .label  = object.label(),
             .at     = held.from,
             .other  = 0,
             .detail = grasp.robot,
             .from   = std::nullopt,
             .source = kNoSource });
    const int id = object.id;
    held_.push_back(std::move(held));
    carry(grasp.hand, grasp.at);
    relateSupports();
    return id;
}

void ObjectMap::carry(std::string_view hand, const Eigen::Vector3d& at)
{
    const auto held = std::ranges::find(held_, hand, &HeldObject::hand);
    if (held == held_.end())
    {
        return;
    }
    held->at       = at;
    held->in_frame = at;
    // A hand sways where the robot stands; only a real move is worth a new snapshot.
    const Eigen::Vector2d to   = at.head<2>();
    const double          half = 0.5 * held->object.height();
    if ((to - held->object.box_centre).norm() < params_.voxel &&
        std::abs(at.z() - held->object.z_min - half) < params_.voxel)
    {
        return;
    }
    ++version_;
    held->object.box_centre = to;
    held->object.centroid   = at;
    held->object.z_min      = at.z() - half;
    held->object.z_max      = at.z() + half;
    held->object.top        = held->object.z_max;
}

void ObjectMap::setHandInFrame(std::string_view hand, const Eigen::Vector3d& at)
{
    const auto held = std::ranges::find(held_, hand, &HeldObject::hand);
    if (held != held_.end())
    {
        held->in_frame = at;
    }
}

std::optional<Eigen::Vector3d> ObjectMap::topUnder(const Eigen::Vector3d& hand) const
{
    // Fingers around a low object are level with it, and a top may be mapped a voxel or two high:
    // not above the hand all the same. A palm behind an object is beside the table it stands on.
    const double                   highest = hand.z() + (2.0 * params_.voxel);
    std::optional<Eigen::Vector3d> top;
    for (const MappedObject& under : objects_)
    {
        if (under.state == ObjectState::kRemoved || !isSupport(under.label()) ||
            under.top > highest || (top && under.top <= top->z()))
        {
            continue;
        }
        const Eigen::Vector2d on = detail::nearestWithin(under.box(), hand.head<2>());
        if ((on - hand.head<2>()).norm() <= 0.5 * params_.held_reach_m)
        {
            top = Eigen::Vector3d(on.x(), on.y(), under.top);
        }
    }
    return top;
}

std::optional<MappedObject>
ObjectMap::release(std::string_view hand, bool placed, Eigen::Vector2d& from)
{
    const auto held = std::ranges::find(held_, hand, &HeldObject::hand);
    if (held == held_.end())
    {
        return std::nullopt;
    }
    ++version_;
    MappedObject          object = std::move(held->object);
    const Eigen::Vector3d at     = held->at;
    from                         = held->from;
    held_.erase(held);
    // Its bottom's middle. Put down high above the floor where the map has no top, it stands on
    // something nobody has mapped, such as the far half of a table seen from low in front of it.
    const double    reach  = params_.held_reach_m + object.height();
    const double    ground = placed && at.z() > reach ? at.z() - (0.5 * object.height()) : 0.0;
    Eigen::Vector3d place  = topUnder(at).value_or(Eigen::Vector3d(at.x(), at.y(), ground));
    // Its voxels are still where it was picked, as is a box an operator drew there.
    object.box_pinned = false;
    refreshShape(object);
    relocate(
        object,
        Eigen::Isometry3d(Eigen::Translation3d(
            place.x() - object.box_centre.x(),
            place.y() - object.box_centre.y(),
            place.z() - object.z_min)));
    return object;
}

int ObjectMap::putDown(std::string_view hand, double stamp)
{
    Eigen::Vector2d from   = Eigen::Vector2d::Zero();
    auto            object = release(hand, true, from);
    if (!object)
    {
        return 0;
    }
    const std::string robot = std::exchange(object->held_by, {});
    expectAt(
        object->expected,
        { .why    = ExpectedPlace::Why::kPutDown,
          .box    = object->box(),
          .z_min  = object->z_min,
          .z_max  = object->z_max,
          .room   = {},
          .since  = stamp,
          .detail = robot },
        params_.expectation);
    object->last_seen = stamp;
    object->state     = ObjectState::kActive;
    object->existence = ExistenceBelief::restored(
        params_.existence.priorFor(object->label()),
        { .probability   = params_.expectation.belief,
          .updated       = stamp,
          .last_detected = stamp,
          .last_absent   = stamp - 1.0 });
    record({ .stamp  = stamp,
             .id     = object->id,
             .kind   = ObjectEvent::Kind::kPlaced,
             .label  = object->label(),
             .at     = object->box_centre,
             .other  = 0,
             .detail = robot,
             .from   = from,
             .source = kNoSource });
    noted_[object->id] = Noted{ object->state, object->box() };
    const int id       = object->id;
    // What already stands there is another, however close: this one has only now been brought.
    const double there = params_.expectation.reach_m + neighbourGap();
    for (const MappedObject& other : objects_)
    {
        if (other.state != ObjectState::kRemoved &&
            detail::footprintsMeet(object->box(), other.box(), there))
        {
            apart_[{ std::min(id, other.id), std::max(id, other.id) }] = kMostFrames;
        }
    }
    objects_.push_back(std::move(*object));
    relateSupports();
    return id;
}

int ObjectMap::lose(std::string_view hand, double stamp)
{
    Eigen::Vector2d from   = Eigen::Vector2d::Zero();
    auto            object = release(hand, false, from);
    if (!object)
    {
        return 0;
    }
    object->held_by.clear();
    object->words.clear();
    object->existence = ExistenceBelief::restored(
        params_.existence.priorFor(object->label()),
        { .probability   = 0.5 * (params_.existence.stale_below + params_.existence.remove_below),
          .updated       = stamp,
          .last_detected = stamp - 1.0,
          .last_absent   = stamp });
    settle(*object, stamp);
    noted_[object->id] = Noted{ ObjectState::kActive, object->box() };
    note(*object, stamp);
    const int id = object->id;
    objects_.push_back(std::move(*object));
    relateSupports();
    return id;
}

HeldObject* ObjectMap::heldIn(const Detection& detection, const Observation& observation)
{
    for (HeldObject& held : held_)
    {
        const bool kin =
            detail::labelShare(held.object, std::string(observation.label)) > 0.0 ||
            similarity(observation.embedding, held.object.embedding) >= params_.kin_similarity;
        // What is right at the hand is in it, whatever a detector takes it for.
        const double at_hand = (held.in_frame - detection.centroid).norm();
        if (at_hand <= (kin ? params_.held_reach_m : 0.5 * params_.held_reach_m))
        {
            return &held;
        }
        const double at_origin = (held.from - detection.centroid.head<2>()).norm();
        if (kin && observation.stamp <= held.picked_s && at_origin <= params_.held_reach_m)
        {
            return &held;
        }
    }
    return nullptr;
}

bool ObjectMap::beforePlacing(const Detection& detection, const Observation& observation) const
{
    return std::ranges::any_of(objects_, [&](const MappedObject& object) {
        const ExpectedPlace* guess = object.guess();
        return guess != nullptr && guess->why == ExpectedPlace::Why::kPutDown &&
               observation.stamp <= guess->since &&
               detail::labelShare(object, std::string(observation.label)) > 0.0 &&
               (object.box_centre - detection.centroid.head<2>()).norm() <=
                   params_.expectation.reach_m;
    });
}

}  // namespace canopy
