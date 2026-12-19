/**
 * @file reverify.cpp
 * @brief A patrol for long sessions: objects whose belief has sunk, or not seen for a while,
 *        looked at up close, then rooms whose floor the cameras saw too long ago looked around
 *        from their most open spot.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "canopy/objects/object_search.hpp"
#include "canopy/planning/approach_pose.hpp"
#include "canopy/planning/travel_field.hpp"
#include "canopy/strategies/detail/builtin_strategies.hpp"

namespace canopy::detail
{
namespace
{

class ReverifyStrategy final : public ExplorationStrategy
{
public:
    explicit ReverifyStrategy(const Params& params)
      : verify_below_(params.get("verify_below", 0.5))
      , verify_unseen_s_(params.get("verify_unseen_s", 0.0))
      , verify_standoff_m_(params.get("verify_standoff_m", 0.8))
      , fresh_floor_share_(params.get("fresh_floor_share", 0.5))
      , look_headings_(params.get("look_headings", 4))
    {
        if (verify_below_ <= 0.0 || verify_below_ >= 1.0 || verify_unseen_s_ < 0.0 ||
            verify_standoff_m_ <= 0.0 || fresh_floor_share_ <= 0.0 || fresh_floor_share_ > 1.0 ||
            look_headings_ < 1 || look_headings_ > 16)
        {
            throw ConfigError(std::format(
                "{}: verify_below must be between 0 and 1, verify_unseen_s at least 0, "
                "verify_standoff_m above 0, "
                "fresh_floor_share above 0 and at most 1, look_headings 1 to 16",
                params.scope()));
        }
    }

    [[nodiscard]] StrategyNeeds needs() const override
    {
        return { .cameras = true, .second_looks = false, .target = false };
    }

    [[nodiscard]] StrategyPlan next(PlanningContext& context) override
    {
        const WorldSnapshot& world = *context.world;
        TravelField          field;
        field.compute(
            world.plan,
            world.geometry,
            context.planner->params().walkClearance(),
            context.robot.x,
            context.robot.y);
        // Doubtful objects first, nearest first: a look settles whether they are still there,
        // and one at an old place, seen through, lets a moved object keep its id.
        for (const MappedObject* object = nearestDoubtful(context); object != nullptr;
             object                     = nearestDoubtful(context))
        {
            looked_at_.insert(object->id);
            const auto pose = approachPose(
                world.cells,
                field.travel(),
                world.geometry,
                world.footprintOf(*object),
                verify_standoff_m_,
                *context.approach);
            if (pose)
            {
                Plan plan{ PlanStatus::kViewpoint,
                           context.planner->glance(pose->x, pose->y, pose->yaw),
                           {} };
                plan.viewpoint.kind   = ViewpointKind::kReverify;
                plan.viewpoint.target = object->id;
                plan.reason           = std::format(
                    "{} is believed at {:.2f}, last seen {:.0f} s ago: looking again",
                    objectId(object->id),
                    object->existence.probability(context.now_s),
                    context.now_s - object->last_seen);
                return { .plan = std::move(plan), .used_second_look = false, .pass = "objects" };
            }
        }
        // Then rooms whose floor the cameras saw too long ago, nearest first, from their most open
        // spot; a room with none to stand on is passed over.
        const RoomModel& rooms = *world.rooms;
        const auto       tally = context.coverage->tally(
            rooms.labels(),
            static_cast<int>(rooms.rooms().size()),
            context.now_s);
        for (const Room* room = nearestStale(context, tally); room != nullptr;
             room             = nearestStale(context, tally))
        {
            looked_round_.insert(room->id);
            const auto spot = field.mostOpenSpot(rooms.labels(), room->region.label);
            if (spot && spot->clearance_m >= context.approach->robot_radius)
            {
                return { .plan             = lookAround(context, *spot, *room),
                         .used_second_look = false,
                         .pass             = "rooms" };
            }
        }
        Plan done;
        done.status = PlanStatus::kDone;
        done.reason = "every doubtful object looked at and every room seen lately";
        looked_at_.clear();
        looked_round_.clear();
        return { .plan = std::move(done), .used_second_look = false, .pass = "reverify" };
    }

private:
    /// The nearest shown object believed below verify_below, or not detected for verify_unseen_s
    /// when that is above 0, and not looked at this patrol.
    [[nodiscard]] const MappedObject* nearestDoubtful(const PlanningContext& context) const
    {
        const MappedObject* nearest = nullptr;
        double              best    = std::numeric_limits<double>::infinity();
        for (const auto& object : context.world->objects)
        {
            const bool doubtful = object->existence.probability(context.now_s) < verify_below_;
            const bool unseen =
                verify_unseen_s_ > 0.0 && context.now_s - object->last_seen >= verify_unseen_s_;
            if (!context.world->shown(*object) || !object->held_by.empty() ||
                looked_at_.contains(object->id) || !(doubtful || unseen))
            {
                continue;
            }
            const double distance = std::hypot(
                object->box_centre.x() - context.robot.x,
                object->box_centre.y() - context.robot.y);
            if (distance < best)
            {
                nearest = object.get();
                best    = distance;
            }
        }
        return nearest;
    }

    /// The nearest room not looked around this patrol whose floor was seen well within the coverage
    /// map's max_age_s on less than fresh_floor_share of it.
    [[nodiscard]] const Room*
    nearestStale(const PlanningContext& context, const std::vector<CoverageTally>& tally) const
    {
        const Room* nearest  = nullptr;
        double      distance = std::numeric_limits<double>::infinity();
        for (const Room& room : context.world->rooms->rooms())
        {
            const auto label = static_cast<std::size_t>(room.region.label);
            if (label >= tally.size() || looked_round_.contains(room.id))
            {
                continue;
            }
            const CoverageTally& floor = tally[label];
            const double         away  = std::hypot(
                room.region.centroid_x - context.robot.x,
                room.region.centroid_y - context.robot.y);
            if (floor.floor > 0 && floor.floor_seen < fresh_floor_share_ * floor.floor &&
                away < distance)
            {
                nearest  = &room;
                distance = away;
            }
        }
        return nearest;
    }

    /// Stand at @p spot of @p room and face look_headings ways round, the first toward the robot's
    /// walk there.
    [[nodiscard]] Plan
    lookAround(const PlanningContext& context, const OpenSpot& spot, const Room& room) const
    {
        const GridGeometry& geometry = context.world->geometry;
        const double        x        = geometry.centreX(spot.cell.x);
        const double        y        = geometry.centreY(spot.cell.y);
        const double        first    = std::atan2(y - context.robot.y, x - context.robot.x);
        Viewpoint           view     = context.planner->glance(x, y, first);
        view.kind                    = ViewpointKind::kReverify;
        view.headings.clear();
        for (int step = 0; step < look_headings_; ++step)
        {
            view.headings.push_back(std::remainder(
                first + (2.0 * std::numbers::pi * step / look_headings_),
                2.0 * std::numbers::pi));
        }
        Plan plan{ PlanStatus::kViewpoint, std::move(view), {} };
        plan.reason = std::format("{} was last seen long ago: a look around it", room.id);
        return plan;
    }

    double                verify_below_;
    double                verify_unseen_s_;
    double                verify_standoff_m_;
    double                fresh_floor_share_;
    int                   look_headings_;
    std::set<int>         looked_at_;     // Objects looked at this patrol.
    std::set<std::string> looked_round_;  // Rooms looked around this patrol.
};

}  // namespace

std::unique_ptr<ExplorationStrategy> makeReverify(const Params& params)
{
    return std::make_unique<ReverifyStrategy>(params);
}

}  // namespace canopy::detail
