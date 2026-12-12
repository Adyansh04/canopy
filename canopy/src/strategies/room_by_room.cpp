/**
 * @file room_by_room.cpp
 * @brief One room at a time: the map closed first, then each room's look around, its camera
 *        viewpoints and on to the next room through the nearest doorway; the pockets last.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <set>
#include <string>
#include <utility>

#include "canopy/strategies/detail/builtin_strategies.hpp"

namespace canopy::detail
{
namespace
{

class RoomByRoomStrategy final : public ExplorationStrategy
{
public:
    explicit RoomByRoomStrategy(const Params& params)
      : entry_look_headings_(params.get("entry_look_headings", 4))
      , reopen_area_share_(params.get("reopen_area_share", 0.2))
    {
        const auto next_room = params.get<std::string>("next_room", "nearest_doorway");
        if (next_room != "nearest_doorway")
        {
            throw ConfigError(std::format(
                "{}.next_room '{}' is not a way to choose rooms; known: nearest_doorway",
                params.scope(),
                next_room));
        }
        if (entry_look_headings_ < 1 || entry_look_headings_ > 16 || reopen_area_share_ <= 0.0)
        {
            throw ConfigError(std::format(
                "{}: entry_look_headings must be 1 to 16 and reopen_area_share above 0",
                params.scope()));
        }
    }

    [[nodiscard]] StrategyNeeds needs() const override
    {
        return { .cameras = true, .second_looks = true };
    }

    [[nodiscard]] StrategyPlan next(PlanningContext& context) override
    {
        const WorldSnapshot& world = *context.world;
        // Rooms are only rooms on a closed map: the frontiers come first.
        if (!frontiers_done_)
        {
            Plan frontier =
                context.planner->nextFrontier(world.plan, world.geometry, context.robot);
            if (frontier.status != PlanStatus::kDone)
            {
                return { .plan             = std::move(frontier),
                         .used_second_look = false,
                         .pass             = "frontier" };
            }
            frontiers_done_ = true;
        }
        reopenGrownRooms(*world.rooms);
        const Room* here =
            world.rooms->byLabel(world.rooms->labelAt(context.robot.x, context.robot.y));
        if (here != nullptr && !finished_.contains(here->id) && openTo(context, *here))
        {
            claim(context, *here);
            // Arrived in a room: look around once from where it is first stood in.
            if (entered_.insert(here->id).second)
            {
                return { .plan             = lookAround(context, here->id),
                         .used_second_look = false,
                         .pass             = "room " + here->id };
            }
            // A second look keeps to the room it is in.
            if (context.second_look &&
                world.rooms->labelAt(context.second_look->spot.x(), context.second_look->spot.y()) ==
                    here->region.label)
            {
                Viewpoint view = context.planner->glance(
                    context.second_look->spot.x(),
                    context.second_look->spot.y(),
                    0.0);
                view.headings = context.second_look->headings_rad;
                view.kind     = ViewpointKind::kVerify;
                return { .plan             = Plan{ PlanStatus::kViewpoint, std::move(view), {} },
                         .used_second_look = true,
                         .pass             = "room " + here->id };
            }
            Plan inside = context.planner->nextCoverageInRoom(
                *context.coverage,
                world.rooms->labels(),
                context.robot,
                here->region.label,
                world.plan);
            if (inside.status != PlanStatus::kDone)
            {
                return { .plan             = std::move(inside),
                         .used_second_look = false,
                         .pass             = "room " + here->id };
            }
            finish(context, *here);
        }
        // On to the next room with work: through a doorway of this one when it has one.
        for (const Room* room = nextRoom(context, here); room != nullptr;
             room             = nextRoom(context, here))
        {
            Plan first = context.planner->nextCoverageInRoom(
                *context.coverage,
                world.rooms->labels(),
                context.robot,
                room->region.label,
                world.plan);
            if (first.status != PlanStatus::kDone)
            {
                claim(context, *room);
                return { .plan             = std::move(first),
                         .used_second_look = false,
                         .pass             = "to room " + room->id };
            }
            finish(context, *room);
        }
        // Every room seen: the pockets of unknown the frontiers left too small to walk to.
        Plan pocket =
            context.planner
                ->nextPocketLook(world.plan, context.floor_known, world.geometry, context.robot);
        if (pocket.status == PlanStatus::kViewpoint)
        {
            pocket.reason = "a pocket of unknown: " + pocket.reason;
            return { .plan = std::move(pocket), .used_second_look = false, .pass = "pockets" };
        }
        // Done: the next request starts a new exploration.
        frontiers_done_ = false;
        entered_.clear();
        finished_.clear();
        Plan done;
        done.status = PlanStatus::kDone;
        done.reason = "every room has been seen; " + pocket.reason;
        return { .plan = std::move(done), .used_second_look = false, .pass = "rooms" };
    }

private:
    /// A viewpoint where the robot stands, facing entry_look_headings ways round.
    [[nodiscard]] Plan lookAround(const PlanningContext& context, const std::string& room) const
    {
        Viewpoint view =
            context.planner->glance(context.robot.x, context.robot.y, context.robot.yaw);
        view.kind = ViewpointKind::kLookAround;
        view.headings.clear();
        for (int step = 0; step < entry_look_headings_; ++step)
        {
            view.headings.push_back(std::remainder(
                context.robot.yaw + (2.0 * std::numbers::pi * step / entry_look_headings_),
                2.0 * std::numbers::pi));
        }
        Plan plan{ PlanStatus::kViewpoint, std::move(view), {} };
        plan.reason = "a look around on entering " + room;
        return plan;
    }

    /// Done with @p room: it opens again only when SLAM grows it, and another robot may take it.
    void finish(const PlanningContext& context, const Room& room)
    {
        finished_[room.id] = room.region.area;
        if (context.claims != nullptr)
        {
            context.claims->release(room.id, context.robot_id);
        }
    }

    /// Whether the asking robot may work in @p room: no other robot holds it.
    [[nodiscard]] static bool openTo(const PlanningContext& context, const Room& room)
    {
        return context.claims == nullptr ||
               context.claims->openTo(room.id, context.robot_id, context.now_s);
    }

    static void claim(const PlanningContext& context, const Room& room)
    {
        if (context.claims != nullptr)
        {
            context.claims->claim(room.id, context.robot_id, context.now_s);
        }
    }

    /// Finished rooms that SLAM has grown by more than reopen_area_share open again.
    void reopenGrownRooms(const RoomModel& rooms)
    {
        for (const Room& room : rooms.rooms())
        {
            const auto finished = finished_.find(room.id);
            if (finished != finished_.end() &&
                room.region.area > finished->second * (1.0 + reopen_area_share_))
            {
                finished_.erase(finished);
            }
        }
    }

    /// The unfinished room open to the asking robot behind the nearest doorway of @p here; else
    /// the nearest such room by its centre; null when there is none.
    [[nodiscard]] const Room* nextRoom(const PlanningContext& context, const Room* here) const
    {
        const WorldSnapshot& world         = *context.world;
        const Pose2D&        robot         = context.robot;
        const Room*          best          = nullptr;
        double               best_distance = std::numeric_limits<double>::infinity();
        if (here != nullptr)
        {
            for (const RegionContact& contact : here->region.contacts)
            {
                const Room*  other    = world.rooms->byLabel(contact.to_label);
                const double distance = std::hypot(contact.x - robot.x, contact.y - robot.y);
                if (other != nullptr && !finished_.contains(other->id) && openTo(context, *other) &&
                    distance < best_distance)
                {
                    best          = other;
                    best_distance = distance;
                }
            }
            if (best != nullptr)
            {
                return best;
            }
        }
        for (const Room& room : world.rooms->rooms())
        {
            const double distance =
                std::hypot(room.region.centroid_x - robot.x, room.region.centroid_y - robot.y);
            if (!finished_.contains(room.id) && openTo(context, room) && distance < best_distance)
            {
                best          = &room;
                best_distance = distance;
            }
        }
        return best;
    }

    int                           entry_look_headings_;
    double                        reopen_area_share_;
    bool                          frontiers_done_ = false;
    std::set<std::string>         entered_;
    std::map<std::string, double> finished_;  // Room id to its area when finished, m^2.
};

}  // namespace

std::unique_ptr<ExplorationStrategy> makeRoomByRoom(const Params& params)
{
    return std::make_unique<RoomByRoomStrategy>(params);
}

}  // namespace canopy::detail
