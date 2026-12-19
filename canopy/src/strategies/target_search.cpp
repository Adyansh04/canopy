/**
 * @file target_search.cpp
 * @brief Looks for one thing: matches verified up close, matching glimpses looked at again, then
 *        the rooms its kind is likely in, each looked around on entering, then frontiers for rooms
 *        not mapped yet, and the rooms it is unlikely in last.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <set>
#include <string>
#include <string_view>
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

class TargetSearchStrategy final : public ExplorationStrategy
{
public:
    explicit TargetSearchStrategy(const Params& params)
      : verify_standoff_m_(params.get("verify_standoff_m", 0.8))
      , verify_max_range_m_(params.get("verify_max_range_m", 2.5))
      , found_belief_(params.get("found_belief", 0.8))
      , reopen_area_share_(params.get("reopen_area_share", 0.2))
      , entry_look_headings_(params.get("entry_look_headings", 4))
      , unlikely_share_(params.get("unlikely_share", 0.5))
    {
        if (verify_standoff_m_ <= 0.0 || verify_max_range_m_ <= verify_standoff_m_ ||
            found_belief_ <= 0.0 || found_belief_ >= 1.0 || entry_look_headings_ < 1 ||
            entry_look_headings_ > 16 || reopen_area_share_ <= 0.0 || unlikely_share_ < 0.0 ||
            unlikely_share_ > 1.0)
        {
            throw ConfigError(std::format(
                "{}: verify_standoff_m must be above 0 and below verify_max_range_m, found_belief "
                "between 0 and 1, entry_look_headings 1 to 16, reopen_area_share above 0 and "
                "unlikely_share 0 to 1",
                params.scope()));
        }
    }

    [[nodiscard]] StrategyNeeds needs() const override
    {
        return { .cameras = true, .second_looks = false, .target = true };
    }

    [[nodiscard]] StrategyPlan next(PlanningContext& context) override
    {
        if (context.target != target_)
        {
            restart(context.target);
        }
        const WorldSnapshot& world   = *context.world;
        const auto           matches = matchesOf(context);
        // The last plan was a match's verify look: a sighting since, from that close, is a find.
        // A look that never happened, or lost its frames, leaves only the old sightings.
        if (const int looked = std::exchange(verifying_, 0); looked != 0)
        {
            for (const MappedObject* match : matches)
            {
                if (match->id == looked && match->existence.lastDetected() > verify_planned_s_ &&
                    rangeTo(*match, context.robot) <= verify_max_range_m_ &&
                    believed(*match, context))
                {
                    return found(*match, context.robot);
                }
            }
        }
        // Each match not yet looked at up close, nearest first. One with no reachable spot near it
        // is tried again later, once more of the map around it is known.
        const auto unverified = unverifiedNearestFirst(matches, context.robot);
        if (!unverified.empty())
        {
            TravelField field;
            field.compute(
                world.plan,
                world.geometry,
                context.planner->params().walkClearance(),
                context.robot.x,
                context.robot.y);
            for (const MappedObject* match : unverified)
            {
                if (auto view = verifyView(context, field, *match))
                {
                    verified_.insert(match->id);
                    verifying_        = match->id;
                    verify_planned_s_ = context.now_s;
                    return { .plan = std::move(*view), .used_second_look = false, .pass = "verify" };
                }
            }
        }
        if (auto view = glimpseView(context))
        {
            return { .plan = std::move(*view), .used_second_look = false, .pass = "glimpse" };
        }
        reopenGrownRooms(*world.rooms);
        const Room* here =
            world.rooms->byLabel(world.rooms->labelAt(context.robot.x, context.robot.y));
        if (here != nullptr && !searched_.contains(here->id) && openTo(context, *here) &&
            entered_.insert(here->id).second)
        {
            claim(context, *here);
            return { .plan             = lookAround(context, here->id),
                     .used_second_look = false,
                     .pass             = "room " + here->id };
        }
        if (auto plan = searchRooms(context, /*likely_only=*/true))
        {
            return std::move(*plan);
        }
        // Every likely room mapped so far is searched: the frontiers lead to the rest, before a
        // room the cameras would comb at length for something seldom in it.
        Plan frontier = context.planner->nextFrontier(world.plan, world.geometry, context.robot);
        if (frontier.status != PlanStatus::kDone)
        {
            return { .plan = std::move(frontier), .used_second_look = false, .pass = "frontier" };
        }
        if (auto plan = searchRooms(context, /*likely_only=*/false))
        {
            return std::move(*plan);
        }
        // Nothing left to search: a believed match no close look has seen again is the find.
        for (const MappedObject* match : matches)
        {
            if (believed(*match, context))
            {
                return found(*match, context.robot, "; not seen again up close");
            }
        }
        Plan done;
        done.status = PlanStatus::kDone;
        done.reason = std::format("searched every room; no {} found", target_);
        restart(target_);
        return { .plan = std::move(done), .used_second_look = false, .pass = "search" };
    }

private:
    void restart(const std::string& target)
    {
        target_    = target;
        verifying_ = 0;
        verified_.clear();
        glanced_.clear();
        entered_.clear();
        searched_.clear();
    }

    /// Done: @p match is the find, @p note added to the reason; the next request starts a new
    /// search.
    [[nodiscard]] StrategyPlan
    found(const MappedObject& match, const Pose2D& robot, std::string_view note = {})
    {
        Plan plan;
        plan.status           = PlanStatus::kDone;
        plan.viewpoint.target = match.id;
        plan.reason           = std::format(
            "found {} {} {:.1f} m away{}",
            target_,
            objectId(match.id),
            rangeTo(match, robot),
            note);
        restart(target_);
        return { .plan = std::move(plan), .used_second_look = false, .pass = "search" };
    }

    [[nodiscard]] static double rangeTo(const MappedObject& object, const Pose2D& robot)
    {
        return std::hypot(object.box_centre.x() - robot.x, object.box_centre.y() - robot.y);
    }

    [[nodiscard]] bool believed(const MappedObject& object, const PlanningContext& context) const
    {
        return object.existence.probability(context.now_s) >= found_belief_;
    }

    /// The shown objects the target names well enough to count as finding it, and as well as the
    /// best does: for "green cube", the cubes described green over the others.
    [[nodiscard]] std::vector<const MappedObject*> matchesOf(const PlanningContext& context) const
    {
        std::vector<const MappedObject*> shown;
        for (const auto& object : context.world->objects)
        {
            if (context.world->shown(*object) && object->held_by.empty())
            {
                shown.push_back(object.get());
            }
        }
        const std::vector<SearchMatch> found =
            searchObjects(shown, target_, {}, *context.room_types, *context.search);
        std::vector<const MappedObject*> matches;
        for (const SearchMatch& match : found)
        {
            if (match.score < context.search->found_score ||
                match.score < found.front().score - kScoreTie)
            {
                break;
            }
            matches.push_back(match.object);
        }
        return matches;
    }

    /// The matches not yet looked at up close, nearest first.
    [[nodiscard]] std::vector<const MappedObject*> unverifiedNearestFirst(
        const std::vector<const MappedObject*>& matches, const Pose2D& robot) const
    {
        std::vector<const MappedObject*> unverified;
        for (const MappedObject* match : matches)
        {
            if (!verified_.contains(match->id))
            {
                unverified.push_back(match);
            }
        }
        std::ranges::sort(unverified, {}, [&](const MappedObject* match) {
            return rangeTo(*match, robot);
        });
        return unverified;
    }

    /// A pose verify_standoff_m out from @p object, facing it, where its depth is close enough to
    /// trust; none when no spot near it is reachable over @p field, the travel from the robot.
    [[nodiscard]] std::optional<Plan> verifyView(
        const PlanningContext& context, const TravelField& field, const MappedObject& object) const
    {
        const WorldSnapshot& world = *context.world;
        const auto           pose  = approachPose(
            world.cells,
            field.travel(),
            world.geometry,
            world.footprintOf(object),
            verify_standoff_m_,
            *context.approach);
        if (!pose)
        {
            return std::nullopt;
        }
        Plan plan{ PlanStatus::kViewpoint,
                   context.planner->glance(pose->x, pose->y, pose->yaw),
                   {} };
        plan.viewpoint.kind   = ViewpointKind::kVerify;
        plan.viewpoint.target = object.id;
        plan.reason           = std::format("to look at {} up close", objectId(object.id));
        return plan;
    }

    /// From where the nearest glimpse the target names was seen, facing it; each glimpse once.
    [[nodiscard]] std::optional<Plan> glimpseView(PlanningContext& context)
    {
        const WorldSnapshot&             world = *context.world;
        std::vector<const MappedObject*> glimpses;
        for (const auto& object : world.objects)
        {
            if (!world.confirmed(*object) && object->state != ObjectState::kRemoved &&
                !glanced_.contains(object->id))
            {
                glimpses.push_back(object.get());
            }
        }
        const MappedObject*            nearest = nullptr;
        double                         best    = std::numeric_limits<double>::infinity();
        const std::vector<SearchMatch> found =
            searchObjects(glimpses, target_, {}, *context.room_types, *context.search);
        for (const SearchMatch& match : found)
        {
            // The nearest of the glimpses the target names as well as the best one.
            if (match.score < context.search->found_score ||
                match.score < found.front().score - kScoreTie)
            {
                break;
            }
            const double distance = std::hypot(
                match.object->seen_from.x() - context.robot.x,
                match.object->seen_from.y() - context.robot.y);
            if (distance < best)
            {
                nearest = match.object;
                best    = distance;
            }
        }
        if (nearest == nullptr)
        {
            return std::nullopt;
        }
        glanced_.insert(nearest->id);
        const Eigen::Vector2d to = nearest->box_centre - nearest->seen_from;
        Plan                  plan{ PlanStatus::kViewpoint,
                   context.planner->glance(
                       nearest->seen_from.x(),
                       nearest->seen_from.y(),
                       std::atan2(to.y(), to.x())),
                                    {} };
        plan.viewpoint.kind   = ViewpointKind::kVerify;
        plan.viewpoint.target = nearest->id;
        plan.reason           = std::format("a second look at a glimpse of {}", target_);
        return plan;
    }

    /// The next coverage viewpoint in the likeliest room not yet searched, rooms the target is
    /// unlikely in left out when @p likely_only; nothing once those rooms are all searched.
    [[nodiscard]] std::optional<StrategyPlan>
    searchRooms(const PlanningContext& context, bool likely_only)
    {
        const WorldSnapshot& world = *context.world;
        for (const Room* room = likeliestRoom(context, likely_only); room != nullptr;
             room             = likeliestRoom(context, likely_only))
        {
            Plan inside = context.planner->nextCoverageInRoom(
                *context.coverage,
                world.rooms->labels(),
                context.robot,
                room->region.label,
                world.plan);
            if (inside.status != PlanStatus::kDone)
            {
                claim(context, *room);
                return StrategyPlan{ .plan             = std::move(inside),
                                     .used_second_look = false,
                                     .pass             = "room " + room->id };
            }
            searched_[room->id] = room->region.area;
            if (context.claims != nullptr)
            {
                context.claims->release(room->id, context.robot_id);
            }
        }
        return std::nullopt;
    }

    /// The room not yet searched that the room table makes the target likeliest in, the nearest on
    /// a tie. With @p likely_only, one below unlikely_share of the target's likeliest room type is
    /// not offered.
    [[nodiscard]] const Room* likeliestRoom(const PlanningContext& context, bool likely_only) const
    {
        const RoomTypeTable& table         = *context.room_types;
        const auto           likely        = table.likelihood.find(table.canonical(target_));
        const Room*          best          = nullptr;
        double               best_weight   = -1.0;
        double               best_distance = std::numeric_limits<double>::infinity();
        const double likeliest = likely == table.likelihood.end() || likely->second.empty() ?
                                     table.unlisted :
                                     *std::ranges::max_element(likely->second);
        for (const Room& room : context.world->rooms->rooms())
        {
            if (searched_.contains(room.id) || !openTo(context, room))
            {
                continue;
            }
            double weight = table.unlisted;
            if (likely != table.likelihood.end())
            {
                const auto type = std::ranges::find(table.types, room.type);
                if (type != table.types.end())
                {
                    weight = likely->second[static_cast<std::size_t>(type - table.types.begin())];
                }
            }
            if (likely_only && weight < unlikely_share_ * likeliest)
            {
                continue;
            }
            const double distance = std::hypot(
                room.region.centroid_x - context.robot.x,
                room.region.centroid_y - context.robot.y);
            if (weight > best_weight || (weight == best_weight && distance < best_distance))
            {
                best          = &room;
                best_weight   = weight;
                best_distance = distance;
            }
        }
        return best;
    }

    /// Whether the asking robot may search @p room: no other robot holds it.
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

    /// Searched rooms that SLAM has grown by more than reopen_area_share are searched again.
    void reopenGrownRooms(const RoomModel& rooms)
    {
        for (const Room& room : rooms.rooms())
        {
            const auto searched = searched_.find(room.id);
            if (searched != searched_.end() &&
                room.region.area > searched->second * (1.0 + reopen_area_share_))
            {
                searched_.erase(searched);
                entered_.erase(room.id);
            }
        }
    }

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

    double                verify_standoff_m_;
    double                verify_max_range_m_;
    double                found_belief_;
    double                reopen_area_share_;
    int                   entry_look_headings_;
    double                unlikely_share_;
    int                   verifying_        = 0;    // The match the last plan went to look at.
    double                verify_planned_s_ = 0.0;  // When, s: older sightings prove nothing.
    std::string           target_;
    std::set<int>         verified_;
    std::set<int>         glanced_;
    std::set<std::string> entered_;
    std::map<std::string, double> searched_;  // Room id to its area when searched, m^2.
};

}  // namespace

std::unique_ptr<ExplorationStrategy> makeTargetSearch(const Params& params)
{
    return std::make_unique<TargetSearchStrategy>(params);
}

}  // namespace canopy::detail
