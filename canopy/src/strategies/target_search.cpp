/**
 * @file target_search.cpp
 * @brief Looks for one thing: up close at each place it is or may be, the likeliest for the walk
 *        first, then at matching glimpses, then through the rooms its kind is likely in, each
 * looked around on entering, then frontiers for rooms not mapped yet, and the rooms it is unlikely
 *        in last.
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
#include <tuple>
#include <utility>
#include <vector>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_search.hpp"
#include "canopy/planning/approach_pose.hpp"
#include "canopy/planning/travel_field.hpp"
#include "canopy/strategies/detail/builtin_strategies.hpp"

namespace canopy::detail
{
namespace
{

/// Places of one moment this near each other, m, are one.
constexpr double kPlaceCellM = 0.25;

/// Looks up close at one place in a search, at most, however often something is seen there since.
constexpr int kMostLooks = 3;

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
      , least_share_(params.get("least_share", 0.05))
      , look_cost_m_(params.get("look_cost_m", 3.0))
    {
        if (verify_standoff_m_ <= 0.0 || verify_max_range_m_ <= verify_standoff_m_ ||
            found_belief_ <= 0.0 || found_belief_ >= 1.0 || entry_look_headings_ < 1 ||
            entry_look_headings_ > 16 || reopen_area_share_ <= 0.0 || unlikely_share_ < 0.0 ||
            unlikely_share_ > 1.0 || least_share_ <= 0.0 || least_share_ >= 1.0 ||
            look_cost_m_ <= 0.0)
        {
            throw ConfigError(std::format(
                "{}: verify_standoff_m must be above 0 and below verify_max_range_m, found_belief "
                "between 0 and 1, entry_look_headings 1 to 16, reopen_area_share and look_cost_m "
                "above 0, unlikely_share 0 to 1 and least_share between 0 and 1",
                params.scope()));
        }
    }

    [[nodiscard]] StrategyNeeds needs() const override
    {
        return { .cameras = true, .second_looks = false, .target = true, .finds = true };
    }

    [[nodiscard]] StrategyPlan next(PlanningContext& context) override
    {
        if (context.new_run || context.target != target_)
        {
            restart(context.target);
        }
        began_s_ = began_s_.value_or(context.now_s);
        // Only this search's own looks count: before it, the detector was not asked for the target,
        // or the target was not there yet.
        context.coverage->forgetBefore(*began_s_);
        const WorldSnapshot& world   = *context.world;
        const auto           matches = matchesOf(context, /*also_gone=*/false);
        // A match seen from close by since the last plan is a find, whatever that look was for. A
        // look that never happened, or lost its frames, leaves only the old sightings.
        if (const auto planned_s = std::exchange(planned_s_, context.now_s))
        {
            for (const MappedObject* match : matches)
            {
                if (match->existence.lastDetected() > *planned_s &&
                    rangeTo(world.footprintOf(*match), context.robot) <= verify_max_range_m_ &&
                    believed(*match, context))
                {
                    return found(*match, context);
                }
            }
        }
        // Each place not yet looked at up close. One with no reachable spot near it is tried again
        // later, once more of the map around it is known.
        const std::vector<Spot> spots = spotsOf(context, matches);
        if (!spots.empty())
        {
            TravelField field;
            field.compute(
                world.plan,
                world.geometry,
                context.planner->params().walkClearance(),
                context.robot.x,
                context.robot.y);
            for (const Spot& spot : spots)
            {
                if (auto view = verifyView(context, field, spot))
                {
                    Looked& looked = looked_at_[spot.key()];
                    ++looked.times;
                    looked.last_s = context.now_s;
                    return { .plan             = std::move(*view),
                             .used_second_look = false,
                             .pass             = "verify",
                             .decides          = true };
                }
            }
        }
        if (auto view = glimpseView(context))
        {
            return { .plan             = std::move(*view),
                     .used_second_look = false,
                     .pass             = "glimpse",
                     .decides          = true };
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
                return found(*match, context, "; not seen again up close");
            }
        }
        Plan done;
        done.status = PlanStatus::kDone;
        done.reason = std::format("searched every room; no {} found", target_);
        VainSearch in_vain{ .target = target_, .objects = {}, .rooms = {}, .since_s = *began_s_ };
        for (const MappedObject* match : matchesOf(context, /*also_gone=*/true))
        {
            in_vain.objects.push_back(match->id);
        }
        for (const auto& [room, area] : searched_)
        {
            if (!unreached_.contains(room))
            {
                in_vain.rooms.push_back(room);
            }
        }
        restart(target_);
        return { .plan             = std::move(done),
                 .used_second_look = false,
                 .pass             = "search",
                 .in_vain          = std::move(in_vain) };
    }

private:
    /// A place the target may be at: where a match stands, or where one is expected.
    struct Spot
    {
        int                  object = 0;        ///< The object's id; 0 for one nobody has mapped.
        const ExpectedPlace* place  = nullptr;  ///< The place it is expected at; null for its own.
        Footprint            box;
        Eigen::Vector2d seen_from = Eigen::Vector2d::Zero();  ///< As RoomModel::faces() takes it.
        double          share     = 0.0;                      ///< How likely it is there, 0 to 1.
        /// When a match was last seen there, s; never for a place it is only expected at.
        double seen_s = -std::numeric_limits<double>::infinity();

        using Key = std::tuple<int, double, int, int>;

        /// Tells it from every other place in this search: one picture may show several, all of the
        /// same moment.
        [[nodiscard]] Key key() const
        {
            if (place == nullptr)
            {
                return { object, 0.0, 0, 0 };
            }
            return { object,
                     place->since,
                     static_cast<int>(std::lround(box.centre.x() / kPlaceCellM)),
                     static_cast<int>(std::lround(box.centre.y() / kPlaceCellM)) };
        }
    };

    /// How often this search has looked at a place up close, and when last, s.
    struct Looked
    {
        int    times  = 0;
        double last_s = 0.0;
    };

    void restart(const std::string& target)
    {
        target_ = target;
        planned_s_.reset();
        began_s_.reset();
        looked_at_.clear();
        glanced_.clear();
        entered_.clear();
        searched_.clear();
        unreached_.clear();
    }

    /// Done: @p match is the find, @p note added to the reason; the next request starts a new
    /// search.
    [[nodiscard]] StrategyPlan
    found(const MappedObject& match, const PlanningContext& context, std::string_view note = {})
    {
        Plan plan;
        plan.status           = PlanStatus::kDone;
        plan.viewpoint.target = match.id;
        plan.reason           = std::format(
            "found {} {} {:.1f} m away{}",
            target_,
            objectId(match.id),
            rangeTo(context.world->footprintOf(match), context.robot),
            note);
        restart(target_);
        return { .plan = std::move(plan), .used_second_look = false, .pass = "search" };
    }

    /// From @p robot to the nearest part of @p box, m: the middle of a long table is farther.
    [[nodiscard]] static double rangeTo(const Footprint& box, const Pose2D& robot)
    {
        const Eigen::Vector2d at(robot.x, robot.y);
        return (nearestWithin(box, at) - at).norm();
    }

    [[nodiscard]] bool believed(const MappedObject& object, const PlanningContext& context) const
    {
        return object.existence.probability(context.now_s) >= found_belief_;
    }

    /// The shown objects the target names well enough to count as finding it, and as well as the
    /// best does: for "green cube", the cubes described green over the others. With @p also_gone,
    /// those looked for in vain until they were struck off, too.
    [[nodiscard]] std::vector<const MappedObject*>
    matchesOf(const PlanningContext& context, bool also_gone) const
    {
        const WorldSnapshot&             world = *context.world;
        std::vector<const MappedObject*> known;
        for (const auto& object : world.objects)
        {
            const bool counts = also_gone ? world.confirmed(*object) && object->removed_by.empty() :
                                            world.shown(*object);
            if (counts && object->held_by.empty())
            {
                known.push_back(object.get());
            }
        }
        const std::vector<SearchMatch> found =
            searchObjects(known, target_, {}, *context.room_types, *context.search);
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

    /// Whether a look up close at @p spot has settled it: nothing was seen there since, or so often
    /// that one more would tell no more.
    [[nodiscard]] bool settled(const Spot& spot) const
    {
        const auto looked = looked_at_.find(spot.key());
        return looked != looked_at_.end() &&
               (spot.seen_s <= looked->second.last_s || looked->second.times >= kMostLooks);
    }

    /// Every place the target may be at that no look up close has settled: where a match stands,
    /// and where one is expected or was said to be. The likeliest for the walk there comes first, a
    /// look counting as look_cost_m of it: of what is about as likely, the nearest.
    [[nodiscard]] std::vector<Spot>
    spotsOf(const PlanningContext& context, const std::vector<const MappedObject*>& matches) const
    {
        const WorldSnapshot& world = *context.world;
        std::vector<Spot>    spots;
        spots.reserve(matches.size());
        for (const MappedObject* match : matches)
        {
            spots.push_back({ .object    = match->id,
                              .place     = nullptr,
                              .box       = world.footprintOf(*match),
                              .seen_from = match->seen_from,
                              .share     = match->existence.probability(context.now_s),
                              .seen_s    = match->existence.lastDetected() });
        }
        const auto expect = [&](int id, const std::vector<LikelyPlace>& places) {
            for (const LikelyPlace& at : places)
            {
                if (at.place->room.empty() && at.share >= least_share_)
                {
                    spots.push_back({ .object    = id,
                                      .place     = at.place,
                                      .box       = at.place->box,
                                      .seen_from = at.place->box.centre,
                                      .share     = at.share });
                }
            }
        };
        forEachExpected(context, expect);
        std::erase_if(spots, [this](const Spot& spot) { return settled(spot); });
        std::ranges::stable_sort(spots, std::ranges::greater{}, [&](const Spot& spot) {
            return spot.share / (rangeTo(spot.box, context.robot) + look_cost_m_);
        });
        return spots;
    }

    /// Calls @p with(id, likely places) for each object the target names, the gone ones included,
    /// and with id 0 for what people said of the target that nobody has mapped.
    template <typename With>
    void forEachExpected(const PlanningContext& context, const With& with) const
    {
        for (const MappedObject* match : matchesOf(context, /*also_gone=*/true))
        {
            if (!match->expected.empty())
            {
                with(
                    match->id,
                    likelyPlaces(
                        match->expected,
                        match->box(),
                        match->existence.probability(context.now_s),
                        context.now_s,
                        *context.expectation));
            }
        }
        if (context.world->told == nullptr)
        {
            return;
        }
        for (const ToldThing& thing : *context.world->told)
        {
            if (equalsIgnoringCase(thing.words, target_))
            {
                with(0, likelyPlaces(thing.places, {}, 0.0, context.now_s, *context.expectation));
            }
        }
    }

    /// How likely the target is somewhere in @p room by what people said, 0 to 1.
    [[nodiscard]] double toldIn(const PlanningContext& context, const Room& room) const
    {
        double told = 0.0;
        forEachExpected(context, [&](int /*id*/, const std::vector<LikelyPlace>& places) {
            for (const LikelyPlace& at : places)
            {
                told = std::max(told, at.place->room == room.id ? at.share : 0.0);
            }
        });
        return told;
    }

    /// A pose verify_standoff_m out from @p spot, facing it, where its depth is close enough to
    /// trust; none when nowhere near it is reachable over @p field, the travel from the robot.
    [[nodiscard]] std::optional<Plan>
    verifyView(const PlanningContext& context, const TravelField& field, const Spot& spot) const
    {
        const WorldSnapshot& world = *context.world;
        const auto           pose  = approachPose(
            world.cells,
            field.travel(),
            world.geometry,
            spot.box,
            verify_standoff_m_,
            *context.approach,
            [&](const Eigen::Vector2d& at) {
                return world.rooms->faces(at, spot.box, spot.seen_from);
            });
        if (!pose)
        {
            return std::nullopt;
        }
        Plan plan{ PlanStatus::kViewpoint,
                   context.planner->glance(pose->x, pose->y, pose->yaw),
                   {} };
        plan.viewpoint.kind   = ViewpointKind::kVerify;
        plan.viewpoint.target = spot.object;
        const std::string what =
            spot.object != 0 ? objectId(spot.object) : std::format("the {}", target_);
        plan.reason = spot.place == nullptr ?
                          std::format("to look at {} up close", what) :
                          std::format("{} may be here, {}", what, reasonOf(*spot.place));
        return plan;
    }

    [[nodiscard]] static std::string reasonOf(const ExpectedPlace& place)
    {
        const std::string on =
            place.support != 0 ? std::format(" on {}", objectId(place.support)) : std::string{};
        if (place.why == ExpectedPlace::Why::kTold)
        {
            return (place.detail.empty() ? "as told" : "as told by " + place.detail) + on;
        }
        return place.why == ExpectedPlace::Why::kSeenThen ?
                   std::format("where a picture shows it{}", on) :
                   std::format("where it stood{} before", on);
    }

    /// From where the nearest glimpse the target names was seen, facing it: each until the map
    /// takes it for seen, or a look at it did not show it.
    [[nodiscard]] std::optional<Plan> glimpseView(PlanningContext& context)
    {
        const WorldSnapshot&             world = *context.world;
        std::vector<const MappedObject*> glimpses;
        for (const auto& object : world.objects)
        {
            const auto looked = glanced_.find(object->id);
            if (!world.confirmed(*object) && object->state != ObjectState::kRemoved &&
                (looked == glanced_.end() || object->observations > looked->second))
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
        glanced_[nearest->id]    = nearest->observations;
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
            // A room nobody gets into has not been searched, whatever is left to try in it.
            const std::vector<CoverageTally> seen = context.coverage->tally(
                world.rooms->labels(),
                static_cast<int>(world.rooms->rooms().size()) + 1);
            const CoverageTally& here = seen[static_cast<std::size_t>(room->region.label)];
            if (here.floor_seen == 0 || 2 * here.floor_seen < here.floor)
            {
                unreached_.insert(room->id);
            }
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
            // A person's word goes before what rooms of a type tend to hold.
            const double told = toldIn(context, room);
            weight += told > 0.0 ? 1.0 + told : 0.0;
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
                unreached_.erase(room.id);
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
    double                least_share_;  // Places less likely than this are left to the rooms.
    double                look_cost_m_;
    std::optional<double> planned_s_;  // When its last plan was: older sightings are old.
    std::optional<double> began_s_;    // When this search did, s.
    std::string           target_;
    std::map<Spot::Key, Looked>   looked_at_;  // Up close.
    std::map<int, int>            glanced_;    // Glimpses by id, with their sightings at the look.
    std::set<std::string>         entered_;
    std::map<std::string, double> searched_;   // Room id to its area when searched, m^2.
    std::set<std::string>         unreached_;  // Those of them most of whose floor stayed unseen.
};

}  // namespace

std::unique_ptr<ExplorationStrategy> makeTargetSearch(const Params& params)
{
    return std::make_unique<TargetSearchStrategy>(params);
}

}  // namespace canopy::detail
