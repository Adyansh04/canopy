/**
 * @file reverify.cpp
 * @brief A patrol for long sessions: where a look is likeliest to find a change that matters for
 * the time it takes, then rooms whose floor the cameras saw too long ago looked around from their
 *        most open spot.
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
#include <utility>
#include <vector>

#include "canopy/objects/object_search.hpp"
#include "canopy/planning/travel_field.hpp"
#include "canopy/strategies/detail/builtin_strategies.hpp"

namespace canopy::detail
{
namespace
{

/// How likely one of two like things has gone when another turned up elsewhere since it was seen.
constexpr double kLikeElsewhere = 0.5;

/// Places a missing thing is less likely at than this are not worth a walk.
constexpr double kLeastShare = 0.05;

/// A view that shows a thing worse than this, 0 to 1, settles nothing about it.
constexpr double kLeastView = 0.2;

/// Up to here a thing is seen as well as it gets, m, and at the farthest a look tells anything from
/// still this well: enough to be worth it where no stand is nearer, as past a bed.
constexpr double kNearM       = 2.0;
constexpr double kFarthestSee = 0.35;

/// Looks a thing gets in one patrol, from stands at least this far apart, m: another may show what
/// hid it from the first.
constexpr std::size_t kMostLooks   = 2;
constexpr double      kOtherStandM = 1.0;

/// What a look is for, by the object's id and which of its places: 0 for its own, 1 for its top, 2
/// and up for those it may be at.
using LookKey = std::pair<int, int>;

/// Somewhere worth a look.
struct Wanted
{
    LookKey             key;
    const MappedObject* object = nullptr;
    Eigen::Vector3d     at     = Eigen::Vector3d::Zero();  ///< What has to be in view, map frame.
    double              reach  = 0.0;  ///< How far round that the thing itself is, m.
    double              worth  = 0.0;  ///< How likely a look finds a change, times what it matters.
};

/// A stand and a heading, and what it is worth per second.
struct Look
{
    Eigen::Vector2d          spot    = Eigen::Vector2d::Zero();
    double                   heading = 0.0;
    double                   rate    = 0.0;
    std::vector<std::size_t> shows;  ///< Indices of what it has in view, the most worth first.
};

/// How well @p camera, on a robot at @p spot facing @p heading, shows @p point, from 0 for not at
/// all to 1, within @p range_m.
double viewOf(
    const CameraModel& camera, const Eigen::Vector2d& spot, double heading,
    const Eigen::Vector3d& point, double range_m)
{
    const double          yaw = heading + camera.yaw;
    const Eigen::Vector3d forward(
        std::cos(camera.pitch) * std::cos(yaw),
        std::cos(camera.pitch) * std::sin(yaw),
        -std::sin(camera.pitch));
    const Eigen::Vector3d right(std::sin(yaw), -std::cos(yaw), 0.0);
    const Eigen::Vector3d ray   = point - Eigen::Vector3d(spot.x(), spot.y(), camera.height);
    const double          depth = ray.dot(forward);
    if (depth <= 0.0)
    {
        return 0.0;
    }
    const double u = ray.dot(right) / (depth * std::tan(0.5 * camera.horizontal_fov));
    const double v = ray.dot(forward.cross(right)) / (depth * std::tan(0.5 * camera.vertical_fov));
    const double away = ray.norm();
    if (away > range_m)
    {
        return 0.0;
    }
    const double off = std::clamp((away - kNearM) / std::max(range_m - kNearM, 1e-3), 0.0, 1.0);
    return CoverageMap::edgeWeight(u, v) * (1.0 - ((1.0 - kFarthestSee) * off));
}

class ReverifyStrategy final : public ExplorationStrategy
{
public:
    explicit ReverifyStrategy(const Params& params)
      : verify_below_(params.get("verify_below", 0.5))
      , verify_unseen_s_(params.get("verify_unseen_s", 0.0))
      , look_range_m_(params.get("look_range_m", 3.4))
      , additions_mean_h_(params.get("additions_mean_h", 24.0))
      , budget_s_(params.get("budget_s", 0.0))
      , fresh_floor_share_(params.get("fresh_floor_share", 0.5))
      , look_headings_(params.get("look_headings", 4))
    {
        const auto labels  = params.get("important_labels", std::vector<std::string>{});
        const auto weights = params.get("importance", std::vector<double>{});
        if (labels.size() != weights.size() ||
            std::ranges::any_of(weights, [](double weight) { return !(weight >= 0.0); }))
        {
            throw ConfigError(std::format(
                "{}: important_labels and importance must be of one length, no importance below 0",
                params.scope()));
        }
        for (std::size_t n = 0; n < labels.size(); ++n)
        {
            importance_[labels[n]] = weights[n];
        }
        if (verify_below_ <= 0.0 || verify_below_ >= 1.0 || verify_unseen_s_ < 0.0 ||
            look_range_m_ <= kNearM || additions_mean_h_ <= 0.0 || budget_s_ < 0.0 ||
            fresh_floor_share_ <= 0.0 || fresh_floor_share_ > 1.0 || look_headings_ < 1 ||
            look_headings_ > 16)
        {
            throw ConfigError(std::format(
                "{}: verify_below must be between 0 and 1, verify_unseen_s and budget_s at least "
                "0, "
                "look_range_m above {}, additions_mean_h above 0, "
                "fresh_floor_share above 0 and at most 1, look_headings 1 to 16",
                params.scope(),
                kNearM));
        }
    }

    [[nodiscard]] StrategyNeeds needs() const override
    {
        return { .cameras = true, .second_looks = true, .target = false };
    }

    [[nodiscard]] StrategyPlan next(PlanningContext& context) override
    {
        const double began = began_s_.value_or(context.now_s);
        began_s_           = began;
        if (budget_s_ > 0.0 && context.now_s - began >= budget_s_)
        {
            return finish(std::format("patrolled for {:.0f} s", context.now_s - began));
        }
        // Something new may stand where something was seen once, and it is forgotten soon.
        if (context.second_look)
        {
            return takeSecondLook(context, "glimpses");
        }
        const WorldSnapshot& world = *context.world;
        TravelField          field;
        field.compute(
            world.plan,
            world.geometry,
            context.planner->params().walkClearance(),
            context.robot.x,
            context.robot.y);
        const std::vector<Wanted> wanted = whatToLookAt(context);
        if (const auto look = bestLook(context, field, wanted))
        {
            return { .plan             = lookAt(context, *look, wanted),
                     .used_second_look = false,
                     .pass             = "objects" };
        }
        // Then rooms whose floor the cameras saw too long ago, nearest first, from their most open
        // spot; a room with none to stand on is passed over.
        const RoomModel& rooms = *world.rooms;
        const double     since = verify_unseen_s_ > 0.0 ?
                                     std::max(
                                     context.coverage->freshSince(context.now_s),
                                     context.now_s - verify_unseen_s_) :
                                     context.coverage->freshSince(context.now_s);
        const auto       tally =
            context.coverage->tally(rooms.labels(), static_cast<int>(rooms.rooms().size()), since);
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
        return finish("everything in doubt looked at and every room seen lately");
    }

private:
    [[nodiscard]] StrategyPlan finish(std::string reason)
    {
        Plan done;
        done.status = PlanStatus::kDone;
        done.reason = std::move(reason);
        looks_.clear();
        looked_round_.clear();
        began_s_.reset();
        return { .plan = std::move(done), .used_second_look = false, .pass = "reverify" };
    }

    [[nodiscard]] double importanceOf(const MappedObject& object) const
    {
        const auto known = importance_.find(object.label());
        return known == importance_.end() ? 1.0 : known->second;
    }

    /// Whether something like @p object has turned up in its open space since it was last seen: it
    /// may be this one, moved.
    [[nodiscard]] static bool likeElsewhere(const WorldSnapshot& world, const MappedObject& object)
    {
        const int space = world.rooms->openSpaceAt(object.box_centre.x(), object.box_centre.y());
        return std::ranges::any_of(world.objects, [&](const auto& other) {
            return other->id != object.id && world.shown(*other) && other->held_by.empty() &&
                   other->label() == object.label() && other->standsSince() > object.last_seen &&
                   world.rooms->openSpaceAt(other->box_centre.x(), other->box_centre.y()) == space;
        });
    }

    /// The chance that something was put on the top of @p object since the cameras saw it well,
    /// over all of it; nothing for what has no top to look at.
    [[nodiscard]] std::optional<double>
    addedOn(const PlanningContext& context, const MappedObject& object) const
    {
        const CoverageMap&       coverage = *context.coverage;
        const GridGeometry&      geometry = context.world->geometry;
        const Footprint          box      = context.world->footprintOf(object);
        const Eigen::Rotation2Dd turned(box.yaw);
        const double             mean_s = 3600.0 * additions_mean_h_;
        double                   chance = 0.0;
        int                      cells  = 0;
        const auto               steps  = [&](double side) {
            return std::max(1, static_cast<int>(std::floor(side / geometry.resolution)));
        };
        const int along  = steps(box.size.x());
        const int across = steps(box.size.y());
        for (int n = 0; n < along * across; ++n)
        {
            const int             row = n / along;
            const Eigen::Array2d  share(((n % along) + 0.5) / along, (row + 0.5) / across);
            const Eigen::Vector2d at =
                box.centre + (turned * ((share - 0.5) * box.size.array()).matrix());
            const CellIndex cell = geometry.toCell(at.x(), at.y());
            if (!geometry.contains(cell) || coverage.surfaceAt(geometry.index(cell)) < 0)
            {
                continue;
            }
            const double age = context.now_s - coverage.surfaceSeenAt(geometry.index(cell));
            chance += 1.0 - std::exp(-std::max(age, 0.0) / mean_s);
            ++cells;
        }
        return cells == 0 ? std::nullopt : std::optional(chance / cells);
    }

    /// Everything a look may find changed, with what that is worth.
    [[nodiscard]] std::vector<Wanted> whatToLookAt(const PlanningContext& context) const
    {
        const WorldSnapshot& world = *context.world;
        std::vector<Wanted>  wanted;
        const auto           want = [&](LookKey             key,
                              const MappedObject& object,
                              const Footprint&    box,
                              double              height,
                              double              worth) {
            const auto looks = looks_.find(key);
            if (worth > 0.0 && (looks == looks_.end() || looks->second.size() < kMostLooks))
            {
                wanted.push_back({ .key    = key,
                                             .object = &object,
                                             .at     = { box.centre.x(), box.centre.y(), height },
                                             .reach  = 0.5 * box.size.maxCoeff(),
                                             .worth  = worth });
            }
        };
        for (const auto& pointer : world.objects)
        {
            const MappedObject& object = *pointer;
            if (!world.confirmed(object) || !object.held_by.empty() || !object.removed_by.empty())
            {
                continue;
            }
            const double matters  = importanceOf(object);
            const double belief   = object.existence.probability(context.now_s);
            const auto   long_ago = [&](double seen_s) {
                return verify_unseen_s_ > 0.0 && context.now_s - seen_s >= verify_unseen_s_;
            };
            if (world.shown(object))
            {
                const Footprint box    = world.footprintOf(object);
                const bool      like   = likeElsewhere(world, object);
                const double    change = std::max(1.0 - belief, like ? kLikeElsewhere : 0.0);
                if (belief < verify_below_ || like || long_ago(object.last_seen))
                {
                    want(
                        { object.id, 0 },
                        object,
                        box,
                        0.5 * (object.z_min + object.z_max),
                        matters * change);
                }
                const std::optional<double> added = addedOn(context, object);
                if (added && (*added > 1.0 - verify_below_ || long_ago(object.last_seen)))
                {
                    want({ object.id, 1 }, object, box, object.top, *added);
                }
            }
            for (const LikelyPlace& at : likelyPlaces(
                     object.expected,
                     object.box(),
                     belief,
                     context.now_s,
                     *context.expectation))
            {
                // By where it stands in the object's own list: how likely each is changes with looks.
                const ExpectedPlace& place = *at.place;
                const auto number = 2 + static_cast<int>(at.place - object.expected.data());
                if (place.room.empty() && at.share >= kLeastShare)
                {
                    want(
                        { object.id, number },
                        object,
                        place.box,
                        0.5 * (place.z_min + place.z_max),
                        matters * at.share);
                }
            }
        }
        return wanted;
    }

    /// Whether this patrol has looked at @p key from about @p spot.
    [[nodiscard]] bool lookedFrom(LookKey key, const Eigen::Vector2d& spot) const
    {
        const auto looks = looks_.find(key);
        return looks != looks_.end() &&
               std::ranges::any_of(looks->second, [&](const Eigen::Vector2d& other) {
                   return (other - spot).norm() < kOtherStandM;
               });
    }

    /// Whether nothing but the thing's own surroundings stands between @p spot and @p wanted: no
    /// wall and nothing outside every room.
    [[nodiscard]] static bool
    inSight(const WorldSnapshot& world, const Eigen::Vector2d& spot, const Wanted& wanted)
    {
        constexpr double      kAroundM = 0.2;
        const cv::Mat&        labels   = world.rooms->labels();
        const Eigen::Vector2d way      = wanted.at.head<2>() - spot;
        const double          length   = way.norm();
        const double          open_to  = length - wanted.reach - kAroundM;
        const double          step     = world.geometry.resolution;
        const int             steps    = static_cast<int>(std::ceil(open_to / step));
        for (int n = 0; n < steps; ++n)
        {
            const Eigen::Vector2d at   = spot + (way * (n * step / length));
            const CellIndex       cell = world.geometry.toCell(at.x(), at.y());
            if (!world.geometry.contains(cell) || labels.at<int>(cell.y, cell.x) == 0)
            {
                return false;
            }
        }
        return true;
    }

    /// The stand and heading with the most worth in view per second of walking and looking; nothing
    /// when none shows any of it.
    [[nodiscard]] std::optional<Look> bestLook(
        const PlanningContext& context, const TravelField& field,
        const std::vector<Wanted>& wanted) const
    {
        const WorldSnapshot& world    = *context.world;
        const GridGeometry&  geometry = world.geometry;
        const PlannerParams& planner  = context.planner->params();
        const int            stride   = std::max(
            1,
            static_cast<int>(std::lround(planner.candidate_spacing / geometry.resolution)));
        const int reach_cells = static_cast<int>(std::ceil(look_range_m_ / geometry.resolution));
        // Around each thing, the stands of one lattice that may see it: those of several things are
        // the same ones.
        std::map<int, std::vector<std::size_t>> stands;
        for (std::size_t n = 0; n < wanted.size(); ++n)
        {
            const CellIndex middle = geometry.toCell(wanted[n].at.x(), wanted[n].at.y());
            const auto      first  = [stride](int low) {
                return ((std::max(low, 0) + stride - 1) / stride) * stride;
            };
            for (int y = first(middle.y - reach_cells);
                 y <= std::min(middle.y + reach_cells, geometry.height - 1);
                 y += stride)
            {
                for (int x = first(middle.x - reach_cells);
                     x <= std::min(middle.x + reach_cells, geometry.width - 1);
                     x += stride)
                {
                    const Eigen::Vector2d spot(geometry.centreX(x), geometry.centreY(y));
                    if ((spot - wanted[n].at.head<2>()).norm() < look_range_m_ &&
                        !lookedFrom(wanted[n].key, spot) &&
                        field.standable(spot.x(), spot.y(), planner.standClearance()) &&
                        inSight(world, spot, wanted[n]))
                    {
                        stands[geometry.index(CellIndex{ x, y })].push_back(n);
                    }
                }
            }
        }
        std::optional<Look> best;
        for (const auto& [index, near] : stands)
        {
            const CellIndex       cell{ index % geometry.width, index / geometry.width };
            const Eigen::Vector2d spot(geometry.centreX(cell.x), geometry.centreY(cell.y));
            const double          seconds = (field.travelTo(index) / planner.travel_speed) +
                                   planner.dwell_time + planner.goal_overhead;
            for (int turn = 0; turn < planner.heading_count; ++turn)
            {
                const double heading = std::remainder(
                    2.0 * std::numbers::pi * turn / planner.heading_count,
                    2.0 * std::numbers::pi);
                Look look{ .spot = spot, .heading = heading, .rate = 0.0, .shows = {} };
                for (const std::size_t n : near)
                {
                    double view = 0.0;
                    for (const CameraModel& camera : context.planner->cameras())
                    {
                        view = std::max(
                            view,
                            viewOf(camera, spot, heading, wanted[n].at, look_range_m_));
                    }
                    if (view >= kLeastView)
                    {
                        look.rate += view * wanted[n].worth / seconds;
                        look.shows.push_back(n);
                    }
                }
                if (!look.shows.empty() && (!best || look.rate > best->rate))
                {
                    best = std::move(look);
                }
            }
        }
        if (best)
        {
            std::ranges::sort(best->shows, std::ranges::greater{}, [&](std::size_t n) {
                return wanted[n].worth;
            });
        }
        return best;
    }

    /// The viewpoint of @p look, which counts as one for all it shows.
    [[nodiscard]] Plan
    lookAt(const PlanningContext& context, const Look& look, const std::vector<Wanted>& wanted)
    {
        for (const std::size_t n : look.shows)
        {
            looks_[wanted[n].key].push_back(look.spot);
        }
        const Wanted&       most   = wanted[look.shows.front()];
        const MappedObject& object = *most.object;
        Plan                plan{ PlanStatus::kViewpoint,
                   context.planner->glance(look.spot.x(), look.spot.y(), look.heading),
                                  {} };
        plan.viewpoint.kind   = ViewpointKind::kReverify;
        plan.viewpoint.target = object.id;
        const std::string what =
            most.key.second == 0 ? std::format(
                                       "{}, believed at {:.2f} and last seen {:.0f} s ago",
                                       objectId(object.id),
                                       object.existence.probability(context.now_s),
                                       context.now_s - object.last_seen) :
            most.key.second == 1 ? std::format("the top of {}", objectId(object.id)) :
                                   std::format("a place {} may be at", objectId(object.id));
        plan.reason = look.shows.size() == 1 ?
                          std::format("a look at {}", what) :
                          std::format("a look at {} and {} more", what, look.shows.size() - 1);
        return plan;
    }

    /// The nearest room not looked around this patrol whose floor was seen well within the coverage
    /// map's max_age_s, and verify_unseen_s when that is set, on less than fresh_floor_share of it.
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

    double                                          verify_below_;
    double                                          verify_unseen_s_;
    double                                          look_range_m_;
    double                                          additions_mean_h_;
    double                                          budget_s_;
    double                                          fresh_floor_share_;
    int                                             look_headings_;
    std::map<std::string, double, std::less<>>      importance_;  // By label; 1 for the others.
    std::map<LookKey, std::vector<Eigen::Vector2d>> looks_;       // This patrol's stands for each.
    std::set<std::string> looked_round_;  // Rooms looked around this patrol.
    std::optional<double> began_s_;       // When this patrol did.
};

}  // namespace

std::unique_ptr<ExplorationStrategy> makeReverify(const Params& params)
{
    return std::make_unique<ReverifyStrategy>(params);
}

}  // namespace canopy::detail
