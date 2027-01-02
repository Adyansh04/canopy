#ifndef CANOPY__STRATEGIES__EXPLORATION_STRATEGY_HPP_
#define CANOPY__STRATEGIES__EXPLORATION_STRATEGY_HPP_

/**
 * @file exploration_strategy.hpp
 * @brief How canopy chooses where to look next: a strategy plans each viewpoint from the world as
 *        the request found it.
 */

#include <Eigen/Core>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/objects/object_search.hpp"
#include "canopy/planning/approach_pose.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/registry/registry.hpp"
#include "canopy/strategies/room_claims.hpp"
#include "canopy/world/world_snapshot.hpp"

namespace canopy
{

/// What a strategy needs the node to prepare on its own thread before it plans.
struct StrategyNeeds
{
    bool cameras      = false;  ///< Predicts what the cameras see: waits for their mounts.
    bool second_looks = false;  ///< Takes a second look at glimpses when one is due.
    bool target       = false;  ///< Plans toward a named target: refused without one.
    bool finds        = false;  ///< Plans by what the last look found: waits for its detections.
};

/// A spot to look again from at glimpses waiting to be confirmed, and the headings to face.
struct SecondLookView
{
    Eigen::Vector2d     spot = Eigen::Vector2d::Zero();  ///< Map frame, m.
    std::vector<double> headings_rad;
};

/// What a plan is made from: the world as the request found it, prepared on the node's thread.
struct PlanningContext
{
    const WorldSnapshot*          world = nullptr;  ///< Not null.
    Pose2D                        robot;
    ViewpointPlanner*             planner  = nullptr;  ///< Not null: used on the planner's thread.
    CoverageMap*                  coverage = nullptr;  ///< A copy to plan on, when cameras is set.
    std::optional<SecondLookView> second_look;         ///< One due, when second_looks is set.
    cv::Mat                       floor_known;         ///< Floor the camera pass counts as mapped.
    std::string                   target;              ///< What a search looks for; may be empty.
    std::string                   room_id;             ///< The room to keep to; empty for any.
    double                        now_s = 0.0;  ///< The request's time, s: beliefs are read at it.
    const RoomTypeTable*          room_types  = nullptr;  ///< Not null: what rooms hold.
    const SearchParams*           search      = nullptr;  ///< Not null: how a target is matched.
    const ApproachParams*         approach    = nullptr;  ///< Not null: how to stand at things.
    const ExpectationParams*      expectation = nullptr;  ///< Not null: where else things may be.
    bool new_run = false;  ///< Nobody asked on for long: what the last run was at is given up.
    std::string robot_id;  ///< The robot asking; empty with one robot.
    RoomClaims* claims = nullptr;  ///< The robots' shared claims; null with one.
};

/// A search that looked all through some rooms for a target and did not find it.
struct VainSearch
{
    std::string              target;
    std::vector<int>         objects;        ///< The ids of what the target names on the map.
    std::vector<std::string> rooms;          ///< The rooms' ids.
    double                   since_s = 0.0;  ///< When it began.
};

/// What a strategy planned, and which of its passes did.
struct StrategyPlan
{
    Plan                      plan;
    bool                      used_second_look = false;  ///< The plan is the context's second look.
    std::string               pass;                    ///< The pass that planned it, for the logs.
    std::optional<VainSearch> in_vain = std::nullopt;  ///< Set when a search found nothing.
    /// What the cameras show from there decides what comes next: each takes two new frames of it,
    /// however lately it gave that view, and more while they show the viewpoint's target but not
    /// often enough to confirm it.
    bool decides = false;
};

/**
 * @class ExplorationStrategy
 * @brief Chooses the next viewpoint. Strategies are made at configure time from
 *        `strategy.<name>.*` and called on the planner's thread only.
 */
class ExplorationStrategy
{
public:
    ExplorationStrategy()                                      = default;
    ExplorationStrategy(const ExplorationStrategy&)            = delete;
    ExplorationStrategy& operator=(const ExplorationStrategy&) = delete;
    ExplorationStrategy(ExplorationStrategy&&)                 = delete;
    ExplorationStrategy& operator=(ExplorationStrategy&&)      = delete;
    virtual ~ExplorationStrategy()                             = default;

    /// What the node prepares for it before each plan.
    [[nodiscard]] virtual StrategyNeeds needs() const = 0;

    /**
     * @brief The next viewpoint.
     * @return kDone when the strategy has nothing left to look at, kUnavailable when it cannot
     *         plan yet, with the reason in the plan.
     */
    [[nodiscard]] virtual StrategyPlan next(PlanningContext& context) = 0;
};

using StrategyRegistry = Registry<ExplorationStrategy>;

/**
 * @brief Adds the built-in strategies: `frontier` (close the map under SLAM), `coverage` (make
 *        the cameras see what the map holds, with second looks and pockets), `two_pass`
 *        (frontiers until none is left, then coverage) and `room_by_room` (frontiers, then each
 *        room in turn: a look around, its camera viewpoints, on through the nearest doorway),
 *        `target_search` (look for one named thing, room by room) and `reverify` (a patrol that
 *        looks again at doubtful objects and at rooms not seen for long).
 */
void registerBuiltinStrategies(StrategyRegistry& registry);

}  // namespace canopy

#endif  // CANOPY__STRATEGIES__EXPLORATION_STRATEGY_HPP_
