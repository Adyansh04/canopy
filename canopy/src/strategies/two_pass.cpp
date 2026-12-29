/**
 * @file two_pass.cpp
 * @brief The frontier pass, the camera pass, and the two in turn.
 */

#include <memory>
#include <string>
#include <utility>

#include "canopy/strategies/detail/builtin_strategies.hpp"

namespace canopy::detail
{
namespace
{

/// Walks to frontiers until the map stops growing: SLAM closes the map.
class FrontierStrategy final : public ExplorationStrategy
{
public:
    [[nodiscard]] StrategyNeeds needs() const override { return {}; }

    [[nodiscard]] StrategyPlan next(PlanningContext& context) override
    {
        return { .plan = context.planner->nextFrontier(
                     context.world->plan,
                     context.world->geometry,
                     context.robot),
                 .used_second_look = false,
                 .pass             = "frontier" };
    }
};

/// Makes the cameras see what the map holds: second looks at glimpses first, then the coverage
/// plan, then the pockets of unknown the frontier pass left too small to walk to.
class CoverageStrategy final : public ExplorationStrategy
{
public:
    [[nodiscard]] StrategyNeeds needs() const override
    {
        return { .cameras = true, .second_looks = true };
    }

    [[nodiscard]] StrategyPlan next(PlanningContext& context) override
    {
        if (context.second_look)
        {
            return takeSecondLook(context, "coverage");
        }
        Plan plan = context.planner->nextCoverage(
            *context.coverage,
            context.world->rooms->labels(),
            context.robot,
            context.world->plan);
        if (plan.status == PlanStatus::kDone)
        {
            Plan pocket = context.planner->nextPocketLook(
                context.world->plan,
                context.floor_known,
                context.world->geometry,
                context.robot);
            if (pocket.status == PlanStatus::kViewpoint)
            {
                pocket.reason = "a pocket of unknown: " + pocket.reason;
                plan          = std::move(pocket);
            }
            else if (pocket.status == PlanStatus::kDone)
            {
                plan.reason += "; " + pocket.reason;
            }
        }
        return { .plan = std::move(plan), .used_second_look = false, .pass = "coverage" };
    }
};

/// Frontiers until none is left, then coverage; done, it starts over with frontiers.
class TwoPassStrategy final : public ExplorationStrategy
{
public:
    [[nodiscard]] StrategyNeeds needs() const override { return coverage_.needs(); }

    [[nodiscard]] StrategyPlan next(PlanningContext& context) override
    {
        if (!frontiers_done_)
        {
            StrategyPlan frontier = frontier_.next(context);
            if (frontier.plan.status != PlanStatus::kDone)
            {
                return frontier;
            }
            frontiers_done_ = true;
        }
        StrategyPlan coverage = coverage_.next(context);
        if (coverage.plan.status == PlanStatus::kDone)
        {
            frontiers_done_ = false;
        }
        return coverage;
    }

private:
    FrontierStrategy frontier_;
    CoverageStrategy coverage_;
    bool             frontiers_done_ = false;
};

}  // namespace

StrategyPlan takeSecondLook(const PlanningContext& context, std::string pass)
{
    const SecondLookView& due  = *context.second_look;
    Viewpoint             view = context.planner->glance(due.spot.x(), due.spot.y(), 0.0);
    view.headings              = due.headings_rad;
    view.kind                  = ViewpointKind::kVerify;
    return { .plan             = Plan{ PlanStatus::kViewpoint, std::move(view), {} },
             .used_second_look = true,
             .pass             = std::move(pass) };
}

std::unique_ptr<ExplorationStrategy> makeFrontier(const Params& /*params*/)
{
    return std::make_unique<FrontierStrategy>();
}

std::unique_ptr<ExplorationStrategy> makeCoverage(const Params& /*params*/)
{
    return std::make_unique<CoverageStrategy>();
}

std::unique_ptr<ExplorationStrategy> makeTwoPass(const Params& /*params*/)
{
    return std::make_unique<TwoPassStrategy>();
}

}  // namespace canopy::detail
