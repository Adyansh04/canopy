/**
 * @file existence_belief.cpp
 * @brief The persistence filter's update and query.
 */

#include "canopy/objects/existence_belief.hpp"

#include <algorithm>
#include <cmath>

namespace canopy
{
namespace
{

/// The share of a belief at @p from that survives to @p to under @p prior.
double survival(const SurvivalPrior& prior, double from, double to)
{
    return std::exp(-std::max(0.0, to - from) / std::max(prior.mean_life_s, 1e-9));
}

}  // namespace

ExistenceBelief::ExistenceBelief(SurvivalPrior prior, double created)
  : prior_(prior)
  , updated_(created)
  , last_detected_(created)
  , last_absent_(created - 1.0)
{}

void ExistenceBelief::observe(double stamp, bool detected, SensorReliability reliability)
{
    const double at    = std::max(stamp, updated_);
    const double prior = probability_ * survival(prior_, updated_, at);
    // The look's likelihood if the object is there, and if it is gone.
    const double if_there = detected ? 1.0 - reliability.p_miss : reliability.p_miss;
    const double if_gone  = detected ? reliability.p_false : 1.0 - reliability.p_false;
    const double evidence = (if_there * prior) + (if_gone * (1.0 - prior));
    probability_ = evidence > 0.0 ? std::clamp(if_there * prior / evidence, 0.0, 1.0) : prior;
    updated_     = at;
    if (detected)
    {
        last_detected_ = std::max(last_detected_, stamp);
    }
    else
    {
        last_absent_ = std::max(last_absent_, stamp);
    }
}

double ExistenceBelief::probability(double now) const
{
    return probability_ * survival(prior_, updated_, now);
}

ExistenceBelief ExistenceBelief::restored(SurvivalPrior prior, State state)
{
    ExistenceBelief belief(prior, state.updated);
    belief.probability_   = std::clamp(state.probability, 0.0, 1.0);
    belief.last_detected_ = state.last_detected;
    belief.last_absent_   = state.last_absent;
    return belief;
}

}  // namespace canopy
