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
    // Those that leave do so the sooner the more stay, so that of all of them as many leave at
    // first as mean_life_s says.
    const double leaving = 1.0 - prior.staying;
    const double life_s  = std::max(prior.mean_life_s * leaving, 1e-9);
    return prior.staying + (leaving * std::exp(-std::max(0.0, to - from) / life_s));
}

}  // namespace

ExistenceBelief::ExistenceBelief(SurvivalPrior prior, double created)
  : prior_(prior)
  , updated_(created)
  , last_detected_(created)
  , last_absent_(created - 1.0)
  , first_absent_(last_absent_)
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
    // By stamp, as sources arrive a little out of order: a detection older than the last absence
    // leaves that absence standing, and an absence older than the last detection is no miss since.
    if (detected)
    {
        misses_since_detected_ = stamp >= last_absent_ ? 0 : misses_since_detected_;
        last_detected_         = std::max(last_detected_, stamp);
    }
    else
    {
        if (stamp > last_detected_)
        {
            first_absent_ = misses_since_detected_ == 0 ? stamp : std::min(first_absent_, stamp);
            ++misses_since_detected_;
        }
        last_absent_ = std::max(last_absent_, stamp);
    }
}

void ExistenceBelief::doubt(double most, double now)
{
    probability_ = std::min(probability(now), most);
    updated_     = std::max(updated_, now);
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
    belief.first_absent_ =
        state.first_absent > state.last_detected ? state.first_absent : state.last_absent;
    belief.misses_since_detected_ = belief.missedSinceDetected() ? 1 : 0;
    return belief;
}

}  // namespace canopy
