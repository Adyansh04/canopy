#ifndef CANOPY__STRATEGIES__DETAIL__BUILTIN_STRATEGIES_HPP_
#define CANOPY__STRATEGIES__DETAIL__BUILTIN_STRATEGIES_HPP_

/**
 * @file builtin_strategies.hpp
 * @brief Factories of the built-in strategies, for registerBuiltinStrategies(). Not part of the
 *        public API.
 */

#include <memory>

#include "canopy/registry/params.hpp"
#include "canopy/strategies/exploration_strategy.hpp"

namespace canopy::detail
{

[[nodiscard]] std::unique_ptr<ExplorationStrategy> makeFrontier(const Params& params);
[[nodiscard]] std::unique_ptr<ExplorationStrategy> makeCoverage(const Params& params);
[[nodiscard]] std::unique_ptr<ExplorationStrategy> makeTwoPass(const Params& params);
[[nodiscard]] std::unique_ptr<ExplorationStrategy> makeRoomByRoom(const Params& params);
[[nodiscard]] std::unique_ptr<ExplorationStrategy> makeTargetSearch(const Params& params);
[[nodiscard]] std::unique_ptr<ExplorationStrategy> makeReverify(const Params& params);

}  // namespace canopy::detail

#endif  // CANOPY__STRATEGIES__DETAIL__BUILTIN_STRATEGIES_HPP_
