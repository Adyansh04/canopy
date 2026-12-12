/**
 * @file registry.cpp
 * @brief The built-in exploration strategies, by type name.
 */

#include "canopy/strategies/detail/builtin_strategies.hpp"
#include "canopy/strategies/exploration_strategy.hpp"

namespace canopy
{

void registerBuiltinStrategies(StrategyRegistry& registry)
{
    registry.add("frontier", detail::makeFrontier);
    registry.add("coverage", detail::makeCoverage);
    registry.add("two_pass", detail::makeTwoPass);
    registry.add("room_by_room", detail::makeRoomByRoom);
    registry.add("target_search", detail::makeTargetSearch);
    registry.add("reverify", detail::makeReverify);
}

}  // namespace canopy
