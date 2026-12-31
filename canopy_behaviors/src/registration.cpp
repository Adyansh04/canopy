/**
 * @file registration.cpp
 * @brief canopy's tree nodes under their names in the trees.
 */

#include "canopy_behaviors/nodes.hpp"

namespace canopy_behaviors
{

void registerNodes(BT::BehaviorTreeFactory& factory, const std::optional<RosHandle>& ros)
{
    factory.registerNodeType<NextViewpoint>("NextViewpoint", ros);
    factory.registerNodeType<ReportViewpoint>("ReportViewpoint", ros);
    factory.registerNodeType<FindObjects>("FindObjects", ros);
    factory.registerNodeType<GetApproachPose>("GetApproachPose", ros);
    factory.registerNodeType<LookNow>("LookNow", ros);
    factory.registerNodeType<ReportPicked>("ReportPicked", ros);
    factory.registerNodeType<ReportPlaced>("ReportPlaced", ros);
    factory.registerNodeType<WithPace>("WithPace", ros);
    factory.registerNodeType<WorldTrigger>("SaveWorld", WorldTrigger::portsFor("/canopy/save"), ros);
    factory.registerNodeType<WorldTrigger>(
        "CleanUpWorld",
        WorldTrigger::portsFor("/canopy/clean_up"),
        ros);
    factory.registerNodeType<LookAround>("LookAround", ros);
    factory.registerNodeType<Dwell>("Dwell", ros);
}

}  // namespace canopy_behaviors
