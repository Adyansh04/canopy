/**
 * @file service_nodes.cpp
 * @brief Ports, requests and answers of the nodes that call canopy's services.
 */

#include <behaviortree_cpp/decorators/loop_node.h>

#include <algorithm>
#include <canopy_msgs/msg/object_event.hpp>
#include <cmath>
#include <deque>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "canopy_behaviors/nodes.hpp"

namespace canopy_behaviors
{

NextViewpoint::NextViewpoint(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : ServiceNode(name, config, std::move(ros))
{}

BT::PortsList NextViewpoint::providedPorts()
{
    return basicPorts(
        "/canopy/next_viewpoint",
        {
            BT::InputPort<std::string>(
                "strategy",
                "",
                "canopy's strategy, such as room_by_room; empty for its default."),
            BT::InputPort<std::string>(
                "target",
                "",
                "What target_search looks for, such as mug; empty to explore."),
            BT::InputPort<std::string>(
                "robot",
                "",
                "The robot to plan for when canopy serves several; empty with one."),
            BT::InputPort<std::string>(
                "keep_to_room",
                "",
                "A room id for strategies that keep to one room."),
            BT::InputPort<double>(
                "retry_s",
                1.0,
                "How long to wait before asking again while canopy cannot plan, s."),
            BT::OutputPort<geometry_msgs::msg::PoseStamped>(
                "goal",
                "Where to stand, facing the first heading."),
            BT::OutputPort<BT::SharedQueue<double>>(
                "headings",
                "Map-frame yaws to face in turn, rad."),
            BT::OutputPort<int>("viewpoint_id", "For ReportViewpoint."),
            BT::OutputPort<std::string>("room_id", "The room the viewpoint stands in."),
            BT::OutputPort<std::string>(
                "kind",
                "What it is for: frontier, coverage, look_around, verify or reverify."),
            BT::OutputPort<std::string>(
                "target_id",
                "The object a verify look is about, or a search's find when done; empty for none."),
            BT::OutputPort<std::string>("outcome", "viewpoint, stuck, done or error."),
        });
}

std::string NextViewpoint::fill(Request& request)
{
    request.strategy = getInput<std::string>("strategy").value_or("");
    request.target   = getInput<std::string>("target").value_or("");
    request.robot    = getInput<std::string>("robot").value_or("");
    request.room_id  = getInput<std::string>("keep_to_room").value_or("");
    // Until canopy answers: giving up on a service that never does, or only asks to wait, is an
    // error to the tree, not a finished exploration.
    setOutput("outcome", std::string("error"));
    return {};
}

BT::NodeStatus NextViewpoint::judge(const Response& response)
{
    setOutput("message", response.message);
    setOutput("target_id", response.target_id);
    switch (response.status)
    {
        case Response::STATUS_VIEWPOINT:
        {
            setOutput("goal", response.pose);
            setOutput(
                "headings",
                std::make_shared<std::deque<double>>(
                    response.headings.begin(),
                    response.headings.end()));
            setOutput("viewpoint_id", static_cast<int>(response.viewpoint_id));
            setOutput("room_id", response.room_id);
            setOutput("kind", response.kind);
            setOutput("outcome", std::string("viewpoint"));
            return BT::NodeStatus::SUCCESS;
        }
        case Response::STATUS_STUCK:
            RCLCPP_WARN(
                ros().logging->get_logger(),
                "[%s] %s",
                name().c_str(),
                response.message.c_str());
            setOutput("outcome", std::string("stuck"));
            return BT::NodeStatus::SUCCESS;
        case Response::STATUS_DONE:
            RCLCPP_INFO(
                ros().logging->get_logger(),
                "[%s] done: %s",
                name().c_str(),
                response.message.c_str());
            setOutput("outcome", std::string("done"));
            setFailureText("done: " + response.message);
            return BT::NodeStatus::FAILURE;
        case Response::STATUS_UNAVAILABLE:
            waitingFor(response.message);
            return BT::NodeStatus::RUNNING;
        default:
            setOutput("outcome", std::string("error"));
            return fail(response.message);
    }
}

NextViewpoint::Clock::duration NextViewpoint::retryAfter() const
{
    // Floored so a zero or NaN does not hammer the service.
    const double retry_s = std::max(0.1, getInput<double>("retry_s").value_or(1.0));
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(retry_s));
}

ReportViewpoint::ReportViewpoint(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : ServiceNode(name, config, std::move(ros))
{}

BT::PortsList ReportViewpoint::providedPorts()
{
    return basicPorts(
        "/canopy/report_viewpoint",
        { BT::InputPort<int>("viewpoint_id", "NextViewpoint's viewpoint_id."),
          BT::InputPort<bool>("reached", "Whether the robot stood there and looked.") });
}

std::string ReportViewpoint::fill(Request& request)
{
    const auto id      = getInput<int>("viewpoint_id");
    const auto reached = getInput<bool>("reached");
    if (!id || *id < 0 || !reached)
    {
        return "needs viewpoint_id and reached";
    }
    request.viewpoint_id = static_cast<std::uint32_t>(*id);
    request.reached      = *reached;
    return {};
}

BT::NodeStatus ReportViewpoint::judge(const Response& /*response*/)
{
    return BT::NodeStatus::SUCCESS;
}

FindObjects::FindObjects(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : ServiceNode(name, config, std::move(ros))
{}

BT::PortsList FindObjects::providedPorts()
{
    return basicPorts(
        "/canopy/find_objects",
        {
            BT::InputPort<std::string>("query", "What to find, such as mug."),
            BT::InputPort<std::string>("room", "", "A room's id or name to keep to; empty for any."),
            BT::InputPort<std::string>(
                "relation",
                "",
                "on, in or under, with relation_object_id; empty for none."),
            BT::InputPort<std::string>(
                "relation_object_id",
                "",
                "The object the relation is to, such as O9."),
            BT::OutputPort<std::string>("object_id", "The best match's id."),
            BT::OutputPort<std::vector<std::string>>("object_ids", "Every match's id, best first."),
        });
}

std::string FindObjects::fill(Request& request)
{
    request.query              = getInput<std::string>("query").value_or("");
    request.room               = getInput<std::string>("room").value_or("");
    request.relation           = getInput<std::string>("relation").value_or("");
    request.relation_object_id = getInput<std::string>("relation_object_id").value_or("");
    return {};
}

BT::NodeStatus FindObjects::judge(const Response& response)
{
    setOutput("message", response.message);
    std::vector<std::string> ids;
    ids.reserve(response.objects.size());
    for (const auto& object : response.objects)
    {
        ids.push_back(object.id);
    }
    setOutput("object_id", ids.empty() ? std::string() : ids.front());
    setOutput("object_ids", ids);
    if (!response.found || ids.empty())
    {
        setFailureText(response.message.empty() ? "nothing matches" : response.message);
        return BT::NodeStatus::FAILURE;
    }
    return BT::NodeStatus::SUCCESS;
}

GetApproachPose::GetApproachPose(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : ServiceNode(name, config, std::move(ros))
{}

BT::PortsList GetApproachPose::providedPorts()
{
    return basicPorts(
        "/canopy/get_approach_pose",
        {
            BT::InputPort<std::string>(
                "target",
                "An object's id or name, or a room's, such as O12, mug or kitchen."),
            BT::InputPort<std::string>("room", "", "A room to keep to; empty for any."),
            BT::InputPort<double>("standoff", 0.0, "From the object's edge, m; 0 for canopy's."),
            BT::InputPort<std::string>(
                "robot",
                "",
                "Which of the robots sharing the map is to stand there; empty for the first."),
            BT::OutputPort<geometry_msgs::msg::PoseStamped>("pose", "Where to stand."),
            BT::OutputPort<std::string>("target_id", "The object or room it stands at."),
        });
}

std::string GetApproachPose::fill(Request& request)
{
    request.target   = getInput<std::string>("target").value_or("");
    request.room     = getInput<std::string>("room").value_or("");
    request.standoff = static_cast<float>(getInput<double>("standoff").value_or(0.0));
    request.robot    = getInput<std::string>("robot").value_or("");
    return request.target.empty() ? "needs a target" : std::string();
}

BT::NodeStatus GetApproachPose::judge(const Response& response)
{
    setOutput("message", response.message);
    if (!response.success)
    {
        setFailureText(response.message);
        return BT::NodeStatus::FAILURE;
    }
    setOutput("pose", response.pose);
    setOutput("target_id", response.target_id);
    return BT::NodeStatus::SUCCESS;
}

LookNow::LookNow(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : ServiceNode(name, config, std::move(ros))
{}

BT::PortsList LookNow::providedPorts()
{
    return basicPorts(
        "/canopy/look_now",
        {
            BT::InputPort<std::string>(
                "robot",
                "",
                "The robot that looks when canopy serves several; empty with one."),
            BT::InputPort<std::vector<std::string>>(
                "cameras",
                "",
                "The cameras to look through, such as head;chest; empty for all."),
            BT::InputPort<std::vector<std::string>>(
                "also",
                "",
                "Words to look for besides the detector's own list, such as toy robot;tea tin."),
            BT::InputPort<bool>("save", true, "Write the world to disk once it has looked."),
            BT::OutputPort<std::vector<std::string>>("object_ids", "The objects it saw."),
            BT::OutputPort<std::vector<std::string>>("appeared", "Those new to the world."),
            BT::OutputPort<std::vector<std::string>>("moved", "Those found somewhere else."),
            BT::OutputPort<std::vector<std::string>>(
                "gone",
                "Those no longer where they were: missing or removed."),
        });
}

std::string LookNow::fill(Request& request)
{
    const auto words = [this](const std::string& port) {
        auto list = getInput<std::vector<std::string>>(port).value_or(std::vector<std::string>{});
        std::erase(list, std::string());
        return list;
    };
    request.robot   = getInput<std::string>("robot").value_or("");
    request.cameras = words("cameras");
    request.also    = words("also");
    request.save    = getInput<bool>("save").value_or(true);
    // canopy gives up a little earlier than the node, so that its reason gets here.
    request.timeout_s =
        static_cast<float>(std::max(1.0, getInput<double>("timeout_s").value_or(30.0) - 2.0));
    return {};
}

BT::NodeStatus LookNow::judge(const Response& response)
{
    using Event = canopy_msgs::msg::ObjectEvent;
    std::vector<std::string> seen;
    for (const auto& object : response.objects)
    {
        seen.push_back(object.id);
    }
    const auto happened = [&response](std::initializer_list<std::string_view> kinds) {
        std::vector<std::string> ids;
        for (const Event& event : response.events)
        {
            if (std::ranges::find(kinds, event.kind) != kinds.end() &&
                std::ranges::find(ids, event.id) == ids.end())
            {
                ids.push_back(event.id);
            }
        }
        return ids;
    };
    setOutput("object_ids", seen);
    setOutput("appeared", happened({ "appeared" }));
    setOutput("moved", happened({ "moved" }));
    setOutput("gone", happened({ "missing", "removed" }));
    setOutput("message", response.message);
    return response.success ? BT::NodeStatus::SUCCESS : fail(response.message);
}

ReportPicked::ReportPicked(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : ServiceNode(name, config, std::move(ros))
{}

BT::PortsList ReportPicked::providedPorts()
{
    return basicPorts(
        "/canopy/report_handling",
        {
            BT::InputPort<std::string>("hand_frame", "The hand's TF frame, such as left_palm."),
            BT::InputPort<std::string>("object_id", "", "Its id in the world, such as O12."),
            BT::InputPort<std::string>(
                "words",
                "",
                "What it is, such as toy robot, for when the world has no such id."),
            BT::InputPort<std::string>(
                "robot",
                "",
                "The robot when canopy serves several; empty with one."),
            BT::OutputPort<std::string>("world_id", "Its id in the world."),
        });
}

std::string ReportPicked::fill(Request& request)
{
    request.action     = Request::PICKED;
    request.hand_frame = getInput<std::string>("hand_frame").value_or("");
    request.object_id  = getInput<std::string>("object_id").value_or("");
    request.words      = getInput<std::string>("words").value_or("");
    request.robot      = getInput<std::string>("robot").value_or("");
    if (request.hand_frame.empty())
    {
        return "needs a hand_frame";
    }
    return request.object_id.empty() && request.words.empty() ? "needs an object_id or words" :
                                                                std::string();
}

BT::NodeStatus ReportPicked::judge(const Response& response)
{
    setOutput("message", response.message);
    setOutput("world_id", response.object_id);
    return response.success ? BT::NodeStatus::SUCCESS : fail(response.message);
}

ReportPlaced::ReportPlaced(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : ServiceNode(name, config, std::move(ros))
{}

BT::PortsList ReportPlaced::providedPorts()
{
    return basicPorts(
        "/canopy/report_handling",
        {
            BT::InputPort<std::string>("hand_frame", "The hand's TF frame, such as left_palm."),
            BT::InputPort<bool>(
                "lost",
                false,
                "The hand no longer holds it and nobody knows where it went."),
            BT::InputPort<std::string>(
                "robot",
                "",
                "The robot when canopy serves several; empty with one."),
            BT::OutputPort<std::string>("world_id", "Its id in the world."),
        });
}

std::string ReportPlaced::fill(Request& request)
{
    request.action     = getInput<bool>("lost").value_or(false) ? Request::LOST : Request::PLACED;
    request.hand_frame = getInput<std::string>("hand_frame").value_or("");
    request.robot      = getInput<std::string>("robot").value_or("");
    return request.hand_frame.empty() ? "needs a hand_frame" : std::string();
}

BT::NodeStatus ReportPlaced::judge(const Response& response)
{
    setOutput("message", response.message);
    setOutput("world_id", response.object_id);
    return response.success ? BT::NodeStatus::SUCCESS : fail(response.message);
}

WorldTrigger::WorldTrigger(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : ServiceNode(name, config, std::move(ros))
{}

BT::PortsList WorldTrigger::portsFor(const std::string& default_service)
{
    return basicPorts(default_service, {});
}

std::string WorldTrigger::fill(Request& /*request*/) { return {}; }

BT::NodeStatus WorldTrigger::judge(const Response& response)
{
    setOutput("message", response.message);
    return response.success ? BT::NodeStatus::SUCCESS : fail(response.message);
}

}  // namespace canopy_behaviors
