/**
 * @file viewpoints.cpp
 * @brief The exploration services: the next viewpoint, its report, and second looks at glimpses.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numbers>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{

using detail::poseOf;

void WorldModelNode::endSecondLook()
{
    second_look_spot_.reset();
    for (CameraFeed& camera : cameras_)
    {
        camera.force_keyframe = false;
    }
}

bool WorldModelNode::atSecondLook(double stamp) const
{
    const auto base = mapFrom(base_frame_, rclcpp::Time(static_cast<std::int64_t>(stamp * 1e9)));
    return second_look_spot_ && base &&
           (base->translation().head<2>() - *second_look_spot_).norm() <=
               second_look_limits_.same_spot_m;
}

void WorldModelNode::onNextViewpoint(
    const canopy_msgs::srv::NextViewpoint::Request::SharedPtr&  request,
    const canopy_msgs::srv::NextViewpoint::Response::SharedPtr& response)
{
    using Response   = canopy_msgs::srv::NextViewpoint::Response;
    const auto robot = robotPose();
    if (cells_.empty() || !robot)
    {
        response->status  = Response::STATUS_UNAVAILABLE;
        response->message = cells_.empty() ? "no map yet" : "no robot pose on TF yet";
        return;
    }
    if (map_changed_)
    {
        resegment();
    }
    const bool frontier = request->mode == canopy_msgs::srv::NextViewpoint::Request::MODE_FRONTIER;
    // The camera pass predicts what each camera will see, so it waits for their real mounts.
    if (!frontier && std::ranges::none_of(cameras_, [](const CameraFeed& camera) {
            return camera.model.has_value();
        }))
    {
        response->status  = Response::STATUS_UNAVAILABLE;
        response->message = "no camera mount on TF yet";
        return;
    }
    const auto               started = std::chrono::steady_clock::now();
    std::optional<Viewpoint> look    = frontier ? std::nullopt : secondLook(*robot);
    if (!look)
    {
        endSecondLook();
    }
    Plan plan = look     ? Plan{ PlanStatus::kViewpoint, std::move(*look), {} } :
                frontier ? planner_.nextFrontier(plan_cells_, geometry_, *robot) :
                           planner_.nextCoverage(coverage_, rooms_.labels(), *robot, plan_cells_);
    // The frontier pass leaves corners of the map too small to walk to, behind a wardrobe or in a
    // notch of a room, and the camera pass maps most of them on its way: the rest get a look.
    if (!frontier && plan.status == PlanStatus::kDone)
    {
        Plan pocket =
            planner_.nextPocketLook(plan_cells_, floorPlan() != kUnknown, geometry_, *robot);
        if (pocket.status == PlanStatus::kViewpoint)
        {
            RCLCPP_INFO(
                get_logger(),
                "looking into a pocket of unknown from (%.2f, %.2f), %.0f cells of its edge "
                "unknown; %s",
                pocket.viewpoint.x,
                pocket.viewpoint.y,
                pocket.viewpoint.gain,
                pocket.reason.c_str());
            plan = std::move(pocket);
        }
        else if (pocket.status == PlanStatus::kDone)
        {
            plan.reason += "; " + pocket.reason;
        }
    }
    const auto   took    = std::chrono::steady_clock::now() - started;
    const double took_ms = std::chrono::duration<double, std::milli>(took).count();
    plan_timing_.record(took);

    response->message = plan.reason;
    switch (plan.status)
    {
        case PlanStatus::kDone:
            response->status = Response::STATUS_DONE;
            RCLCPP_INFO(
                get_logger(),
                "%s done: %s",
                frontier ? "frontier" : "coverage",
                plan.reason.c_str());
            dirty_ = true;
            heading_to_.reset();
            return;
        case PlanStatus::kUnavailable:
            response->status = Response::STATUS_UNAVAILABLE;
            return;
        case PlanStatus::kStuck:
            response->status = Response::STATUS_STUCK;
            RCLCPP_WARN(get_logger(), "%s", plan.reason.c_str());
            return;
        case PlanStatus::kViewpoint:
            break;
    }
    const Viewpoint& viewpoint     = plan.viewpoint;
    heading_to_                    = viewpoint;
    response->status               = Response::STATUS_VIEWPOINT;
    response->viewpoint_id         = viewpoint.id;
    response->pose.header.frame_id = map_frame_;
    response->pose.header.stamp    = now();
    response->pose.pose            = poseOf(
        viewpoint.x,
        viewpoint.y,
        0.0,
        viewpoint.headings.empty() ? 0.0 : viewpoint.headings.front());
    for (const double heading : viewpoint.headings)
    {
        response->headings.push_back(static_cast<float>(heading));
    }
    if (const Room* room = rooms_.byLabel(rooms_.labelAt(viewpoint.x, viewpoint.y)))
    {
        response->room_id = room->id;
    }
    response->expected_gain = static_cast<float>(viewpoint.gain);
    // The mapped area rides along, as the frontier pass's stopping rule counts it, and what became
    // of the detector's masks on the way here.
    RCLCPP_INFO(
        get_logger(),
        "viewpoint %u at (%.2f, %.2f), %zu headings, gain %.0f, cost %.1f s, planned in %.0f ms, "
        "%.1f m2 mapped; since the last: %d keyframes, %d still frames turning; mask frames %d "
        "used, %d moving, %d without "
        "depth, %d without pose, %d dropped; work ms mean/max (count): depth %.1f/%.1f (%d), "
        "masks %.1f/%.1f (%d), cloud %.1f/%.1f (%d), state %.1f/%.1f (%d)",
        viewpoint.id,
        viewpoint.x,
        viewpoint.y,
        viewpoint.headings.size(),
        viewpoint.gain,
        viewpoint.cost,
        took_ms,
        cv::countNonZero(cells_ != kUnknown) * geometry_.resolution * geometry_.resolution,
        keyframes_taken_,
        views_moving_,
        mask_tally_.used,
        mask_tally_.moving,
        mask_tally_.no_depth,
        mask_tally_.no_pose,
        mask_tally_.dropped,
        depth_timing_.since_viewpoint.mean() * 1e3,
        depth_timing_.since_viewpoint.max() * 1e3,
        static_cast<int>(depth_timing_.since_viewpoint.count()),
        mask_timing_.since_viewpoint.mean() * 1e3,
        mask_timing_.since_viewpoint.max() * 1e3,
        static_cast<int>(mask_timing_.since_viewpoint.count()),
        cloud_timing_.since_viewpoint.mean() * 1e3,
        cloud_timing_.since_viewpoint.max() * 1e3,
        static_cast<int>(cloud_timing_.since_viewpoint.count()),
        state_timing_.since_viewpoint.mean() * 1e3,
        state_timing_.since_viewpoint.max() * 1e3,
        static_cast<int>(state_timing_.since_viewpoint.count()));
    mask_tally_      = {};
    depth_tally_     = {};
    keyframes_taken_ = 0;
    views_moving_    = 0;
    depth_timing_.since_viewpoint.reset();
    mask_timing_.since_viewpoint.reset();
    cloud_timing_.since_viewpoint.reset();
    state_timing_.since_viewpoint.reset();
    predicted_on_ = geometry_;
    visits_.push_back({ viewpoint.x, viewpoint.y, viewpoint.id, look.has_value(), std::nullopt });
}

std::optional<Viewpoint> WorldModelNode::secondLook(const Pose2D& robot)
{
    const double        stamp         = now().seconds();
    const MappedObject* best          = nullptr;
    double              best_distance = second_look_reach_;
    bool                prepared      = false;
    // Past confirm_s a glimpse is dropped whatever a look shows.
    const auto due = [&](const MappedObject& object) {
        return !looked_again_.contains(object.id) &&
               stamp - object.first_seen <= objects_.params().confirm_s;
    };
    for (const MappedObject* object : objects_.glimpses())
    {
        if (!due(*object))
        {
            continue;
        }
        const double distance =
            std::hypot(object->seen_from.x() - robot.x, object->seen_from.y() - robot.y);
        if (distance > best_distance)
        {
            continue;
        }
        // Only where a viewpoint may stand, reached over traversable floor: the map may have grown
        // around the spot since, and a stop inside an obstacle's inflation leaves Nav2 no way out.
        if (!prepared)
        {
            reach_.compute(
                plan_cells_,
                geometry_,
                planner_.params().walkClearance(),
                robot.x,
                robot.y);
            prepared = true;
        }
        if (!reach_.standable(
                object->seen_from.x(),
                object->seen_from.y(),
                planner_.params().standClearance()))
        {
            // Never looked at again, a glimpse is dropped at confirm_s: say why it was passed over.
            RCLCPP_INFO(
                get_logger(),
                "No second look at object %d: where it was seen from is no longer a "
                "place to stand",
                object->id);
            continue;
        }
        best          = object;
        best_distance = distance;
    }
    if (best == nullptr)
    {
        return std::nullopt;
    }
    const Eigen::Vector2d spot = best->seen_from;
    std::vector<Glimpse>  candidates;
    for (const MappedObject* object : objects_.glimpses())
    {
        if (due(*object))
        {
            candidates.push_back({ .id         = object->id,
                                   .seen_from  = object->seen_from,
                                   .box_centre = object->box_centre });
        }
    }
    const GlimpseGroup group = groupGlimpses(candidates, spot, second_look_limits_);
    Viewpoint          view  = planner_.glance(spot.x(), spot.y(), 0.0);
    view.headings            = group.headings_rad;
    looked_again_.claim(view.id, group.ids);
    second_look_spot_ = spot;
    for (CameraFeed& camera : cameras_)
    {
        camera.force_keyframe = true;
    }
    RCLCPP_INFO(
        get_logger(),
        "second look at %zu glimpses seen from (%.2f, %.2f), %zu headings",
        group.ids.size(),
        spot.x(),
        spot.y(),
        view.headings.size());
    return view;
}

void WorldModelNode::onReportViewpoint(
    const canopy_msgs::srv::ReportViewpoint::Request::SharedPtr& request,
    const canopy_msgs::srv::ReportViewpoint::Response::SharedPtr& /*response*/)
{
    // What the stop delivered against what was predicted of it, before report() writes anything
    // off: a stop far short lost its frames to the stillness gate, the queue, or where it stood.
    const auto robot = robotPose();
    if (request->reached && robot && heading_to_ && heading_to_->id == request->viewpoint_id &&
        !heading_to_->predicted.empty() && predicted_on_ == geometry_)
    {
        // Seen of predicted, by kind: floor, faces, surfaces.
        const int                         count = static_cast<int>(geometry_.cellCount());
        std::array<std::array<int, 2>, 3> tally{};
        for (const int target : heading_to_->predicted)
        {
            const bool surface = target >= count;
            const auto kind    = surface ? 2 : coverage_.kind(target) == TargetKind::kFace ? 1 : 0;
            const bool missed =
                surface ? coverage_.surfacePending(target - count) : coverage_.pending(target);
            ++tally.at(kind).at(1);
            tally.at(kind).at(0) += static_cast<int>(!missed);
        }
        const double last =
            heading_to_->headings.empty() ? robot->yaw : heading_to_->headings.back();
        RCLCPP_INFO(
            get_logger(),
            "viewpoint %u reached: saw %d/%d floor, %d/%d faces, %d/%d surfaces predicted; depth "
            "frames %d used, %d moving, %d dropped, %d without pose; stopped %.2f m off, facing "
            "%.0f deg off the last heading",
            request->viewpoint_id,
            tally[0][0],
            tally[0][1],
            tally[1][0],
            tally[1][1],
            tally[2][0],
            tally[2][1],
            depth_tally_.used,
            depth_tally_.moving,
            depth_tally_.dropped,
            depth_tally_.no_pose,
            std::hypot(robot->x - heading_to_->x, robot->y - heading_to_->y),
            std::abs(std::remainder(robot->yaw - last, 2.0 * std::numbers::pi)) * 180.0 /
                std::numbers::pi);
    }
    planner_.report(coverage_, request->viewpoint_id, request->reached);
    looked_again_.settle(request->viewpoint_id, request->reached);
    if (heading_to_ && heading_to_->id == request->viewpoint_id)
    {
        endSecondLook();
    }
    const auto visit = std::ranges::find(visits_, request->viewpoint_id, &Visit::id);
    if (visit != visits_.end())
    {
        visit->reached = request->reached;
    }
    // The last heading's frame, after its dwell: a settled, unblurred look at the room.
    if (describe_ && request->reached)
    {
        storeRoomView();
    }
    dirty_ = true;
}

}  // namespace canopy
