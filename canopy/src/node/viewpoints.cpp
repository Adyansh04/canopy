/**
 * @file viewpoints.cpp
 * @brief The exploration services: the next viewpoint, planned on the planner's thread, its
 *        report, and second looks at glimpses.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <memory>
#include <numbers>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/detail/tracing.hpp"
#include "canopy/node/world_model_node.hpp"
#include "canopy/objects/object_search.hpp"

namespace canopy
{
namespace
{

/// The name next_viewpoint answers @p kind with.
std::string kindName(ViewpointKind kind)
{
    using Response = canopy_msgs::srv::NextViewpoint::Response;
    switch (kind)
    {
        case ViewpointKind::kFrontier:
            return Response::KIND_FRONTIER;
        case ViewpointKind::kCoverage:
            return Response::KIND_COVERAGE;
        case ViewpointKind::kLookAround:
            return Response::KIND_LOOK_AROUND;
        case ViewpointKind::kVerify:
            return Response::KIND_VERIFY;
        case ViewpointKind::kReverify:
            return Response::KIND_REVERIFY;
    }
    return Response::KIND_COVERAGE;
}

}  // namespace

using detail::poseOf;

void WorldModelNode::planLook(
    std::size_t robot, const Viewpoint& viewpoint, LookRule rule, bool awaited)
{
    std::vector<std::size_t> cameras;
    for (const CameraFeed& camera : cameras_)
    {
        if (camera.robot == robot)
        {
            cameras.push_back(camera.place);
        }
    }
    robots_[robot].planned_look =
        PlannedLook{ .stop = StopLook(
                         { .at           = { viewpoint.x, viewpoint.y },
                           .headings_rad = viewpoint.headings,
                           .reach_m      = second_look_limits_.same_spot_m,
                           .turn_rad     = second_look_limits_.same_heading_rad },
                         Look(now().seconds(), cameras, rule)),
                     .target  = viewpoint.target,
                     .awaited = awaited };
}

Look* WorldModelNode::lookFrom(std::size_t robot, const std::optional<Eigen::Isometry3d>& base)
{
    std::optional<PlannedLook>& planned = robots_[robot].planned_look;
    return planned && base ? planned->stop.from(*base) : nullptr;
}

std::vector<std::size_t> WorldModelNode::stillLooking(std::size_t robot)
{
    std::vector<std::size_t> waiting;
    const auto base = mapFrom(robots_[robot].base_frame, builtin_interfaces::msg::Time());
    if (const Look* look = lookFrom(robot, base);
        look != nullptr && robots_[robot].planned_look->awaited)
    {
        waiting = look->waitingFor();
        std::erase_if(waiting, [this](std::size_t place) { return !cameras_[place].answers(); });
    }
    return waiting;
}

void WorldModelNode::onNextViewpoint(
    const std::shared_ptr<rmw_request_id_t>&                   header,
    const canopy_msgs::srv::NextViewpoint::Request::SharedPtr& request, bool waited)
{
    using Response           = canopy_msgs::srv::NextViewpoint::Response;
    const std::string& asked = request->strategy.empty() ? default_strategy_ : request->strategy;
    trace::planRequested(asked.c_str());
    const auto refuse = [&](std::uint8_t status, std::string message) {
        Response response;
        response.status  = status;
        response.message = std::move(message);
        next_viewpoint_srv_->send_response(*header, response);
        trace::planReplied(0, status);
    };
    if (!active())
    {
        refuse(Response::STATUS_UNAVAILABLE, "next_viewpoint: canopy is not active");
        return;
    }
    const auto asker = robotNamed(request->robot);
    if (!asker)
    {
        refuse(Response::STATUS_REFUSED, noRobot(request->robot));
        return;
    }
    const auto robot = robotPose(*asker);
    if (cells_.empty() || !robot)
    {
        refuse(
            Response::STATUS_UNAVAILABLE,
            cells_.empty() ? "no map yet" : "no robot pose on TF yet");
        return;
    }
    if (map_changed_)
    {
        resegment();
    }
    auto&      strategies = strategies_[*asker];
    const auto found      = strategies.find(asked);
    if (found == strategies.end())
    {
        std::string known;
        for (const auto& [name, unused] : strategies)
        {
            known += (known.empty() ? "" : ", ") + name;
        }
        refuse(Response::STATUS_REFUSED, std::format("no strategy '{}'; known: {}", asked, known));
        return;
    }
    robots_[*asker].pace.exploring(now().seconds());
    ExplorationStrategy& strategy = *found->second.strategy;
    const StrategyNeeds  needs    = strategy.needs();
    if (needs.target && request->target.empty())
    {
        refuse(Response::STATUS_REFUSED, std::format("{} needs a target", asked));
        return;
    }
    // The camera pass predicts what each camera will see, so it waits for their real mounts.
    if (needs.cameras && std::ranges::none_of(cameras_, [&](const CameraFeed& camera) {
            return camera.robot == *asker && camera.model.has_value();
        }))
    {
        refuse(Response::STATUS_UNAVAILABLE, "no camera mount on TF yet");
        return;
    }
    if (needs.finds && !waited)
    {
        // Who asks again has given up the last request.
        abandonPlans("asked again", asker);
        std::map<std::size_t, double> frames;
        for (const CameraFeed& camera : cameras_)
        {
            if (camera.robot == *asker && camera.awaitsDetections())
            {
                frames.emplace(camera.place, camera.kept_s);
            }
        }
        if (!frames.empty() || !stillLooking(*asker).empty())
        {
            waiting_plans_.push_back({ .header     = header,
                                       .request    = request,
                                       .robot      = *asker,
                                       .frames     = std::move(frames),
                                       .deadline_s = now().seconds() + look_timeout_s_ });
            return;
        }
    }
    // Nobody says when a run is given up: it is once the robot no longer counts as exploring.
    const double now_s   = now().seconds();
    const bool   new_run = now_s - std::exchange(found->second.asked_s, now_s) > pace_idle_s_;
    // The plan reads the world as it is now, journals replayed here included.
    publishSnapshot();
    PlanJob job{ .strategy         = &strategy,
                 .asker            = *asker,
                 .robot            = *robot,
                 .world            = world(),
                 .second_look      = std::nullopt,
                 .floor_known      = {},
                 .target           = request->target,
                 .room_id          = request->room_id,
                 .now_s            = now_s,
                 .new_run          = new_run,
                 .map_changed_s    = last_map_change_.seconds(),
                 .journals_applied = journals_applied_,
                 .started          = std::chrono::steady_clock::now() };
    if (needs.second_looks)
    {
        job.second_look = secondLookSpot(*asker, *robot);
    }
    if (needs.cameras)
    {
        job.floor_known = floorPlan() != kUnknown;
    }
    const bool queued = planner_worker_->post([this, header, job = std::move(job)]() mutable {
        auto outcome = std::make_shared<PlanOutcome>(runPlan(std::move(job)));
        postCompletion([this, header, outcome] { finishPlan(header, std::move(*outcome)); });
    });
    if (!queued)
    {
        refuse(Response::STATUS_UNAVAILABLE, "the planner is busy");
    }
}

void WorldModelNode::stepWaitingPlans()
{
    const double now_s = now().seconds();
    for (auto plan = waiting_plans_.begin(); plan != waiting_plans_.end();)
    {
        std::erase_if(plan->frames, [this](const auto& frame) {
            return cameras_[frame.first].fused_s >= frame.second;
        });
        const std::vector<std::size_t> looking = stillLooking(plan->robot);
        std::set<std::size_t>          silent(looking.begin(), looking.end());
        for (const auto& [place, stamp] : plan->frames)
        {
            silent.insert(place);
        }
        if (!silent.empty() && now_s < plan->deadline_s)
        {
            ++plan;
            continue;
        }
        const WaitingPlan due = std::move(*plan);
        plan                  = waiting_plans_.erase(plan);
        for (const std::size_t place : silent)
        {
            CameraFeed& camera = cameras_[place];
            camera.given_up_s  = std::max(camera.kept_s, camera.fused_s);
            RCLCPP_WARN(
                get_logger(),
                "nothing came back of the last look through %s in %.0f s: planning without it",
                camera.name.c_str(),
                look_timeout_s_);
        }
        onNextViewpoint(due.header, due.request, true);
    }
}

void WorldModelNode::abandonPlans(const std::string& why, std::optional<std::size_t> robot)
{
    std::erase_if(waiting_plans_, [&](const WaitingPlan& plan) {
        if (robot && plan.robot != *robot)
        {
            return false;
        }
        canopy_msgs::srv::NextViewpoint::Response response;
        response.status  = canopy_msgs::srv::NextViewpoint::Response::STATUS_UNAVAILABLE;
        response.message = "next_viewpoint: " + why;
        if (next_viewpoint_srv_)
        {
            next_viewpoint_srv_->send_response(*plan.header, response);
        }
        trace::planReplied(0, response.status);
        return true;
    });
}

WorldModelNode::PlanOutcome WorldModelNode::runPlan(PlanJob job)
{
    auto& [planner, stale_judged_s] = planners_[job.asker];
    // A map nothing has changed since the last visits, SLAM's republished or a map server's only
    // one, judges them once SLAM has had map_catch_up_s to take them in.
    const double unchanged_s = job.now_s - std::max(job.map_changed_s, stale_judged_s);
    if (planner.awaitingMap() && unchanged_s >= map_catch_up_s_)
    {
        RCLCPP_INFO(
            get_logger(),
            "the map has not changed for %.0f s: judging the viewpoints since on it",
            unchanged_s);
        planner.mapUpdated();
        stale_judged_s = job.now_s;
    }
    const StrategyNeeds needs = job.strategy->needs();
    // A plan writes its targets' attempts on a copy, handed back as a journal.
    std::optional<CoverageMap> coverage;
    if (needs.cameras)
    {
        coverage.emplace(*job.world->coverage);
        catchUp(*coverage, job.journals_applied);
    }
    PlanningContext context{ .world       = job.world.get(),
                             .robot       = job.robot,
                             .planner     = &planner,
                             .coverage    = coverage ? &*coverage : nullptr,
                             .second_look = std::nullopt,
                             .floor_known = job.floor_known,
                             .target      = job.target,
                             .room_id     = job.room_id,
                             .now_s       = job.now_s,
                             .room_types  = &room_types_,
                             .search      = &search_,
                             .approach    = &robots_[job.asker].approach,
                             .expectation = &objects_.params().expectation,
                             .new_run     = job.new_run,
                             .robot_id    = robots_[job.asker].id,
                             .claims      = claims_.get() };
    if (job.second_look)
    {
        context.second_look = SecondLookView{ .spot         = job.second_look->spot,
                                              .headings_rad = job.second_look->group.headings_rad };
    }
    StrategyPlan planned = job.strategy->next(context);
    PlanOutcome  outcome{ .plan = std::move(planned.plan),
                          .pass = std::move(planned.pass),
                          .second_look =
                             planned.used_second_look ? std::move(job.second_look) : std::nullopt,
                          .journal     = {},
                          .journal_seq = 0,
                          .started     = job.started,
                          .asker       = job.asker,
                          .target      = job.target,
                          .in_vain     = std::move(planned.in_vain),
                          .decides     = planned.decides };
    if (coverage && !planned.used_second_look)
    {
        std::tie(outcome.journal, outcome.journal_seq) = keepJournal(*coverage);
    }
    return outcome;
}

void WorldModelNode::catchUp(CoverageMap& copy, std::uint64_t journals_applied)
{
    // Journals the fusion thread has replayed are in the copy already; the rest are applied here.
    std::erase_if(unconfirmed_journals_, [&](const auto& kept) {
        return kept.first <= journals_applied;
    });
    for (const auto& [seq, journal] : unconfirmed_journals_)
    {
        copy.replay(journal);
    }
    copy.startJournal();
}

std::pair<CoverageJournal, std::uint64_t> WorldModelNode::keepJournal(CoverageMap& copy)
{
    CoverageJournal     journal = copy.takeJournal();
    const std::uint64_t seq     = ++journals_made_;
    unconfirmed_journals_.emplace_back(seq, journal);
    return { std::move(journal), seq };
}

void WorldModelNode::applyJournal(const CoverageJournal& journal, std::uint64_t seq)
{
    coverage_.replay(journal);
    journals_applied_ = seq;
}

void WorldModelNode::finishPlan(const std::shared_ptr<rmw_request_id_t>& header, PlanOutcome outcome)
{
    using Response = canopy_msgs::srv::NextViewpoint::Response;
    if (outcome.journal_seq > 0)
    {
        applyJournal(outcome.journal, outcome.journal_seq);
    }
    const auto   took    = std::chrono::steady_clock::now() - outcome.started;
    const double took_ms = std::chrono::duration<double, std::milli>(took).count();
    plan_timing_.record(took);
    robots_[outcome.asker].planned_look.reset();
    const Plan& plan = outcome.plan;
    Response    response;
    response.message = plan.reason;
    if (plan.viewpoint.target != 0)
    {
        response.target_id = objectId(plan.viewpoint.target);
    }
    const auto reply = [&] {
        if (next_viewpoint_srv_)
        {
            next_viewpoint_srv_->send_response(*header, response);
        }
        trace::planReplied(response.viewpoint_id, response.status);
    };
    switch (plan.status)
    {
        case PlanStatus::kDone:
            response.status = Response::STATUS_DONE;
            RCLCPP_INFO(get_logger(), "%s done: %s", outcome.pass.c_str(), plan.reason.c_str());
            robots_[outcome.asker].pace.finished();
            explored_ = true;
            if (const auto* found = std::as_const(objects_).find(plan.viewpoint.target))
            {
                objects_.forgetTold(outcome.target, found->first_seen);
            }
            if (const auto& vain = outcome.in_vain)
            {
                for (const std::string& room : vain->rooms)
                {
                    objects_.foundNoneIn(
                        room,
                        vain->objects,
                        vain->target,
                        vain->since_s,
                        now().seconds());
                }
            }
            markChanged();
            robots_[outcome.asker].heading_to.reset();
            reply();
            return;
        case PlanStatus::kUnavailable:
            response.status = Response::STATUS_UNAVAILABLE;
            reply();
            return;
        case PlanStatus::kStuck:
            response.status = Response::STATUS_STUCK;
            RCLCPP_WARN(get_logger(), "%s", plan.reason.c_str());
            reply();
            return;
        case PlanStatus::kViewpoint:
            break;
    }
    const Viewpoint& viewpoint = plan.viewpoint;
    if (outcome.second_look)
    {
        looked_again_.claim(viewpoint.id, outcome.second_look->group.ids);
        planLook(outcome.asker, viewpoint, { .min_frames = 1, .max_frames = 1 }, false);
        RCLCPP_INFO(
            get_logger(),
            "second look at %zu glimpses seen from (%.2f, %.2f), %zu headings",
            outcome.second_look->group.ids.size(),
            outcome.second_look->spot.x(),
            outcome.second_look->spot.y(),
            viewpoint.headings.size());
    }
    else if (outcome.decides)
    {
        planLook(outcome.asker, viewpoint, look_rule_, true);
    }
    robots_[outcome.asker].heading_to   = viewpoint;
    robots_[outcome.asker].predicted_on = geometry_;
    response.status                     = Response::STATUS_VIEWPOINT;
    response.viewpoint_id               = viewpoint.id;
    response.kind                       = kindName(viewpoint.kind);
    response.pose.header.frame_id       = map_frame_;
    response.pose.header.stamp          = now();
    response.pose.pose                  = poseOf(
        viewpoint.x,
        viewpoint.y,
        0.0,
        viewpoint.headings.empty() ? 0.0 : viewpoint.headings.front());
    for (const double heading : viewpoint.headings)
    {
        response.headings.push_back(static_cast<float>(heading));
    }
    if (const Room* room = rooms_.byLabel(rooms_.labelAt(viewpoint.x, viewpoint.y)))
    {
        response.room_id = room->id;
    }
    response.expected_gain = static_cast<float>(viewpoint.gain);
    // The mapped area rides along, as the frontier pass's stopping rule counts it, and what became
    // of the detector's masks on the way here.
    RCLCPP_INFO(
        get_logger(),
        "%s viewpoint %u (%s) in %s at (%.2f, %.2f), %zu headings, gain %.0f, cost %.1f s, "
        "planned in %.0f ms, "
        "%.1f m2 mapped; since the last: %d keyframes, %d still frames turning; mask frames %d "
        "used, %d with their pose put right, %d moving, %d without "
        "depth, %d without pose, %d dropped; work ms mean/max (count): depth %.1f/%.1f (%d), "
        "masks %.1f/%.1f (%d), cloud %.1f/%.1f (%d), state %.1f/%.1f (%d)",
        outcome.pass.c_str(),
        viewpoint.id,
        response.kind.c_str(),
        response.room_id.empty() ? "no room" : response.room_id.c_str(),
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
        mask_tally_.realigned,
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
    observation_timing_.since_viewpoint.reset();
    state_timing_.since_viewpoint.reset();
    visits_.push_back({ .x       = viewpoint.x,
                        .y       = viewpoint.y,
                        .id      = viewpoint.id,
                        .glance  = outcome.second_look.has_value(),
                        .reached = std::nullopt,
                        .robot   = outcome.asker });
    reply();
}

std::optional<WorldModelNode::SecondLook>
WorldModelNode::secondLookSpot(std::size_t robot, const Pose2D& pose)
{
    const PlannerParams& planner       = robots_[robot].planner;
    const double         stamp         = now().seconds();
    const MappedObject*  best          = nullptr;
    double               best_distance = second_look_reach_;
    bool                 prepared      = false;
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
            std::hypot(object->seen_from.x() - pose.x, object->seen_from.y() - pose.y);
        if (distance > best_distance)
        {
            continue;
        }
        // Only where a viewpoint may stand, reached over traversable floor: the map may have grown
        // around the spot since, and a stop inside an obstacle's inflation leaves Nav2 no way out.
        if (!prepared)
        {
            reach_.compute(plan_cells_, geometry_, planner.walkClearance(), pose.x, pose.y);
            prepared = true;
        }
        if (!reach_.standable(object->seen_from.x(), object->seen_from.y(), planner.standClearance()))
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
    return SecondLook{ .spot = spot, .group = groupGlimpses(candidates, spot, second_look_limits_) };
}

void WorldModelNode::onReportViewpoint(
    const canopy_msgs::srv::ReportViewpoint::Request::SharedPtr& request,
    const canopy_msgs::srv::ReportViewpoint::Response::SharedPtr& /*response*/)
{
    const auto visit = std::ranges::find(visits_, request->viewpoint_id, &Visit::id);
    if (visit == visits_.end())
    {
        RCLCPP_WARN(
            get_logger(),
            "a report on viewpoint %u, which nobody was given",
            request->viewpoint_id);
        return;
    }
    visit->reached         = request->reached;
    RobotFeed&  walker     = robots_[visit->robot];
    const auto& heading_to = walker.heading_to;
    // What the stop delivered against what was predicted of it, before report() writes anything
    // off: a stop far short lost its frames to the stillness gate, the queue, or where it stood.
    const auto pose = robotPose(visit->robot);
    if (request->reached && pose && heading_to && heading_to->id == request->viewpoint_id &&
        !heading_to->predicted.empty() && walker.predicted_on == geometry_)
    {
        // Seen of predicted, by kind: floor, faces, surfaces.
        const int                         count = static_cast<int>(geometry_.cellCount());
        std::array<std::array<int, 2>, 3> tally{};
        for (const int target : heading_to->predicted)
        {
            const bool surface = target >= count;
            const auto kind    = surface ? 2 : coverage_.kind(target) == TargetKind::kFace ? 1 : 0;
            const bool missed =
                surface ? coverage_.surfacePending(target - count) : coverage_.pending(target);
            ++tally.at(kind).at(1);
            tally.at(kind).at(0) += static_cast<int>(!missed);
        }
        const double last = heading_to->headings.empty() ? pose->yaw : heading_to->headings.back();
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
            std::hypot(pose->x - heading_to->x, pose->y - heading_to->y),
            std::abs(std::remainder(pose->yaw - last, 2.0 * std::numbers::pi)) * 180.0 /
                std::numbers::pi);
    }
    onPlanner([this,
               robot            = visit->robot,
               copy             = coverage_,
               journals_applied = journals_applied_,
               id               = request->viewpoint_id,
               reached          = request->reached]() mutable {
        catchUp(copy, journals_applied);
        planners_[robot].planner.report(copy, id, reached);
        auto [journal, seq] = keepJournal(copy);
        postCompletion([this, journal = std::move(journal), seq] { applyJournal(journal, seq); });
    });
    looked_again_.settle(request->viewpoint_id, request->reached);
    if (!request->reached && heading_to && heading_to->id == request->viewpoint_id)
    {
        walker.planned_look.reset();
    }
    walker.pace.exploring(now().seconds());
    // The last heading's frame, after its dwell: a settled, unblurred look at the room.
    if (describe_ && request->reached)
    {
        storeRoomView(visit->robot);
    }
    markChanged();
}

}  // namespace canopy
