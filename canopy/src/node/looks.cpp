/**
 * @file looks.cpp
 * @brief How often canopy looks at each robot's pace, and the looks a task asks for now.
 */

#include <algorithm>
#include <format>
#include <limits>
#include <memory>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include "canopy/node/world_model_node.hpp"

namespace canopy
{

namespace
{

/// The name a detector publishes for the entry @p word, which may be "name=phrase".
std::string nameOf(const std::string& word) { return word.substr(0, word.find('=')); }

}  // namespace

Pace WorldModelNode::paceOf(std::size_t robot) const
{
    return robots_[robot].pace.at(now().seconds(), explored_);
}

const KeyframeRule& WorldModelNode::keyframeRuleOf(const CameraFeed& camera) const
{
    // Somebody in sight is looked at as often as while exploring: at the routine pace one who
    // stands there would be forgotten between two looks.
    const std::vector<Passer>& seen = passers_->seen();
    const bool company = std::ranges::find(seen, camera.robot, &Passer::robot) != seen.end();
    return paceOf(camera.robot) == Pace::kRoutine && !company ? routine_rule_ : keyframe_rule_;
}

void WorldModelNode::notePaces()
{
    for (std::size_t robot = 0; robot < robots_.size(); ++robot)
    {
        const Pace pace = paceOf(robot);
        if (robots_[robot].noted_pace == pace)
        {
            continue;
        }
        robots_[robot].noted_pace = pace;
        const std::string whose   = robots_[robot].id.empty() ? "" : " for " + robots_[robot].id;
        RCLCPP_INFO(
            get_logger(),
            "looking at the %s pace%s",
            std::string(paceName(pace)).c_str(),
            whose.c_str());
    }
}

void WorldModelNode::onSetPace(
    const canopy_msgs::srv::SetPace::Request::SharedPtr&  request,
    const canopy_msgs::srv::SetPace::Response::SharedPtr& response)
{
    const auto robot = robotNamed(request->robot);
    const auto mode  = paceModeNamed(request->pace);
    if (!robot)
    {
        response->message = noRobot(request->robot);
        return;
    }
    if (!mode)
    {
        response->message =
            std::format("pace is auto, explore or routine, not '{}'", request->pace);
        return;
    }
    if (!(request->for_s >= 0.0F))
    {
        response->message = "for_s must be 0 or more";
        return;
    }
    robots_[*robot].pace.hold(
        *mode,
        request->for_s > 0.0F ? now().seconds() + static_cast<double>(request->for_s) :
                                std::numeric_limits<double>::infinity());
    notePaces();
    response->success = true;
    response->message = std::format("looking at the {} pace", paceName(paceOf(*robot)));
}

bool WorldModelNode::takesStreamed(
    CameraFeed& camera, const std::string& frame, double stamp, FrameMotion motion)
{
    const KeyframeRule& rule = keyframeRuleOf(camera);
    if (motion == FrameMotion::kMoving)
    {
        return stamp - camera.fused_s >= rule.min_gap_s;
    }
    const auto view = mapFrom(frame, rclcpp::Time(static_cast<std::int64_t>(stamp * 1e9)));
    // Its keyframes go out all the same, which such a detector never answers.
    const Look* planned = lookFrom(
        camera.robot,
        mapFrom(
            robots_[camera.robot].base_frame,
            rclcpp::Time(static_cast<std::int64_t>(stamp * 1e9))));
    const bool asked = (planned != nullptr && planned->needs(camera.place, stamp)) ||
                       std::ranges::any_of(looks_, [&](const ActiveLook& look) {
                           return look.look.needs(camera.place, stamp);
                       });
    if (!view || !camera.streamed.due(*view, stamp, rule, asked))
    {
        return false;
    }
    camera.streamed.take(*view, stamp, rule);
    noteKept(camera, stamp);
    return true;
}

bool WorldModelNode::lookWants(const CameraFeed& camera, double stamp) const
{
    return std::ranges::any_of(looks_, [&](const ActiveLook& look) {
        return look.look.wants(camera.place, stamp);
    });
}

void WorldModelNode::noteLooked(
    CameraFeed& camera, double stamp, const std::optional<Eigen::Isometry3d>& base, bool streamed,
    const FusionOutcome& fused)
{
    const bool in_doubt = fused.in_doubt > 0;
    (streamed ? camera.streamed : camera.given).judge(stamp, in_doubt, keyframeRuleOf(camera));
    if (Look* planned = lookFrom(camera.robot, base))
    {
        // What it is for, seen but not often enough to be on the map yet, takes more frames.
        const int           id     = robots_[camera.robot].planned_look->target;
        const MappedObject* target = std::as_const(objects_).find(id);
        planned->fused(
            camera.place,
            stamp,
            target != nullptr && !objects_.confirmed(*target) &&
                std::ranges::binary_search(fused.changed_ids, id));
    }
    for (ActiveLook& look : looks_)
    {
        if (!look.look.through(camera.place) || stamp < look.asked_s)
        {
            continue;
        }
        look.look.fused(camera.place, stamp, in_doubt);
        for (const ObservationOutcome& outcome : fused.outcomes)
        {
            if (outcome.object != 0)
            {
                look.seen.insert(outcome.object);
            }
        }
    }
}

std::vector<std::string> WorldModelNode::wordsFor(const CameraFeed& camera) const
{
    std::vector<std::string> words(words_.begin(), words_.end());
    const auto               add = [&words](const std::string& word) {
        if (!word.empty() && std::ranges::find(words, word) == words.end())
        {
            words.push_back(word);
        }
    };
    for (const ActiveLook& look : looks_)
    {
        if (look.look.through(camera.place))
        {
            std::ranges::for_each(look.also, add);
        }
    }
    for (const MappedObject& object : objects_.objects())
    {
        if (object.guess() != nullptr)
        {
            add(object.words);
        }
    }
    // The newest first, as many as cost the detector little.
    constexpr std::size_t kMostTold = 6;
    for (const ToldThing& thing :
         objects_.told() | std::views::reverse | std::views::take(kMostTold))
    {
        add(thing.words);
    }
    return words;
}

void WorldModelNode::rememberWords(
    const CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray& masks)
{
    for (const std::string& word : wordsFor(camera))
    {
        const bool found = std::ranges::any_of(masks.instances, [&](const auto& instance) {
            return instance.label == nameOf(word);
        });
        if (found && std::ranges::find(words_, word) == words_.end())
        {
            words_.push_front(word);
            words_.resize(std::min(words_.size(), kMaxWords));
        }
    }
}

void WorldModelNode::onLookNow(
    const std::shared_ptr<rmw_request_id_t>&             header,
    const canopy_msgs::srv::LookNow::Request::SharedPtr& request)
{
    const auto refuse = [&](std::string message) {
        canopy_msgs::srv::LookNow::Response response;
        response.message = std::move(message);
        look_now_srv_->send_response(*header, response);
    };
    if (!active())
    {
        refuse("look_now: canopy is not active");
        return;
    }
    const auto robot = robotNamed(request->robot);
    if (!robot)
    {
        refuse(noRobot(request->robot));
        return;
    }
    if (cells_.empty())
    {
        refuse("no map yet");
        return;
    }
    std::vector<std::size_t> cameras;
    std::string              known;
    for (const CameraFeed& camera : cameras_)
    {
        if (camera.robot != *robot)
        {
            continue;
        }
        known += (known.empty() ? "" : ", ") + camera.name;
        if (request->cameras.empty() ||
            std::ranges::find(request->cameras, camera.name) != request->cameras.end())
        {
            cameras.push_back(camera.place);
        }
    }
    if (cameras.empty() || cameras.size() < request->cameras.size())
    {
        refuse(std::format(
            "a camera asked for is none of the robot's: it has {}",
            known.empty() ? "none" : known));
        return;
    }
    const double now_s = now().seconds();
    const double limit_s =
        request->timeout_s > 0.0F ? static_cast<double>(request->timeout_s) : look_timeout_s_;
    looks_.push_back({ .header     = header,
                       .look       = Look(now_s, cameras, look_rule_),
                       .asked_s    = now_s,
                       .deadline_s = now_s + limit_s,
                       .also       = request->also,
                       .save       = request->save,
                       .events     = {},
                       .seen       = {} });
}

void WorldModelNode::stepLooks()
{
    const double now_s = now().seconds();
    for (auto look = looks_.begin(); look != looks_.end();)
    {
        if (!look->look.done() && now_s < look->deadline_s)
        {
            ++look;
            continue;
        }
        const ActiveLook over = std::move(*look);
        look                  = looks_.erase(look);
        finishLook(over);
    }
}

void WorldModelNode::finishLook(const ActiveLook& look)
{
    const auto  response = std::make_shared<canopy_msgs::srv::LookNow::Response>();
    std::string unseen;
    std::string unsettled;
    for (const std::size_t place : look.look.waitingFor())
    {
        std::string& names = look.look.frames(place) == 0 ? unseen : unsettled;
        names += (names.empty() ? "" : ", ") + cameras_[place].name;
    }
    response->success = look.look.frames() > 0;
    response->message = std::format(
        "saw {} objects in {} frames, {} changes",
        look.seen.size(),
        look.look.frames(),
        look.events.size());
    if (!unsettled.empty())
    {
        response->message += "; time ran out before what " + unsettled + " shows was settled";
    }
    if (!unseen.empty())
    {
        response->message = std::format(
            "{}nothing came back for {} in {:.0f} s: does the robot stand still, and does its "
            "detector run?",
            response->success ? response->message + "; " : "",
            unseen,
            look.deadline_s - look.asked_s);
    }

    // Out on the topics and in the queries' snapshot before the answer, so whoever asked finds
    // what it changed.
    publishState();
    const auto   snapshot = world();
    const double now_s    = now().seconds();
    for (const auto& object : snapshot->objects)
    {
        if (look.seen.contains(object->id) && snapshot->shown(*object))
        {
            response->objects.push_back(toMessage(*snapshot, *object, now_s));
        }
    }
    for (const ObjectEvent& event : look.events)
    {
        response->events.push_back(eventMessage(event, rooms_));
    }
    RCLCPP_INFO(get_logger(), "look asked for: %s", response->message.c_str());
    const auto reply = [this, header = look.header, response] {
        if (look_now_srv_)
        {
            look_now_srv_->send_response(*header, *response);
        }
    };
    if (!response->success || !look.save || world_dir_.empty())
    {
        reply();
        return;
    }
    requestSave([response, reply](const std::string& failure) {
        if (!failure.empty())
        {
            response->success = false;
            response->message += "; not saved: " + failure;
        }
        reply();
    });
}

void WorldModelNode::abandonLooks(const std::string& why)
{
    for (const ActiveLook& look : std::exchange(looks_, {}))
    {
        canopy_msgs::srv::LookNow::Response response;
        response.message = "look_now: " + why;
        if (look_now_srv_)
        {
            look_now_srv_->send_response(*look.header, response);
        }
    }
}

bool WorldModelNode::autosaveDue() const
{
    if (!dirty_)
    {
        return false;
    }
    for (std::size_t robot = 0; robot < robots_.size(); ++robot)
    {
        if (paceOf(robot) == Pace::kExplore)
        {
            return true;
        }
    }
    return changed_ || (now() - last_save_).seconds() >= routine_autosave_period_s_;
}

}  // namespace canopy
