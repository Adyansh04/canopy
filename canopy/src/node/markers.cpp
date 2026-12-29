/**
 * @file markers.cpp
 * @brief RViz markers: rooms, objects, coverage, viewpoints, and the trail the robot walked.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <std_msgs/msg/color_rgba.hpp>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{

using detail::point;
using detail::poseOf;

namespace
{

visualization_msgs::msg::Marker newMarker(
    const std::string& frame, const rclcpp::Time& stamp, const std::string& ns, int id, int type)
{
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id    = frame;
    marker.header.stamp       = stamp;
    marker.ns                 = ns;
    marker.id                 = id;
    marker.type               = type;
    marker.action             = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    return marker;
}

std_msgs::msg::ColorRGBA colourOf(const cv::Vec3f& rgb, float alpha)
{
    std_msgs::msg::ColorRGBA colour;
    colour.r = rgb[0];
    colour.g = rgb[1];
    colour.b = rgb[2];
    colour.a = alpha;
    return colour;
}

void paint(visualization_msgs::msg::Marker& marker, const cv::Vec3f& rgb, float alpha)
{
    marker.color = colourOf(rgb, alpha);
}

/// The last this many viewpoints carry their number in RViz.
constexpr std::size_t kNumberedVisits = 5;

/// The trail takes a pose once the robot has moved this far, m.
constexpr double kTrailSpacing = 0.1;

}  // namespace

void WorldModelNode::publishMarkers(const std::vector<CoverageTally>& tallies)
{
    visualization_msgs::msg::MarkerArray markers;
    visualization_msgs::msg::Marker      clear;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    markers.markers.push_back(clear);

    const auto stamp = now();
    int        id    = 0;
    const auto base  = [&](const std::string& ns, int type) {
        return newMarker(map_frame_, stamp, ns, id++, type);
    };

    // Each room a tinted floor in its own colour, so the segmentation reads at a glance; the
    // same colours as the saved semantic_map.png.
    std::vector<visualization_msgs::msg::Marker> areas(rooms_.rooms().size());
    const int                                    step = std::max(1, geometry_.cellsFor(0.2));
    for (std::size_t slot = 0; slot < rooms_.rooms().size(); ++slot)
    {
        areas[slot]         = base("room_areas", visualization_msgs::msg::Marker::CUBE_LIST);
        areas[slot].scale.x = areas[slot].scale.y = geometry_.resolution * step;
        areas[slot].scale.z                       = 0.01;
        paint(areas[slot], roomColour(slot), 0.35F);
    }
    if (!rooms_.labels().empty())
    {
        for (int y = step / 2; y < geometry_.height; y += step)
        {
            for (int x = step / 2; x < geometry_.width; x += step)
            {
                const int label = rooms_.labels().at<int>(y, x);
                if (label > 0 && label <= static_cast<int>(rooms_.rooms().size()))
                {
                    areas[static_cast<std::size_t>(label - 1)].points.push_back(
                        point(geometry_.centreX(x), geometry_.centreY(y), 0.005));
                }
            }
        }
    }
    for (std::size_t slot = 0; slot < rooms_.rooms().size(); ++slot)
    {
        if (!areas[slot].points.empty())
        {
            markers.markers.push_back(areas[slot]);
        }
        const Room& room    = rooms_.rooms()[slot];
        auto        outline = base("room_outlines", visualization_msgs::msg::Marker::LINE_STRIP);
        outline.scale.x     = 0.05;
        paint(outline, roomColour(slot), 0.9F);
        for (const cv::Point2d& corner : room.region.outline)
        {
            outline.points.push_back(point(corner.x, corner.y, 0.02));
        }
        if (!outline.points.empty())
        {
            outline.points.push_back(outline.points.front());
            markers.markers.push_back(outline);
        }

        const CoverageTally& tally = tallies[slot + 1];
        const int            seen  = tally.floor_seen + tally.face_seen;
        const int            total = std::max(1, tally.floor + tally.face);
        auto text = base("room_names", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
        text.pose.position.x = room.region.centroid_x;
        text.pose.position.y = room.region.centroid_y;
        text.pose.position.z = 1.2;
        text.scale.z         = 0.4;
        paint(text, { 1.0F, 1.0F, 1.0F }, 1.0F);
        text.text = room.id + ": " + (room.type.empty() ? room.name : room.type) + "\n" +
                    std::to_string((100 * seen) / total) + "% seen";
        markers.markers.push_back(text);

        for (const RegionContact& contact : room.region.contacts)
        {
            auto door            = base("doorways", visualization_msgs::msg::Marker::CYLINDER);
            door.pose.position.x = contact.x;
            door.pose.position.y = contact.y;
            door.pose.position.z = 0.03;
            // A marker in the gap, not a disc across it: a doorway is a place, not an area.
            door.scale.x = door.scale.y = std::min(contact.width, 0.5);
            door.scale.z                = 0.04;
            paint(door, { 0.2F, 0.9F, 0.3F }, 0.5F);
            markers.markers.push_back(door);
        }
    }

    // Objects in their room's colour, a shade darker, named above; one in a hand, where the hand is.
    const auto draw = [&](const MappedObject& object) {
        if (!shown(object))
        {
            return;
        }
        const Footprint box  = footprintOf(object);
        const int       room = rooms_.labelAt(box.centre.x(), box.centre.y());
        const cv::Vec3f rgb  = room > 0 ? roomColour(static_cast<std::size_t>(room - 1)) * 0.75F :
                                          cv::Vec3f(0.6F, 0.6F, 0.6F);
        auto            cube = base("objects", visualization_msgs::msg::Marker::CUBE);
        cube.pose =
            poseOf(box.centre.x(), box.centre.y(), 0.5 * (object.z_min + object.z_max), box.yaw);
        cube.scale.x = box.size.x();
        cube.scale.y = box.size.y();
        cube.scale.z = std::max(0.02, object.height());
        // Faint where no camera shows it: looked at and not found, or taken to be there unseen.
        const bool unseen = object.state == ObjectState::kStale || object.guess() != nullptr;
        paint(cube, rgb, unseen ? 0.25F : 0.6F);
        markers.markers.push_back(cube);

        auto label = base("object_names", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
        label.pose.position = point(box.centre.x(), box.centre.y(), object.z_max + 0.15);
        label.scale.z       = 0.15;
        paint(label, { 1.0F, 1.0F, 1.0F }, 1.0F);
        label.text = object.label();
        if (!object.name.empty() && object.name != object.label())
        {
            label.text += " (" + object.name + ")";
        }
        if (!object.held_by.empty())
        {
            label.text += ", held";
        }
        if (object.guess() != nullptr)
        {
            label.text += "?";
        }
        markers.markers.push_back(label);
    };
    std::ranges::for_each(objects_.objects(), draw);
    std::ranges::for_each(objects_.held(), draw, &HeldObject::object);

    // Where each robot is headed, as wide as it is, and what it will face there.
    for (const RobotFeed& robot : robots_)
    {
        if (!robot.heading_to)
        {
            continue;
        }
        const Viewpoint& to   = *robot.heading_to;
        auto             spot = base("viewpoint", visualization_msgs::msg::Marker::CYLINDER);
        spot.pose             = poseOf(to.x, to.y, 0.02, 0.0);
        spot.scale.x = spot.scale.y = 2.0 * robot.planner.robot_radius;
        spot.scale.z                = 0.04;
        paint(spot, { 1.0F, 0.85F, 0.1F }, 0.6F);
        markers.markers.push_back(spot);
        if (!robot.id.empty())
        {
            auto label = base("viewpoint", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
            label.pose.position = point(to.x, to.y, 0.3);
            label.scale.z       = 0.2;
            paint(label, { 1.0F, 0.85F, 0.1F }, 1.0F);
            label.text = robot.id;
            markers.markers.push_back(label);
        }
        for (const double heading : to.headings)
        {
            auto arrow = base("viewpoint", visualization_msgs::msg::Marker::ARROW);
            arrow.points.push_back(point(to.x, to.y, 0.1));
            arrow.points.push_back(
                point(to.x + (0.7 * std::cos(heading)), to.y + (0.7 * std::sin(heading)), 0.1));
            arrow.scale.x = 0.05;
            arrow.scale.y = 0.12;
            arrow.scale.z = 0.15;
            paint(arrow, { 1.0F, 0.85F, 0.1F }, 0.9F);
            markers.markers.push_back(arrow);
        }
    }
    appendRunMarkers(markers, stamp, id);
    markers_pub_->publish(markers);
}

void WorldModelNode::appendRunMarkers(
    visualization_msgs::msg::MarkerArray& markers, const rclcpp::Time& stamp, int& id) const
{
    const auto base = [&](const std::string& ns, int type) {
        return newMarker(map_frame_, stamp, ns, id++, type);
    };

    // Those passing, fading as the last sighting grows old.
    for (const Passer& passer : passers_->seen())
    {
        const double age = stamp.seconds() - passer.tracker.seenAt();
        const auto left = static_cast<float>(std::clamp(1.0 - (age / passing_forget_s_), 0.2, 1.0));
        const Eigen::Vector2d& at   = *passer.tracker.at();
        auto                   body = base("passing", visualization_msgs::msg::Marker::CYLINDER);
        body.pose.position          = point(at.x(), at.y(), 0.85);
        body.scale.x = body.scale.y = 0.45;
        body.scale.z                = 1.7;
        paint(body, { 1.0F, 0.45F, 0.1F }, 0.5F * left);
        markers.markers.push_back(body);
        auto name          = base("passing", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
        name.pose.position = point(at.x(), at.y(), 1.9);
        name.scale.z       = 0.2;
        paint(name, { 1.0F, 1.0F, 1.0F }, left);
        name.text = passer.label;
        markers.markers.push_back(name);
    }

    // Every viewpoint so far, to follow the order the robot takes: reached green, refused red,
    // second looks violet, the one it is walking to yellow; the last few numbered.
    if (!visits_.empty())
    {
        auto dots    = base("visited", visualization_msgs::msg::Marker::SPHERE_LIST);
        dots.scale.x = dots.scale.y = dots.scale.z = 0.12;
        paint(dots, { 1.0F, 1.0F, 1.0F }, 1.0F);
        for (const Visit& visit : visits_)
        {
            const cv::Vec3f rgb = !visit.reached  ? cv::Vec3f(1.0F, 0.85F, 0.1F) :
                                  !*visit.reached ? cv::Vec3f(0.9F, 0.2F, 0.2F) :
                                  visit.glance    ? cv::Vec3f(0.7F, 0.4F, 1.0F) :
                                                    cv::Vec3f(0.2F, 0.8F, 0.3F);
            dots.points.push_back(point(visit.x, visit.y, 0.06));
            dots.colors.push_back(colourOf(rgb, 1.0F));
        }
        markers.markers.push_back(dots);
        const std::size_t first =
            visits_.size() > kNumberedVisits ? visits_.size() - kNumberedVisits : 0;
        for (std::size_t i = first; i < visits_.size(); ++i)
        {
            auto number = base("visit_numbers", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
            number.pose.position = point(visits_[i].x, visits_[i].y, 0.35);
            number.scale.z       = 0.2;
            paint(number, { 1.0F, 1.0F, 1.0F }, 1.0F);
            number.text = std::to_string(i + 1);
            markers.markers.push_back(number);
        }
    }

    // Objects seen once, not yet shown: a wire box and a question mark until a second sighting.
    for (const MappedObject* glimpse : objects_.glimpses())
    {
        auto frame    = base("glimpses", visualization_msgs::msg::Marker::LINE_LIST);
        frame.scale.x = 0.02;
        paint(frame, { 0.85F, 0.85F, 0.85F }, 0.9F);
        // Each corner's bottom and top edge to the next corner, and its upright.
        const auto ring = corners(glimpse->box());
        for (std::size_t i = 0; i < ring.size(); ++i)
        {
            const Eigen::Vector2d& from = ring.at(i);
            const Eigen::Vector2d& to   = ring.at((i + 1) % ring.size());
            for (const double z : { glimpse->z_min, glimpse->z_max })
            {
                frame.points.push_back(point(from.x(), from.y(), z));
                frame.points.push_back(point(to.x(), to.y(), z));
            }
            frame.points.push_back(point(from.x(), from.y(), glimpse->z_min));
            frame.points.push_back(point(from.x(), from.y(), glimpse->z_max));
        }
        markers.markers.push_back(frame);
        auto label = base("glimpses", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
        label.pose.position =
            point(glimpse->box_centre.x(), glimpse->box_centre.y(), glimpse->z_max + 0.15);
        label.scale.z = 0.15;
        paint(label, { 0.85F, 0.85F, 0.85F }, 1.0F);
        label.text = glimpse->label() + "?";
        markers.markers.push_back(label);
    }

    // Where each camera looks now: its image's corners on the floor, out to coverage range.
    const double                   range = coverage_.params().max_range;
    const std::array<cv::Vec3f, 3> colours{
        { { 1.0F, 0.85F, 0.1F }, { 0.2F, 0.85F, 1.0F }, { 1.0F, 0.4F, 0.8F } }
    };
    std::size_t shade = 0;
    for (const CameraFeed& camera : cameras_)
    {
        const cv::Vec3f& colour = colours.at(shade++ % colours.size());
        if (!camera.intrinsics || camera.frame.empty())
        {
            continue;
        }
        const auto pose = mapFrom(camera.frame, builtin_interfaces::msg::Time{});
        if (!pose)
        {
            continue;
        }
        const Intrinsics& k    = *camera.intrinsics;
        auto              view = base("camera_view", visualization_msgs::msg::Marker::LINE_STRIP);
        view.scale.x           = 0.03;
        paint(view, colour, 0.8F);
        const auto width  = static_cast<double>(k.width);
        const auto height = static_cast<double>(k.height);
        for (const auto& [u, v] : std::array<std::pair<double, double>, 5>{
                 { { 0.0, 0.0 }, { width, 0.0 }, { width, height }, { 0.0, height }, { 0.0, 0.0 } } })
        {
            const Eigen::Vector3d ray =
                (pose->linear() * Eigen::Vector3d((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0))
                    .normalized();
            const double to_floor    = ray.z() < -1e-3 ? -pose->translation().z() / ray.z() : range;
            const Eigen::Vector3d at = pose->translation() + (std::min(to_floor, range) * ray);
            view.points.push_back(point(at.x(), at.y(), 0.03));
        }
        markers.markers.push_back(view);
    }
}

void WorldModelNode::extendTrails()
{
    for (std::size_t index = 0; index < robots_.size(); ++index)
    {
        RobotFeed& robot = robots_[index];
        const auto at    = robotPose(index);
        if (!at)
        {
            continue;
        }
        if (!robot.trail.poses.empty())
        {
            const auto& last = robot.trail.poses.back().pose.position;
            if (std::hypot(at->x - last.x, at->y - last.y) < kTrailSpacing)
            {
                continue;
            }
        }
        geometry_msgs::msg::PoseStamped pose;
        pose.header.frame_id = map_frame_;
        pose.header.stamp    = now();
        pose.pose            = poseOf(at->x, at->y, 0.02, at->yaw);
        robot.trail.poses.push_back(pose);
        robot.trail.header = pose.header;
        robot.trail_pub->publish(robot.trail);
    }
}

}  // namespace canopy
