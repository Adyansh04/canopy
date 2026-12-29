#ifndef CANOPY__TEST__OBJECT_SCENE_HPP_
#define CANOPY__TEST__OBJECT_SCENE_HPP_

/**
 * @file object_scene.hpp
 * @brief A synthetic room for the object map's tests: boxes, a camera, and the depth and masks it
 *        renders.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include "canopy/objects/object_map.hpp"
#include "canopy/observations/camera_lift.hpp"
#include "canopy/observations/observation.hpp"

namespace canopy
{

struct Box
{
    std::string     label;
    Eigen::Vector3d low;
    Eigen::Vector3d high;
    /// All of it is of this one of the signature's colours, for a camera that sees any; -1 for a
    /// camera that does not.
    int hue = -1;
};

/// A box of the same size @p by metres off.
inline Box shifted(Box box, const Eigen::Vector3d& by)
{
    box.low += by;
    box.high += by;
    return box;
}

struct Camera
{
    Intrinsics intrinsics{ 433.0, 433.0, 424.0, 240.0, 848, 480 };
    double     height = 1.21;
    double     pitch  = 0.8307767;

    [[nodiscard]] Eigen::Isometry3d pose(double x, double y, double yaw) const
    {
        const Eigen::Vector3d forward(
            std::cos(pitch) * std::cos(yaw),
            std::cos(pitch) * std::sin(yaw),
            -std::sin(pitch));
        const Eigen::Vector3d right(std::sin(yaw), -std::cos(yaw), 0.0);
        Eigen::Isometry3d     pose = Eigen::Isometry3d::Identity();
        pose.linear().col(0)       = right;
        pose.linear().col(1)       = forward.cross(right);
        pose.linear().col(2)       = forward;
        pose.translation()         = Eigen::Vector3d(x, y, height);
        return pose;
    }
};

/// Nearest hit of a ray with the floor or any box, as distance along the ray.
inline double castRay(
    const Eigen::Vector3d& origin, const Eigen::Vector3d& direction, const std::vector<Box>& boxes)
{
    double nearest =
        direction.z() < 0.0 ? -origin.z() / direction.z() : std::numeric_limits<double>::infinity();
    for (const Box& box : boxes)
    {
        double enter = 0.0;
        double leave = std::numeric_limits<double>::infinity();
        for (int axis = 0; axis < 3; ++axis)
        {
            if (std::abs(direction[axis]) < 1e-12)
            {
                if (origin[axis] < box.low[axis] || origin[axis] > box.high[axis])
                {
                    enter = leave + 1.0;
                }
                continue;
            }
            double t0 = (box.low[axis] - origin[axis]) / direction[axis];
            double t1 = (box.high[axis] - origin[axis]) / direction[axis];
            if (t0 > t1)
            {
                std::swap(t0, t1);
            }
            enter = std::max(enter, t0);
            leave = std::min(leave, t1);
        }
        if (enter <= leave && enter > 0.0)
        {
            nearest = std::min(nearest, enter);
        }
    }
    return nearest;
}

struct Frame
{
    std::vector<float>                     depth;
    std::vector<std::vector<std::uint8_t>> masks;
    std::vector<MaskInput>                 inputs;
    std::vector<int>                       hues;  // Of the box behind each input.
    FrameInput                             input;
};

/// Renders depth and cuts one mask per box from it, as the mock detector does.
inline Frame render(
    const Camera& camera, const Eigen::Isometry3d& pose, const std::vector<Box>& scene,
    const std::vector<Box>& detected, double stamp)
{
    const Intrinsics& k = camera.intrinsics;
    Frame             frame;
    frame.depth.assign(
        static_cast<std::size_t>(k.width) * k.height,
        std::numeric_limits<float>::quiet_NaN());
    for (int v = 0; v < k.height; ++v)
    {
        for (int u = 0; u < k.width; ++u)
        {
            const Eigen::Vector3d ray((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0);
            const double t = castRay(pose.translation(), pose.linear() * ray.normalized(), scene);
            if (std::isfinite(t) && t < 8.0)
            {
                frame.depth[(static_cast<std::size_t>(v) * k.width) + u] =
                    static_cast<float>(t / ray.norm());
            }
        }
    }
    for (const Box& box : detected)
    {
        std::vector<std::uint8_t> full(static_cast<std::size_t>(k.width) * k.height, 0);
        int                       x0 = k.width;
        int                       y0 = k.height;
        int                       x1 = -1;
        int                       y1 = -1;
        for (int v = 0; v < k.height; ++v)
        {
            for (int u = 0; u < k.width; ++u)
            {
                const float z = frame.depth[(static_cast<std::size_t>(v) * k.width) + u];
                if (!std::isfinite(z))
                {
                    continue;
                }
                const Eigen::Vector3d point =
                    pose * Eigen::Vector3d((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z);
                if ((point.array() >= box.low.array() - 0.01).all() &&
                    (point.array() <= box.high.array() + 0.01).all())
                {
                    full[(static_cast<std::size_t>(v) * k.width) + u] = 255;
                    x0                                                = std::min(x0, u);
                    y0                                                = std::min(y0, v);
                    x1                                                = std::max(x1, u);
                    y1                                                = std::max(y1, v);
                }
            }
        }
        if (x1 < 0)
        {
            continue;
        }
        std::vector<std::uint8_t> crop(static_cast<std::size_t>(x1 - x0 + 1) * (y1 - y0 + 1));
        for (int v = y0; v <= y1; ++v)
        {
            for (int u = x0; u <= x1; ++u)
            {
                crop[(static_cast<std::size_t>(v - y0) * (x1 - x0 + 1)) + (u - x0)] =
                    full[(static_cast<std::size_t>(v) * k.width) + u];
            }
        }
        frame.masks.push_back(std::move(crop));
        MaskInput input;
        input.label  = box.label;
        input.score  = 0.9F;
        input.x      = x0;
        input.y      = y0;
        input.width  = x1 - x0 + 1;
        input.height = y1 - y0 + 1;
        frame.inputs.push_back(input);
        frame.hues.push_back(box.hue);
    }
    for (std::size_t i = 0; i < frame.inputs.size(); ++i)
    {
        frame.inputs[i].mask = frame.masks[i].data();
    }
    frame.input.stamp = stamp;
    frame.input.depth = { frame.depth.data(), k.width, k.height, static_cast<std::size_t>(k.width) };
    frame.input.intrinsics      = k;
    frame.input.map_from_camera = pose;
    return frame;
}

inline const Box kTable{ "table", { 2.0, 1.0, 0.0 }, { 3.2, 1.8, 0.75 } };

inline const Box kMug{ "mug", { 2.5, 1.3, 0.75 }, { 2.58, 1.38, 0.85 } };

inline const Box kWall{ "wall", { -1.0, 5.0, 0.0 }, { 8.0, 5.2, 2.5 } };

/// Fuses a rendered frame as the node's camera path does: each mask lifted through the frame's
/// depth, then the frame itself, which shows what is gone.
inline FusionOutcome
fuse(ObjectMap& map, const Frame& frame, FrameMotion motion = FrameMotion::kStill)
{
    ObservationBatch  batch(std::size_t{ 1 } << 20, std::size_t{ 1 } << 20);
    const Intrinsics& k = frame.input.intrinsics;
    for (std::size_t n = 0; n < frame.inputs.size(); ++n)
    {
        const MaskInput&           mask = frame.inputs[n];
        std::optional<Observation> observation =
            liftMask(mask, frame.input, map.liftParams(), batch);
        if (!observation)
        {
            continue;
        }
        observation->motion = motion;
        if (frame.hues[n] >= 0)
        {
            observation->colour.emplace(ColourSignature{});
            observation->colour->at(static_cast<std::size_t>(frame.hues[n])) = 1.0F;
        }
        observation->crop = CropView{ .x            = mask.x,
                                      .y            = mask.y,
                                      .width        = mask.width,
                                      .height       = mask.height,
                                      .image_width  = k.width,
                                      .image_height = k.height,
                                      .cx           = static_cast<float>(k.cx),
                                      .cy           = static_cast<float>(k.cy) };
        batch.add(*observation);
    }
    batch.add(SourceView{ DepthView{ .stamp           = frame.input.stamp,
                                     .depth           = frame.input.depth,
                                     .intrinsics      = k,
                                     .map_from_camera = frame.input.map_from_camera,
                                     .motion          = motion } });
    return map.integrate(batch, frame.input.stamp);
}

inline int countActive(const ObjectMap& map)
{
    return static_cast<int>(
        std::count_if(map.objects().begin(), map.objects().end(), [](const MappedObject& o) {
            return o.state == ObjectState::kActive;
        }));
}

inline const MappedObject* byLabel(const ObjectMap& map, const std::string& label)
{
    for (const MappedObject& object : map.objects())
    {
        if (object.label() == label && object.state != ObjectState::kRemoved)
        {
            return &object;
        }
    }
    return nullptr;
}

}  // namespace canopy

#endif  // CANOPY__TEST__OBJECT_SCENE_HPP_
