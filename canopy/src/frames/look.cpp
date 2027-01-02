/**
 * @file look.cpp
 * @brief The frames a look asks for and counts.
 */

#include "canopy/frames/look.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>

namespace canopy
{

Look::Look(double asked_s, std::span<const std::size_t> cameras, LookRule rule)
  : asked_s_(asked_s)
  , rule_(rule)
{
    for (const std::size_t camera : cameras)
    {
        views_.push_back({ .camera = camera });
    }
}

const Look::View* Look::viewOf(std::size_t camera) const
{
    const auto found = std::ranges::find(views_, camera, &View::camera);
    return found != views_.end() ? &*found : nullptr;
}

bool Look::enough(const View& view) const
{
    return view.fused >= rule_.min_frames && (!view.in_doubt || view.fused >= rule_.max_frames);
}

bool Look::needs(std::size_t camera, double stamp_s) const
{
    const View* view = viewOf(camera);
    return view != nullptr && stamp_s >= asked_s_ && !enough(*view) &&
           stamp_s - view->fused_s >= rule_.gap_s;
}

bool Look::wants(std::size_t camera, double stamp_s) const
{
    if (!needs(camera, stamp_s))
    {
        return false;
    }
    const View& view = *viewOf(camera);
    // Past the first frames, whether another is needed shows only once the last is fused.
    return stamp_s - view.sent_s >= rule_.gap_s &&
           (view.sent < rule_.min_frames || view.sent <= view.fused);
}

void Look::sent(std::size_t camera, double stamp_s)
{
    const auto view = std::ranges::find(views_, camera, &View::camera);
    if (view != views_.end() && stamp_s >= asked_s_)
    {
        ++view->sent;
        view->sent_s = stamp_s;
    }
}

void Look::fused(std::size_t camera, double stamp_s, bool in_doubt)
{
    const auto view = std::ranges::find(views_, camera, &View::camera);
    // Frames of one instant show one thing: a detector reading the stream answers many a second.
    if (view == views_.end() || stamp_s < asked_s_ || stamp_s - view->fused_s < rule_.gap_s)
    {
        return;
    }
    ++view->fused;
    view->fused_s  = stamp_s;
    view->in_doubt = in_doubt;
}

bool Look::done() const
{
    return std::ranges::all_of(views_, [this](const View& view) { return enough(view); });
}

std::vector<std::size_t> Look::waitingFor() const
{
    std::vector<std::size_t> cameras;
    for (const View& view : views_)
    {
        if (!enough(view))
        {
            cameras.push_back(view.camera);
        }
    }
    return cameras;
}

int Look::frames() const
{
    int frames = 0;
    for (const View& view : views_)
    {
        frames += view.fused;
    }
    return frames;
}

int Look::frames(std::size_t camera) const
{
    const View* view = viewOf(camera);
    return view != nullptr ? view->fused : 0;
}

StopLook::StopLook(Stop stop, const Look& each)
  : stop_(std::move(stop))
  , looks_(stop_.headings_rad.size(), each)
{}

Look* StopLook::from(const Eigen::Isometry3d& base)
{
    if (looks_.empty() || (base.translation().head<2>() - stop_.at).norm() > stop_.reach_m)
    {
        return nullptr;
    }
    const Eigen::Vector3d ahead = base.linear().col(0);
    const auto            off   = [yaw = std::atan2(ahead.y(), ahead.x())](double heading) {
        return std::abs(std::remainder(yaw - heading, 2.0 * std::numbers::pi));
    };
    const auto faced = std::ranges::min_element(stop_.headings_rad, {}, off);
    return off(*faced) <= stop_.turn_rad ?
               &looks_[static_cast<std::size_t>(faced - stop_.headings_rad.begin())] :
               nullptr;
}

}  // namespace canopy
