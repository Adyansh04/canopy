/**
 * @file pace.cpp
 * @brief How a robot's pace is picked.
 */

#include "canopy/frames/pace.hpp"

namespace canopy
{

std::optional<PaceMode> paceModeNamed(std::string_view name)
{
    if (name == "auto")
    {
        return PaceMode::kAuto;
    }
    if (name == "explore")
    {
        return PaceMode::kExplore;
    }
    if (name == "routine")
    {
        return PaceMode::kRoutine;
    }
    return std::nullopt;
}

std::string_view paceName(Pace pace) { return pace == Pace::kExplore ? "explore" : "routine"; }

PaceKeeper::PaceKeeper(PaceMode mode, double idle_s)
  : mode_(mode)
  , idle_s_(idle_s)
{}

void PaceKeeper::hold(PaceMode mode, double until_s)
{
    if (mode == PaceMode::kAuto)
    {
        held_.reset();
        return;
    }
    held_ = Held{ .mode = mode, .until_s = until_s };
}

Pace PaceKeeper::at(double now, bool known_world) const
{
    const PaceMode mode = held_ && now < held_->until_s ? held_->mode : mode_;
    if (mode != PaceMode::kAuto)
    {
        return mode == PaceMode::kExplore ? Pace::kExplore : Pace::kRoutine;
    }
    const bool called = called_s_ && now - *called_s_ < idle_s_;
    return called || !known_world ? Pace::kExplore : Pace::kRoutine;
}

}  // namespace canopy
