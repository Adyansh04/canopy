/**
 * @file test_pace.cpp
 * @brief When a robot is taken to explore, and how a mission holds a pace.
 */

#include <gmock/gmock.h>

#include <limits>

#include "canopy/frames/pace.hpp"

namespace canopy
{
namespace
{

constexpr double kIdle    = 180.0;
constexpr double kForever = std::numeric_limits<double>::infinity();

TEST(Pace, ARobotAskingForViewpointsExploresUntilItIsDone)
{
    PaceKeeper keeper(PaceMode::kAuto, kIdle);
    EXPECT_EQ(keeper.at(10.0, true), Pace::kRoutine);
    keeper.exploring(10.0);
    EXPECT_EQ(keeper.at(10.0, true), Pace::kExplore);
    keeper.exploring(100.0);
    EXPECT_EQ(keeper.at(279.0, true), Pace::kExplore);
    keeper.finished();
    EXPECT_EQ(keeper.at(280.0, true), Pace::kRoutine);
}

TEST(Pace, AnExplorationNobodyGoesOnWithEndsAfterTheIdleTime)
{
    PaceKeeper keeper(PaceMode::kAuto, kIdle);
    keeper.exploring(10.0);
    EXPECT_EQ(keeper.at(189.0, true), Pace::kExplore);
    EXPECT_EQ(keeper.at(191.0, true), Pace::kRoutine);
}

TEST(Pace, AWorldNobodyExploredIsWatchedCloselyWhateverTheRobotDoes)
{
    // Driven by joystick, a robot maps without ever asking for a viewpoint.
    const PaceKeeper keeper(PaceMode::kAuto, kIdle);
    EXPECT_EQ(keeper.at(1000.0, false), Pace::kExplore);
}

TEST(Pace, AConfiguredModeHoldsWhateverTheRobotDoes)
{
    PaceKeeper routine(PaceMode::kRoutine, kIdle);
    routine.exploring(10.0);
    EXPECT_EQ(routine.at(11.0, false), Pace::kRoutine);
    const PaceKeeper explore(PaceMode::kExplore, kIdle);
    EXPECT_EQ(explore.at(11.0, true), Pace::kExplore);
}

TEST(Pace, WhatAMissionHoldsEndsByItselfOrWhenLetGo)
{
    PaceKeeper keeper(PaceMode::kAuto, kIdle);
    keeper.hold(PaceMode::kExplore, 40.0);
    EXPECT_EQ(keeper.at(39.0, true), Pace::kExplore);
    EXPECT_EQ(keeper.at(40.0, true), Pace::kRoutine);

    keeper.hold(PaceMode::kRoutine, kForever);
    keeper.exploring(50.0);
    EXPECT_EQ(keeper.at(51.0, true), Pace::kRoutine);
    keeper.hold(PaceMode::kAuto, kForever);
    EXPECT_EQ(keeper.at(51.0, true), Pace::kExplore);
}

TEST(Pace, OnlyTheThreeModesHaveNames)
{
    EXPECT_EQ(paceModeNamed("auto"), PaceMode::kAuto);
    EXPECT_EQ(paceModeNamed("explore"), PaceMode::kExplore);
    EXPECT_EQ(paceModeNamed("routine"), PaceMode::kRoutine);
    EXPECT_FALSE(paceModeNamed("Routine").has_value());
    EXPECT_FALSE(paceModeNamed("").has_value());
    EXPECT_EQ(paceName(Pace::kExplore), "explore");
    EXPECT_EQ(paceName(Pace::kRoutine), "routine");
}

}  // namespace
}  // namespace canopy
