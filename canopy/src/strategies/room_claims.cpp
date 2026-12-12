/**
 * @file room_claims.cpp
 * @brief Claims of rooms by robots, renewed while worked in and run out when not.
 */

#include "canopy/strategies/room_claims.hpp"

#include <algorithm>

namespace canopy
{

RoomClaims::RoomClaims(double claim_timeout_s)
  : timeout_s_(std::max(claim_timeout_s, 0.0))
{}

bool RoomClaims::claim(const std::string& room, const std::string& robot, double now_s)
{
    if (!openTo(room, robot, now_s))
    {
        return false;
    }
    claims_[room] = Claim{ .robot = robot, .until_s = now_s + timeout_s_ };
    return true;
}

bool RoomClaims::openTo(const std::string& room, const std::string& robot, double now_s) const
{
    const std::string held = holder(room, now_s);
    return held.empty() || held == robot;
}

std::string RoomClaims::holder(const std::string& room, double now_s) const
{
    const auto claim = claims_.find(room);
    return claim != claims_.end() && claim->second.until_s >= now_s ? claim->second.robot :
                                                                      std::string();
}

void RoomClaims::release(const std::string& room, const std::string& robot)
{
    const auto claim = claims_.find(room);
    if (claim != claims_.end() && claim->second.robot == robot)
    {
        claims_.erase(claim);
    }
}

}  // namespace canopy
