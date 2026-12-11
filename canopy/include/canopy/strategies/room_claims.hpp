#ifndef CANOPY__STRATEGIES__ROOM_CLAIMS_HPP_
#define CANOPY__STRATEGIES__ROOM_CLAIMS_HPP_

/**
 * @file room_claims.hpp
 * @brief Which robot works in which room, so robots that share a world model keep apart.
 */

#include <map>
#include <string>

namespace canopy
{

/**
 * @class RoomClaims
 * @brief A room belongs to one robot until that robot gives it up or its claim runs out.
 * @details The strategies of every robot share one. A claim lasts claim_timeout_s from its latest
 * renewal, so a robot that stops asking frees its room for the others. Not thread-safe: the
 * strategies use it on the planner's thread.
 */
class RoomClaims
{
public:
    /// @param claim_timeout_s How long a claim lasts without renewal, s; at least 0.
    explicit RoomClaims(double claim_timeout_s);

    /// Claims or renews @p room for @p robot at @p now_s; false when another robot holds it.
    bool claim(const std::string& room, const std::string& robot, double now_s);

    /// Whether @p robot may work in @p room at @p now_s: nobody holds it, or @p robot does.
    [[nodiscard]] bool openTo(const std::string& room, const std::string& robot, double now_s) const;

    /// The robot holding @p room at @p now_s; empty when none does.
    [[nodiscard]] std::string holder(const std::string& room, double now_s) const;

    /// Gives @p room up when @p robot holds it.
    void release(const std::string& room, const std::string& robot);

private:
    struct Claim
    {
        std::string robot;
        double      until_s = 0.0;
    };

    double                       timeout_s_;
    std::map<std::string, Claim> claims_;  // By room id.
};

}  // namespace canopy

#endif  // CANOPY__STRATEGIES__ROOM_CLAIMS_HPP_
