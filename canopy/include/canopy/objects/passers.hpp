#ifndef CANOPY__OBJECTS__PASSERS_HPP_
#define CANOPY__OBJECTS__PASSERS_HPP_

/**
 * @file passers.hpp
 * @brief Who passes through and never stays: people, kept apart from the map and soon forgotten.
 */

#include <Eigen/Core>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "canopy/objects/target_tracker.hpp"
#include "canopy/observations/observation.hpp"

namespace canopy
{

/// Somebody or something that passes through, as last seen.
struct Passer
{
    std::uint32_t id = 0;  ///< From 1; never given twice.
    std::string   label;
    RobotId       robot = 0;  ///< Whose sensor saw it last.
    TargetTracker tracker;    ///< Where it is and how it moves.
};

/**
 * @class Passers
 * @brief Those in sight lately, each with one id from frame to frame.
 */
class Passers
{
public:
    /**
     * @param params When a sighting is somebody known; `lost_s` is not used.
     * @param forget_s How long after the last sighting somebody is forgotten, s.
     */
    Passers(TargetTrackerParams params, double forget_s);

    /**
     * @brief Takes what one frame shows of one kind.
     * @param stamp_s The frame's stamp, s. A frame older than somebody's last sighting moves nobody.
     * @param label Their kind.
     * @param robot The robot whose sensor it is.
     * @param shown Those the frame shows.
     * @param viewer Where that robot stands, m.
     */
    void take(
        double stamp_s, std::string_view label, RobotId robot, std::vector<Sighting> shown,
        const Eigen::Vector2d& viewer);

    /// Forgets those not seen lately; whether there were any.
    bool forget(double now_s);

    [[nodiscard]] const std::vector<Passer>& seen() const { return seen_; }

private:
    TargetTrackerParams params_;
    double              forget_s_;
    std::vector<Passer> seen_;
    std::uint32_t       last_id_ = 0;
};

}  // namespace canopy

#endif  // CANOPY__OBJECTS__PASSERS_HPP_
