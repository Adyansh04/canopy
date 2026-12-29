#ifndef CANOPY__OBJECTS__TARGET_TRACKER_HPP_
#define CANOPY__OBJECTS__TARGET_TRACKER_HPP_

/**
 * @file target_tracker.hpp
 * @brief Which of the things a frame shows is the one being tracked, and where it is heading.
 */

#include <Eigen/Core>
#include <cstddef>
#include <optional>
#include <span>

#include "canopy/observations/colour_signature.hpp"

namespace canopy
{

/// When a thing of the target's kind is the target.
struct TargetTrackerParams
{
    double gate_m    = 0.6;  ///< How far it may show from where it should be, m.
    double top_speed = 2.0;  ///< And farther by this for each second since it was seen, m/s.
    double lost_s    = 3.0;  ///< Unseen for longer, it is taken up again wherever it shows, s.
};

/// A thing of the target's kind in a frame.
struct Sighting
{
    Eigen::Vector2d                at;  ///< On the map, m.
    std::optional<ColourSignature> colour;
};

/**
 * @class TargetTracker
 * @brief Follows one of several like things from frame to frame.
 * @details Takes the sighting nearest to where the target should be by its last places, colours
 * telling apart those about as near. One not seen for `lost_s` is the likest thing in sight, and
 * the nearer to where it was the better.
 */
class TargetTracker
{
public:
    /**
     * @param params When a sighting is the target.
     * @param start Where the target was last known to be; without one the first sighting nearest to
     *        the viewer is it.
     */
    explicit TargetTracker(
        TargetTrackerParams params, std::optional<Eigen::Vector2d> start = std::nullopt);

    /**
     * @brief Takes what a frame shows.
     * @param stamp_s The frame's stamp, s; one older than the last frame taken changes nothing.
     * @param shown The things of the target's kind in it.
     * @param viewer Where the camera's robot stands, m.
     * @return Which of @p shown is the target; none when it does not show.
     */
    std::optional<std::size_t>
    take(double stamp_s, std::span<const Sighting> shown, const Eigen::Vector2d& viewer);

    /// Where it was when last seen, smoothed; none before the first sighting.
    [[nodiscard]] const std::optional<Eigen::Vector2d>& at() const { return at_; }

    /// How it moved then, m/s.
    [[nodiscard]] const Eigen::Vector2d& velocity() const { return velocity_; }

    /// When it was last seen, s; 0 before the first sighting.
    [[nodiscard]] double seenAt() const { return seen_s_; }

private:
    /// How ill @p sighting fits the target, or none when it cannot be it.
    [[nodiscard]] std::optional<double>
         misfit(const Sighting& sighting, double since_s, const Eigen::Vector2d& viewer) const;
    void moveTo(double stamp_s, const Sighting& sighting);

    TargetTrackerParams            params_;
    std::optional<Eigen::Vector2d> start_;
    std::optional<Eigen::Vector2d> at_;
    Eigen::Vector2d                velocity_ = Eigen::Vector2d::Zero();
    std::optional<ColourSignature> colour_;
    double                         seen_s_ = 0.0;
};

}  // namespace canopy

#endif  // CANOPY__OBJECTS__TARGET_TRACKER_HPP_
