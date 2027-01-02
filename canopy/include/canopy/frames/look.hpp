/**
 * @file look.hpp
 * @brief A look asked for now: which frames it needs from each camera, and when it has seen enough.
 */

#ifndef CANOPY__FRAMES__LOOK_HPP_
#define CANOPY__FRAMES__LOOK_HPP_

#include <Eigen/Geometry>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace canopy
{

/// How many frames a look takes of what it looks at.
struct LookRule
{
    int min_frames = 2;  ///< Two sightings confirm an object, and two misses take one for gone.
    /// While something in view stays in doubt, no more than these: an object seen a moment ago is
    /// given up after six or seven looks through its place.
    int max_frames = 7;
    /// Between two frames of a camera, s: far enough apart to count as two looks.
    double gap_s = 1.0;
};

/**
 * @class Look
 * @brief One look through one or more cameras, from the request to the last detections fused.
 * @details It wants min_frames from each camera, and one more at a time while the last one left
 * something in doubt, up to max_frames. Frames are counted as their detections are fused, so it
 * works with a detector that answers keyframes and with one that reads the camera itself.
 * Cameras go by their place in the node's list.
 */
class Look
{
public:
    /**
     * @param asked_s Only frames taken from here on count, s.
     * @param cameras The cameras it looks through.
     * @param rule    How many frames it takes.
     */
    Look(double asked_s, std::span<const std::size_t> cameras, LookRule rule);

    /// Whether it looks through @p camera.
    [[nodiscard]] bool through(std::size_t camera) const { return viewOf(camera) != nullptr; }

    /// Whether the look needs what the still frame @p camera took at @p stamp_s shows.
    [[nodiscard]] bool needs(std::size_t camera, double stamp_s) const;

    /// Whether that frame should go to the detector for it: needed, and none sent before it is
    /// still to be answered.
    [[nodiscard]] bool wants(std::size_t camera, double stamp_s) const;

    /// The frame went to the detector.
    void sent(std::size_t camera, double stamp_s);

    /// A still frame's detections are in the map; @p in_doubt when another look has to settle
    /// something in it.
    void fused(std::size_t camera, double stamp_s, bool in_doubt);

    /// Every camera has shown enough.
    [[nodiscard]] bool done() const;

    /// The cameras that have not, in the order given.
    [[nodiscard]] std::vector<std::size_t> waitingFor() const;

    /// Frames fused so far, over all cameras.
    [[nodiscard]] int frames() const;

    /// Of those, the ones @p camera took.
    [[nodiscard]] int frames(std::size_t camera) const;

private:
    struct View
    {
        std::size_t camera   = 0;
        int         sent     = 0;
        int         fused    = 0;
        double      sent_s   = -std::numeric_limits<double>::infinity();  // The last one's stamp.
        double      fused_s  = -std::numeric_limits<double>::infinity();
        bool        in_doubt = false;  // After the last one fused.
    };

    [[nodiscard]] bool        enough(const View& view) const;
    [[nodiscard]] const View* viewOf(std::size_t camera) const;

    double            asked_s_;
    LookRule          rule_;
    std::vector<View> views_;
};

/// Where a robot stops to look.
struct Stop
{
    Eigen::Vector2d     at = Eigen::Vector2d::Zero();  ///< Map frame, m.
    std::vector<double> headings_rad;                  ///< The ways it faces there.
    double              reach_m  = 0.3;   ///< It stands there when its base is this near, m...
    double              turn_rad = 0.35;  ///< ...and faces a way turned less than this from it.
};

/**
 * @class StopLook
 * @brief The looks a stop takes, one for each way the robot faces there.
 * @details A frame counts for the way the robot faced when it was taken: one from before it turned
 * shows something else.
 */
class StopLook
{
public:
    /// @param each What each way takes.
    StopLook(Stop stop, const Look& each);

    /// The look that a frame serves when the robot's base stands at @p base, map frame; null for
    /// one taken elsewhere or facing none of the ways.
    [[nodiscard]] Look* from(const Eigen::Isometry3d& base);

private:
    Stop              stop_;
    std::vector<Look> looks_;  // In the order of the headings.
};

}  // namespace canopy

#endif  // CANOPY__FRAMES__LOOK_HPP_
