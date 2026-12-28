#ifndef CANOPY__OBJECTS__FRAME_ALIGNMENT_HPP_
#define CANOPY__OBJECTS__FRAME_ALIGNMENT_HPP_

/**
 * @file frame_alignment.hpp
 * @brief The shift all things of one frame share: the pose it was taken with is off, not the things.
 *
 * A localiser is a few decimetres and degrees off now and then. A mug is then seen beside its place,
 * and its place seen empty. One thing out of place has been moved; when things on different furniture
 * are all out of place by the same step and turn, the robot is not where it thinks it is.
 */

#include <Eigen/Geometry>
#include <optional>
#include <span>

namespace canopy
{

/// A thing a frame shows, and the one on the map it is taken for.
struct SeenAndMapped
{
    Eigen::Vector2d seen = Eigen::Vector2d::Zero();  ///< Its middle, as the frame's pose has it, m.
    Eigen::Vector2d mapped = Eigen::Vector2d::Zero();  ///< And as the map has it.
    /// What it stands on, by id, or its own id on the floor: things on one table move with it, and
    /// speak with one voice.
    int base = 0;
};

struct AlignmentParams
{
    double max_shift_m  = 0.6;   ///< A pose farther off than this is no drift.
    double max_turn_rad = 0.17;  ///< Nor one turned more.
    double agree_m      = 0.1;   ///< Things this near where the shift puts them agree on it.
    double least_m      = 0.05;  ///< Less than this of a shift is left alone: it is noise.
    int    min_bases    = 2;     ///< At least so many bases agree...
    int    min_things   = 3;     ///< ...and so many things.
    double min_share    = 0.6;   ///< Of all the things paired.
};

/**
 * @brief The shift the things of a frame share, if they do.
 * @return What takes a point as the frame's pose has it to where the map has it; nullopt when the
 * pose agrees with the map, or too few things tell.
 */
[[nodiscard]] std::optional<Eigen::Isometry2d>
sharedShift(std::span<const SeenAndMapped> things, const AlignmentParams& params);

}  // namespace canopy

#endif  // CANOPY__OBJECTS__FRAME_ALIGNMENT_HPP_
