#ifndef CANOPY__OBSERVATIONS__CAMERA_LIFT_HPP_
#define CANOPY__OBSERVATIONS__CAMERA_LIFT_HPP_

/**
 * @file camera_lift.hpp
 * @brief Instance masks over depth into observations: a camera's way into fusion.
 */

#include <Eigen/Geometry>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/observations/observation.hpp"

namespace canopy
{

/// One mask from one frame, before it is lifted.
struct MaskInput
{
    std::string         label;
    float               score  = 0.0F;
    int                 x      = 0;  ///< Region of interest in the image, px.
    int                 y      = 0;
    int                 width  = 0;
    int                 height = 0;
    const std::uint8_t* mask   = nullptr;  ///< width x height, 0 outside the instance.
    std::vector<float>  embedding;         ///< Optional, L2-normalised.
};

/// The frame the masks were cut from.
struct FrameInput
{
    double            stamp = 0.0;  ///< s.
    DepthImage        depth;
    Intrinsics        intrinsics;
    Eigen::Isometry3d map_from_camera = Eigen::Isometry3d::Identity();
    /// The map in the robot's base frame at the frame's stamp, for LiftParams::self_box.
    std::optional<Eigen::Isometry3d> base_from_map;
};

/// How a mask is lifted.
struct LiftParams
{
    double voxel      = 0.04;  ///< The object map's voxel edge, m.
    double min_depth  = 0.25;  ///< Nearer depth is ignored, m.
    double max_depth  = 4.5;   ///< Farther depth is ignored, m.
    double floor_cut  = 0.03;  ///< Points lower than this are floor, m.
    int    max_points = 4000;  ///< Mask pixels read at most, evenly spaced.
    int    min_voxels = 4;     ///< A cluster with fewer voxels is no thing.
    /// The robot's own body in its base frame: points in it are dropped. Empty drops none.
    Eigen::AlignedBox3d self_box;
};

/**
 * @brief What one mask shows, as an observation in the map frame.
 * @details The mask's pixels are read from two pixels in from its edge (small masks keep their
 * rim), evenly thinned to max_points, lifted through the depth image, voxelised, and cut to the
 * 26-connected cluster that most of them fall in: what the mask caught of the wall behind falls
 * away. The observation holds one point per kept voxel, its centre. The view went past the
 * object's top when its highest voxels show below the image's top tenth.
 *
 * @param mask   The mask; its label and embedding are copied into @p batch.
 * @param frame  The depth frame it was cut from.
 * @param params How to lift.
 * @param batch  Holds the observation's points, label and embedding; its scratch memory is used
 *               and released.
 * @return The observation, its source, robot, motion and crop left for the caller, or nullopt
 *         when fewer than min_voxels of it are in range.
 */
[[nodiscard]] std::optional<Observation> liftMask(
    const MaskInput& mask, const FrameInput& frame, const LiftParams& params,
    ObservationBatch& batch);

/**
 * @brief Each cluster under one mask that may be its thing, for who knows better than the mask
 * which one is, as when a door frame hides most of a person and the mask covers more of the wall.
 * @details As liftMask(), whose cluster comes first, then those that at least @p least_share of the
 * mask's pixels fall in, in order.
 */
[[nodiscard]] std::vector<Observation> liftParts(
    const MaskInput& mask, const FrameInput& frame, const LiftParams& params,
    ObservationBatch& batch, double least_share);

/**
 * @brief Whether @p mask covers no thing but a picture of one: a shadow on a wall, or a poster.
 * @details What lies around its outline is the same surface as what it covers. A thing stands out
 * from what is behind it, also one that leans on a wall. Where something nearer cuts the outline
 * off, as a door frame does, or nothing was measured, it tells nothing; told too little, the mask
 * counts as a thing.
 * @param mask  The mask.
 * @param depth The depth image it was cut from, of the same size as the picture.
 */
[[nodiscard]] bool isPicture(const MaskInput& mask, const DepthImage& depth);

/**
 * @brief Whether any of @p places lies within the box around @p points, or within @p margin_m of it.
 * @details For a robot's own arm, which a detector takes for whatever it is asked for: the box
 * around such a detection holds a wrist or a palm.
 */
[[nodiscard]] bool holdsAny(
    std::span<const Eigen::Vector3f> points, std::span<const Eigen::Vector3f> places,
    float margin_m);

/// The share of @p part's pixels that @p whole covers, 0 to 1; 0 for an empty mask.
[[nodiscard]] double coveredShare(const MaskInput& part, const MaskInput& whole);

}  // namespace canopy

#endif  // CANOPY__OBSERVATIONS__CAMERA_LIFT_HPP_
