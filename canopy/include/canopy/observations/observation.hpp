#ifndef CANOPY__OBSERVATIONS__OBSERVATION_HPP_
#define CANOPY__OBSERVATIONS__OBSERVATION_HPP_

/**
 * @file observation.hpp
 * @brief What every source hands fusion: detections in the map frame, and the free space it saw.
 *
 * A source turns its own input (masks over depth, 3D detections, a LiDAR scan) into observations
 * and views in an ObservationBatch, and fusion reads nothing else. The batch's memory comes from
 * an arena that returns to its first block between steps, so a step that fits allocates nothing
 * (C++ Core Guidelines Per.14 and Per.15).
 */

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/observations/colour_signature.hpp"

namespace canopy
{

/// Index of a configured source.
using SourceId = std::uint16_t;
/// No source: what time or housekeeping did.
inline constexpr SourceId kNoSource = std::numeric_limits<SourceId>::max();
/// Index of a configured robot.
using RobotId = std::uint16_t;

/// Still frames fuse fully; frames taken while moving only add evidence.
enum class FrameMotion : std::uint8_t
{
    kStill,   ///< The sensor held still for the frame.
    kMoving,  ///< The sensor moved during the frame.
};

/// A box a source measured: upright, turned about the map's z axis.
struct OrientedBox
{
    Eigen::Vector3f centre = Eigen::Vector3f::Zero();  ///< Map frame, m.
    Eigen::Vector3f size   = Eigen::Vector3f::Zero();  ///< Along the box's own axes, m.
    float           yaw    = 0.0F;                     ///< About the map's z axis, rad.
};

/// Where a detection sat in its camera image: what makes one view of an object better than another.
struct CropView
{
    int   x            = 0;     ///< Left of the detection's region, px.
    int   y            = 0;     ///< Top of the detection's region, px.
    int   width        = 0;     ///< px.
    int   height       = 0;     ///< px.
    int   image_width  = 0;     ///< px.
    int   image_height = 0;     ///< px.
    float cx           = 0.0F;  ///< The camera's principal point, px.
    float cy           = 0.0F;  ///< px.
};

/// One detection from any source, already in the map frame.
struct Observation
{
    SourceId                         source = 0;
    RobotId                          robot  = 0;
    double                           stamp  = 0.0;  ///< When it was measured, s.
    FrameMotion                      motion = FrameMotion::kStill;
    std::string_view                 label;         ///< Held by the batch.
    float                            score = 0.0F;  ///< The detector's confidence, 0..1.
    std::span<const Eigen::Vector3f> points;        ///< Map frame, m; held by the batch.
    std::optional<OrientedBox>       box;           ///< When the source measures one.
    std::span<const float>           embedding;     ///< Empty, or L2-normalised; held by the batch.
    std::optional<CropView>          crop;          ///< When an image shows it.
    std::optional<ColourSignature>   colour;        ///< When a sharp one shows it in colour.
    /// Whether the view went past its top, when the source can tell; else read from the points.
    std::optional<bool> top_seen;
    /// Whether the points are the faces of a box that was measured, which is all of the thing, and
    /// not the surface a sensor saw of it.
    bool                           whole         = false;
    Eigen::Vector3f                sensor_origin = Eigen::Vector3f::Zero();  ///< Map frame, m.
    std::optional<Eigen::Vector3f> base_origin;  ///< Where the robot's base stood, map frame, m.
};

/// Free space a camera saw: the evidence behind coverage, absence and ray clearing.
struct DepthView
{
    SourceId          source = 0;
    double            stamp  = 0.0;  ///< s.
    DepthImage        depth;         ///< Rows of the source's message, valid for the step.
    Intrinsics        intrinsics;
    Eigen::Isometry3d map_from_camera  = Eigen::Isometry3d::Identity();
    FrameMotion       motion           = FrameMotion::kStill;
    bool              credits_coverage = true;  ///< Counts towards what the camera has seen.
};

/// Free space a LiDAR saw.
struct ScanView
{
    SourceId                         source = 0;
    double                           stamp  = 0.0;  ///< s.
    std::span<const Eigen::Vector3f> points;        ///< Map frame, m; held by the batch.
    Eigen::Vector3f                  origin = Eigen::Vector3f::Zero();  ///< Map frame, m.
    /// Taken while the robot hardly turned: one swept in a turn puts everything beside its place.
    bool steady = true;
};

using SourceView = std::variant<DepthView, ScanView>;

/**
 * @class ObservationBatch
 * @brief One ingest step's observations and views, and the memory they use.
 * @details Points, embeddings and labels live in the batch's arena; clear() returns it to its
 * first block. Scratch memory for one source's work within the step (lifting one mask, say)
 * comes from a second arena that releaseScratch() empties. Neither touches the heap while what a
 * step needs fits in the first blocks.
 *
 * @warning A DepthView borrows its source's image: the source keeps it until the step ends.
 */
class ObservationBatch
{
public:
    /**
     * @param arena_bytes   The first block of what the step keeps, bytes.
     * @param scratch_bytes The first block of scratch memory, bytes.
     * @param upstream      Where memory past the first blocks comes from.
     */
    explicit ObservationBatch(
        std::size_t                arena_bytes   = std::size_t{ 4 } << 20,
        std::size_t                scratch_bytes = std::size_t{ 4 } << 20,
        std::pmr::memory_resource* upstream      = std::pmr::get_default_resource());

    // The vectors hold pointers into the arenas: the batch stays where it was made.
    ObservationBatch(const ObservationBatch&)            = delete;
    ObservationBatch& operator=(const ObservationBatch&) = delete;
    ObservationBatch(ObservationBatch&&)                 = delete;
    ObservationBatch& operator=(ObservationBatch&&)      = delete;
    ~ObservationBatch()                                  = default;

    /// Room for @p count points, valid until clear().
    [[nodiscard]] std::span<Eigen::Vector3f> allocatePoints(std::size_t count);
    /// Room for @p count floats, valid until clear().
    [[nodiscard]] std::span<float> allocateFloats(std::size_t count);
    /// A copy of @p text, valid until clear().
    [[nodiscard]] std::string_view keepText(std::string_view text);

    void add(const Observation& observation);
    void add(const SourceView& view);

    [[nodiscard]] std::span<const Observation> observations() const { return observations_; }
    [[nodiscard]] std::span<const SourceView>  views() const { return views_; }
    /// Leaves out the observations that @p left_out, called once with each in turn, says yes to.
    template <std::predicate<const Observation&> LeftOut>
    void leaveOut(LeftOut left_out)
    {
        std::erase_if(observations_, std::move(left_out));
    }
    /// The views, for what their sources cannot know, such as how the robot moved.
    [[nodiscard]] std::span<SourceView> views() { return views_; }
    [[nodiscard]] bool empty() const { return observations_.empty() && views_.empty(); }

    /// Memory for work within the step, valid until releaseScratch().
    [[nodiscard]] std::pmr::memory_resource* scratch() { return &scratch_; }
    /// Returns the scratch memory to its first block.
    void releaseScratch() { scratch_.release(); }

    /// Empties the batch; its memory returns to the first blocks.
    void clear();

private:
    std::vector<std::byte>              first_block_;
    std::vector<std::byte>              scratch_block_;
    std::pmr::monotonic_buffer_resource arena_;
    std::pmr::monotonic_buffer_resource scratch_;
    std::pmr::vector<Observation>       observations_;
    std::pmr::vector<SourceView>        views_;
};

}  // namespace canopy

#endif  // CANOPY__OBSERVATIONS__OBSERVATION_HPP_
