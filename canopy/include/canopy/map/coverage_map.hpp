#ifndef CANOPY__MAP__COVERAGE_MAP_HPP_
#define CANOPY__MAP__COVERAGE_MAP_HPP_

/**
 * @file coverage_map.hpp
 * @brief What a camera has seen of the map, and how well.
 *
 * Three kinds of target share the occupancy grid's cells: floor (free cells), faces (the sides
 * of walls and furniture, i.e. occupied cells next to free space) and surfaces (the tops of
 * tables and shelves, registered once their objects are known). Each depth frame is lifted into
 * the map and every sample credits the target it lands on with a view quality from its range,
 * its angle to the surface and its distance from the image centre. A target is seen well enough
 * once its best view clears CoverageParams::well_seen. Measured coverage comes only from depth,
 * which already knows about the chair legs and table edges a 2D grid cannot represent.
 */

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <opencv2/core.hpp>
#include <optional>
#include <utility>
#include <vector>

#include "canopy/map/grid.hpp"

namespace canopy
{

enum class TargetKind : std::uint8_t
{
    kNone    = 0,
    kFloor   = 1,
    kFace    = 2,
    kSurface = 3,
};

struct CoverageParams
{
    double min_range    = 0.2;   ///< Closer samples are the robot itself or noise, m.
    double good_range   = 2.0;   ///< Full quality up to here, m.
    double max_range    = 4.0;   ///< Quality falls to zero here, m.
    double floor_band   = 0.06;  ///< Samples this close to z = 0 are floor, m.
    double face_min_z   = 0.10;  ///< Samples in this band credit the face of their cell, m.
    double face_max_z   = 2.0;
    double surface_band = 0.05;  ///< Samples this close to a surface's height credit it, m.
    /// A wall sample credits the face cell this near, m: AMCL puts walls up to 0.2 m off the map's.
    double face_reach = 0.25;
    /// A face SLAM redraws within this of an old one facing the same way keeps its credit, m.
    double face_redraw_reach       = 0.1;
    double floor_incidence_limit   = 1.40;  ///< Beyond this from the normal a view is useless, rad.
    double face_incidence_limit    = 1.31;
    double surface_incidence_limit = 1.48;
    double well_seen               = 0.35;  ///< Quality at which a target counts as seen.
    int    pixel_stride            = 4;     ///< Every n-th pixel in each direction is sampled.
    /// Seen longer ago than this, a target counts as unseen again to a search that asks, s; 0
    /// never ages.
    double max_age_s = 86400.0;
};

/// Pinhole intrinsics of the depth image, in pixels.
struct Intrinsics
{
    double fx     = 0.0;
    double fy     = 0.0;
    double cx     = 0.0;
    double cy     = 0.0;
    int    width  = 0;
    int    height = 0;

    friend bool operator==(const Intrinsics&, const Intrinsics&) = default;
};

/// A depth image in metres, row-major; `row_stride` is in floats. Non-finite or 0 is no return.
struct DepthImage
{
    const float* data       = nullptr;
    int          width      = 0;
    int          height     = 0;
    std::size_t  row_stride = 0;

    /// The depth at pixel (@p u, @p v), m; data borrowed from a message need not be aligned.
    [[nodiscard]] float at(int u, int v) const
    {
        float value = 0.0F;
        std::memcpy(&value, data + (static_cast<std::size_t>(v) * row_stride) + u, sizeof(float));
        return value;
    }
};

/// The top of a support object, registered once the object map knows it.
struct Surface
{
    int                      id     = 0;    ///< The owner's id, for bookkeeping only.
    double                   height = 0.0;  ///< m above the floor.
    std::vector<cv::Point2d> footprint;     ///< Map frame polygon.
};

/// Per-room counts of targets, and of those seen well enough.
struct CoverageTally
{
    int floor        = 0;
    int floor_seen   = 0;
    int face         = 0;
    int face_seen    = 0;
    int surface      = 0;
    int surface_seen = 0;
    int unobservable = 0;
};

/**
 * @brief The view quality of every floor, face and surface target on an occupancy grid.
 *
 * Targets are indexed by cell, row major on the grid's geometry. A surface's cells keep a quality
 * of their own, besides the quality of the floor or face in the same cell.
 */
/**
 * @brief What a planner wrote on a coverage map: targets written off, visits counted, and the
 *        last plan's predicted cells.
 * @details A planner on another thread works on a copy of the map that records these; the map it
 * was copied from replays them, so both agree without the map being shared across threads.
 */
struct CoverageJournal
{
    /// One write, by the method that made it.
    enum class Mark : std::uint8_t
    {
        kUnobservable,
        kSurfaceUnobservable,
        kAttempt,
        kSurfaceAttempt,
    };

    std::uint64_t                            revision = 0;  ///< The grid the indices refer to.
    GridGeometry                             geometry;      ///< That grid's geometry.
    std::vector<std::pair<Mark, int>>        marks;         ///< In the order they were made.
    std::optional<std::vector<std::uint8_t>> planned;       ///< The last setPlanned(), if any.
};

class CoverageMap
{
public:
    explicit CoverageMap(CoverageParams params = {});

    /**
     * @brief Rebuilds the targets for an occupancy grid.
     *
     * Qualities carry over: cell by cell on the same grid, by position when the grid grew or
     * shifted. A cell that changed kind keeps nothing it earned as the other kind.
     */
    void setMap(const cv::Mat& cells, const GridGeometry& geometry);

    /// Replaces the registered surfaces. Their cells keep their quality if they
    /// stay covered, unless the surface's top is found higher than before.
    void setSurfaces(const std::vector<Surface>& surfaces);

    /**
     * @brief Credits the targets a depth frame sees.
     *
     * @param depth           The frame, in metres.
     * @param intrinsics      Its pinhole model.
     * @param map_from_camera Pose of the optical frame (z forward, x right, y down) in the map.
     * @param stamp_s         When the frame was taken, s: what it sees well is seen as of then.
     * @return Targets whose quality improved.
     */
    std::size_t integrate(
        const DepthImage& depth, const Intrinsics& intrinsics,
        const Eigen::Isometry3d& map_from_camera, double stamp_s = 0.0);

    /**
     * @brief The quality of one view of a target; the measure prediction and measurement share.
     *
     * @param range         Distance from the camera, m.
     * @param cos_incidence Cosine of the angle between the view ray and the surface normal.
     * @param edge_weight   1 at the image centre, falling to 0 at its border.
     * @param kind          What was seen; each kind has its own incidence limit.
     */
    [[nodiscard]] float
    viewQuality(double range, double cos_incidence, double edge_weight, TargetKind kind) const;

    /// 1 at the image centre, 0 at the border: 1 - rho^4 of the larger normalised offset. Inline:
    /// the planner calls it for every predicted hit.
    [[nodiscard]] static float edgeWeight(double normalised_u, double normalised_v)
    {
        const double rho = std::min(1.0, std::max(std::abs(normalised_u), std::abs(normalised_v)));
        const double square = rho * rho;
        return static_cast<float>(1.0 - (square * square));
    }

    [[nodiscard]] TargetKind kind(int index) const
    {
        return static_cast<TargetKind>(kind_[static_cast<std::size_t>(index)]);
    }

    [[nodiscard]] float quality(int index) const
    {
        return static_cast<float>(quality_[static_cast<std::size_t>(index)]) / 255.0F;
    }

    [[nodiscard]] bool wellSeen(int index) const { return quality(index) >= params_.well_seen; }

    /// Slot of the surface over a cell, as surfaceHeight() takes it, or -1.
    [[nodiscard]] int surfaceAt(int index) const
    {
        return surface_at_[static_cast<std::size_t>(index)];
    }

    [[nodiscard]] float surfaceQuality(int index) const
    {
        return static_cast<float>(surface_quality_[static_cast<std::size_t>(index)]) / 255.0F;
    }

    [[nodiscard]] bool surfaceWellSeen(int index) const
    {
        return surfaceQuality(index) >= params_.well_seen;
    }

    /// Height of the surface with slot @p slot, as returned by surfaceAt().
    [[nodiscard]] double surfaceHeight(int slot) const
    {
        return surface_height_[static_cast<std::size_t>(slot)];
    }

    /// Unit normal of a face target, pointing into free space.
    [[nodiscard]] cv::Vec2f faceNormal(int index) const
    {
        return normal_[static_cast<std::size_t>(index)];
    }

    [[nodiscard]] bool unobservable(int index) const
    {
        return (flags_[static_cast<std::size_t>(index)] & kUnobservableFlag) != 0;
    }

    /// Marks a target no reachable standing pose can see, so the planner stops trying.
    void markUnobservable(int index)
    {
        note(CoverageJournal::Mark::kUnobservable, index);
        flags_[static_cast<std::size_t>(index)] |= kUnobservableFlag;
    }

    /// Counts a visit that was predicted to cover the target; returns the new count.
    int countAttempt(int index)
    {
        note(CoverageJournal::Mark::kAttempt, index);
        return bumpAttempts(index, kAttemptShift);
    }

    /// The same for the surface over cell @p index, which keeps a count of its own.
    int countSurfaceAttempt(int index)
    {
        note(CoverageJournal::Mark::kSurfaceAttempt, index);
        return bumpAttempts(index, kSurfaceAttemptShift);
    }

    /// Whether a target still needs a view: exists, not seen well enough, not written off.
    [[nodiscard]] bool pending(int index) const
    {
        const TargetKind k = kind(index);
        return k != TargetKind::kNone && !wellSeen(index) && !unobservable(index);
    }

    [[nodiscard]] bool surfaceUnobservable(int index) const
    {
        return (flags_[static_cast<std::size_t>(index)] & kSurfaceUnobservableFlag) != 0;
    }

    void markSurfaceUnobservable(int index)
    {
        note(CoverageJournal::Mark::kSurfaceUnobservable, index);
        flags_[static_cast<std::size_t>(index)] |= kSurfaceUnobservableFlag;
    }

    [[nodiscard]] bool surfacePending(int index) const
    {
        return surfaceAt(index) >= 0 && !surfaceWellSeen(index) && !surfaceUnobservable(index);
    }

    /**
     * @brief Counts per label of @p labels (CV_32S, same geometry); element 0 is unlabelled space.
     *
     * Targets written off unseen are left out of the floor, face and surface counts, which are
     * therefore of what can be seen. `unobservable` counts every target written off, seen after
     * all or not.
     *
     * @param since Targets last seen well before this, s, count as unseen; by default all that
     *              were ever seen well count.
     */
    [[nodiscard]] std::vector<CoverageTally> tally(
        const cv::Mat& labels, int count,
        double since = -std::numeric_limits<double>::infinity()) const;

    /// From when on a sighting is no old news at @p now_s, s (`max_age_s`); minus infinity when
    /// none ever is.
    [[nodiscard]] double freshSince(double now_s) const;

    /// When any target or surface was last seen well, s; minus infinity if none ever was.
    [[nodiscard]] double newestSeen() const;

    /// When the target at @p index was last seen well, s; minus infinity if never.
    [[nodiscard]] double seenAt(int index) const
    {
        return origin_s_ + seen_at_[static_cast<std::size_t>(index)];
    }

    /// When the surface at @p index was last seen well, s; minus infinity if never.
    [[nodiscard]] double surfaceSeenAt(int index) const
    {
        return origin_s_ + surface_seen_at_[static_cast<std::size_t>(index)];
    }

    /**
     * @brief Has every target that was last seen before @p stamp_s, s, count as never seen, so that
     * a plan made on this map looks at it again.
     */
    void forgetBefore(double stamp_s);

    /// The room label a target counts for: its cell's, or for a face the cell's it faces, since
    /// faces sit in occupied cells outside every room. Surfaces take @p index minus cellCount().
    [[nodiscard]] int roomOf(int index, const cv::Mat& labels) const;

    /// What is left for the camera, as an OccupancyGrid payload for RViz's costmap palette: 90
    /// (red) a target the plan will still see, 99 (cyan) one written off or that no pose in the
    /// last plan could see, 0 (clear) the rest.
    [[nodiscard]] std::vector<std::int8_t> statusGrid() const;

    /// Marks, for statusGrid() alone, which targets the last plan could see: @p predicted holds
    /// one flag per cell, then one per surface cell, as the planner counts them.
    void setPlanned(const std::vector<std::uint8_t>& predicted)
    {
        ++version_;
        if (journal_)
        {
            journal_->planned = predicted;
        }
        planned_ = predicted;
    }

    /// Starts recording the planner's writes on this map, a copy the planner owns.
    void startJournal()
    {
        journal_ = CoverageJournal{ .revision = revision_,
                                    .geometry = geometry_,
                                    .marks    = {},
                                    .planned  = {} };
    }

    /// @return What was recorded since startJournal(); recording stops.
    [[nodiscard]] CoverageJournal takeJournal()
    {
        CoverageJournal journal = journal_.value_or(CoverageJournal{ .revision = revision_,
                                                                     .geometry = geometry_,
                                                                     .marks    = {},
                                                                     .planned  = {} });
        journal_.reset();
        return journal;
    }

    /**
     * @brief Makes the writes recorded on a copy of this map.
     * @details Where this map's grid grew or shifted since the copy, each write goes to the cell
     * it has moved to, and one off the new grid is dropped; the planned targets are then left
     * as they were, for the next plan to set.
     *
     * @param journal What the copy recorded.
     */
    void replay(const CoverageJournal& journal);

    /// @return Counts the grid changes that move cell indices, so a journal knows its grid.
    [[nodiscard]] std::uint64_t revision() const { return revision_; }

    /// @return Moves with every change to the map, so a reader that keeps a copy knows when the
    ///         copy is behind.
    [[nodiscard]] std::uint64_t version() const { return version_; }

    [[nodiscard]] const GridGeometry&   geometry() const { return geometry_; }
    [[nodiscard]] const cv::Mat&        cells() const { return cells_; }
    [[nodiscard]] const CoverageParams& params() const { return params_; }

    /// Raw per-cell layers, for persistence: quality, surface quality, flags.
    [[nodiscard]] std::array<const std::vector<std::uint8_t>*, 3> layers() const
    {
        return { &quality_, &surface_quality_, &flags_ };
    }

    /// Restores layers saved from the same geometry; returns false on a size mismatch.
    bool restoreLayers(
        const std::vector<std::uint8_t>& quality, const std::vector<std::uint8_t>& surface_quality,
        const std::vector<std::uint8_t>& flags);

    /// When each target and surface was last seen well, as offsets from seenOrigin(), s, for
    /// persistence.
    [[nodiscard]] std::array<const std::vector<float>*, 2> seenLayers() const
    {
        return { &seen_at_, &surface_seen_at_ };
    }
    [[nodiscard]] double seenOrigin() const { return origin_s_; }

    /**
     * @brief Restores when targets were last seen, after restoreLayers().
     * @details Empty layers, from a world saved without them, have every well-seen target seen at
     * @p origin_s.
     * @return False on a size mismatch.
     */
    bool restoreSeen(
        double origin_s, const std::vector<float>& seen_at,
        const std::vector<float>& surface_seen_at);

private:
    static constexpr std::uint8_t kUnobservableFlag        = 0x01U;
    static constexpr int          kAttemptShift            = 1;  ///< 3 bits: 0x0E.
    static constexpr std::uint8_t kSurfaceUnobservableFlag = 0x10U;
    static constexpr int          kSurfaceAttemptShift     = 5;  ///< 3 bits: 0xE0.

    static constexpr float kNeverSeen = -std::numeric_limits<float>::infinity();

    int  bumpAttempts(int index, int shift);
    void note(CoverageJournal::Mark mark, int index)
    {
        ++version_;
        if (journal_)
        {
            journal_->marks.emplace_back(mark, index);
        }
    }

    struct PixelRay
    {
        float x;        ///< (u - cx) / fx
        float y;        ///< (v - cy) / fy
        float stretch;  ///< Range per metre of depth: |(x, y, 1)|.
        float edge;     ///< edgeWeight() of the pixel.
        int   u;
        int   v;
    };

    void rebuildRays(const Intrinsics& intrinsics);
    void credit(std::size_t index, float quality, float seen_at);
    void rebuildNearestFaces();
    /// The face a wall sample belongs to: the nearest one that faces the camera, or -1.
    [[nodiscard]] int faceFacing(
        const Eigen::Vector3d& point, const Eigen::Vector3d& towards, std::size_t index) const;

    CoverageParams params_;
    GridGeometry   geometry_;
    cv::Mat        cells_;

    std::vector<std::uint8_t> kind_;
    std::vector<std::uint8_t> quality_;
    std::vector<std::uint8_t> surface_quality_;
    std::vector<std::uint8_t> flags_;
    // When each target and surface was last seen well, s after origin_s_; float keeps the
    // layers small, and a session's offsets stay well within its precision.
    std::vector<float>             seen_at_;
    std::vector<float>             surface_seen_at_;
    double                         origin_s_   = 0.0;
    bool                           origin_set_ = false;  // Set by the first frame or a restore.
    std::vector<std::uint8_t>      planned_;  // From the last plan, for display; empty before one.
    std::uint64_t                  revision_ = 0;
    std::uint64_t                  version_  = 0;
    std::optional<CoverageJournal> journal_;  // Recording, on a planner's copy only.
    std::vector<cv::Vec2f>         normal_;
    std::vector<int>               nearest_face_;  // Per cell, the face within face_reach, or -1.
    std::vector<int>               surface_at_;
    std::vector<double>            surface_height_;
    std::map<int, double>          surface_top_;  // Per owner, the height its top was credited at.

    Intrinsics            rays_for_;
    int                   rays_stride_ = 0;
    std::vector<PixelRay> rays_;
};

}  // namespace canopy

#endif  // CANOPY__MAP__COVERAGE_MAP_HPP_
