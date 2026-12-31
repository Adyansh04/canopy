#ifndef CANOPY__STORE__VIEW_STORE_HPP_
#define CANOPY__STORE__VIEW_STORE_HPP_

/**
 * @file view_store.hpp
 * @brief Pictures of what the cameras saw, kept on disk with their depth and pose.
 *
 * The map holds what a detector was asked for; a picture holds the rest. With its depth and the
 * camera's pose, a thing found in it later has a place on the map. The oldest go when their files
 * reach a size limit, and any can be forgotten for good.
 */

#include <Eigen/Geometry>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <opencv2/core.hpp>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/map/grid.hpp"

namespace canopy
{

/// A piece of floor that a view shows, or what stands over it: kShownCellM square.
struct ShownCell
{
    int x       = 0;  ///< Its column and row from the map's origin.
    int y       = 0;
    int samples = 0;  ///< How many of the picture's sampled pixels lie over it.

    friend bool operator==(const ShownCell&, const ShownCell&) = default;
};

inline constexpr double kShownCellM = 0.5;

/// A picture from a still camera, and where it was taken.
struct SavedView
{
    std::string       id;             ///< Its files' name, such as "1735412345678_head".
    double            stamp_s = 0.0;  ///< When, s.
    std::string       camera;         ///< The camera's name among canopy's sources.
    std::string       robot;          ///< The robot's id; empty with one robot.
    Intrinsics        intrinsics;
    Eigen::Isometry3d map_from_camera = Eigen::Isometry3d::Identity();
    /// Where what it shows lies: the rooms there may be parted, joined and renamed after it.
    std::vector<ShownCell> shows;
    std::uint64_t          bytes = 0;  ///< What its files take on disk.
};

/**
 * @class ViewStore
 * @brief The saved views of one world, in one folder: a JPEG and a 16-bit depth PNG in millimetres
 *        each, and an index.
 * @details Every call may come from any thread. Files are read and written on the calling one.
 */
class ViewStore
{
public:
    /**
     * @param directory   The folder; made when the first view is added.
     * @param limit_bytes What the files may take in all.
     */
    ViewStore(std::filesystem::path directory, std::uint64_t limit_bytes);

    /**
     * @brief Takes in the views of an earlier session.
     * @details Entries without their files are dropped, and so are files without an entry.
     *
     * @param shift_s Added to every stamp: the saved world's clock to this session's.
     * @return Why the index could not be read, or empty.
     */
    [[nodiscard]] std::string open(double shift_s);

    /**
     * @brief Writes a view, then drops the oldest ones past the size limit.
     *
     * @param view   The view; its id and size are set here.
     * @param colour The picture, BGR.
     * @param depth  Its depth, CV_16U in millimetres, 0 where there is none; as large as @p colour.
     * @return Why it could not be written, or empty.
     */
    [[nodiscard]] std::string add(SavedView view, const cv::Mat& colour, const cv::Mat& depth);

    /// The views kept, oldest first.
    [[nodiscard]] std::vector<SavedView> views() const;

    /// The picture of view @p id as it is on disk, JPEG; empty when it is no longer kept.
    [[nodiscard]] std::vector<std::uint8_t> picture(const std::string& id) const;

    /// The depth of view @p id, CV_16U in millimetres; empty when it is no longer kept.
    [[nodiscard]] cv::Mat depth(const std::string& id) const;

    /**
     * @brief Deletes the views @p which picks, files and all.
     * @return How many.
     */
    std::size_t forget(const std::function<bool(const SavedView&)>& which);

    /**
     * @brief Deletes every view, with the files no index names, such as those of one that open()
     *        could not read.
     * @return How many views there were.
     */
    std::size_t clear();

    /// What the views kept take on disk.
    [[nodiscard]] std::uint64_t bytes() const;

private:
    [[nodiscard]] std::filesystem::path fileOf(const std::string& id, const char* suffix) const;
    void                                erase(const SavedView& view) const;
    /// Deletes the files that belong to no view. Called with the lock held.
    void sweep() const;
    /// Writes the whole index anew. Called with the lock held.
    [[nodiscard]] std::string writeIndex() const;

    std::filesystem::path directory_;
    std::uint64_t         limit_bytes_;
    mutable std::mutex    mutex_;  // Guards what follows and the index file.
    std::deque<SavedView> views_;  // Oldest first.
    std::uint64_t         bytes_ = 0;
};

/// Which of the saved views a question is about.
struct ViewFilter
{
    /// Only those that show a good part of the place this says a point of the map is in; without
    /// one, all.
    std::function<bool(double x, double y)> in_place;
    double                                  from_s = 0.0;
    double                                  to_s   = std::numeric_limits<double>::infinity();

    [[nodiscard]] bool passes(const SavedView& view) const;
};

/// The least share of a view's sampled pixels that a place takes for the view to show it.
inline constexpr double kShownShare = 0.1;

/// Where what a depth image shows lies, from a raster of its pixels; depth past a few metres is too
/// coarse to count.
[[nodiscard]] std::vector<ShownCell> cellsShown(
    const DepthImage& depth, const Intrinsics& intrinsics, const Eigen::Isometry3d& map_from_camera);

/**
 * @brief The views worth looking through, the newest first.
 * @details Of views from about the same place the same way, only the newest: an older one shows
 * nothing it does not, but for what has changed since.
 *
 * @param views All of them, oldest first.
 * @param most  At most this many: of more, those that differ most in where the camera stood and
 * which way it looked, so that they are spread over the building.
 * @return Indices into @p views.
 */
[[nodiscard]] std::vector<std::size_t>
viewsToSearch(std::span<const SavedView> views, const ViewFilter& filter, std::size_t most);

/// Where a box shows in a view: its pixels' bounds, and how good a look at it that is.
struct BoxInView
{
    cv::Rect area;
    double   score = 0.0;  ///< Higher is better: large, whole and central.
};

/**
 * @brief Where a box of the map shows in @p view, whatever stands before it.
 * @return Nothing when more than a third of it is outside the picture, or it is behind the camera
 * or too small to make out.
 */
[[nodiscard]] std::optional<BoxInView>
boxInView(const SavedView& view, const Footprint& box, double z_min, double z_max);

/**
 * @brief The view that shows a box of the map best.
 *
 * @param views  All of them.
 * @param filter Which to choose from.
 * @param shows  Tells whether a view's depth reaches the box, asked of the best candidates in turn.
 * @return An index into @p views and where the box is in it; nothing when none shows it.
 */
[[nodiscard]] std::optional<std::pair<std::size_t, BoxInView>> bestViewOf(
    std::span<const SavedView> views, const ViewFilter& filter, const Footprint& box, double z_min,
    double z_max, const std::function<bool(const SavedView&)>& shows);

}  // namespace canopy

#endif  // CANOPY__STORE__VIEW_STORE_HPP_
