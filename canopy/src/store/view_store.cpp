/**
 * @file view_store.cpp
 * @brief The saved views' files and index, and choosing among them.
 */

#include "canopy/store/view_store.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <opencv2/imgcodecs.hpp>
#include <set>
#include <sstream>
#include <string_view>
#include <utility>

#include "canopy/frames/keyframes.hpp"
#include "canopy/store/detail/whole_file.hpp"

namespace canopy
{
namespace
{

constexpr const char* kIndex   = "views.csv";
constexpr const char* kPicture = ".jpg";
constexpr const char* kDepth   = ".png";
constexpr const char* kHeading =
    "id,stamp_s,camera,robot,shows,width,height,fx,fy,cx,cy,x,y,z,qx,qy,qz,qw";
constexpr std::size_t kFields = 18;

/// Views from this near one another, this much the same way, show the same.
constexpr double kSamePlaceM = 0.6;
constexpr double kSameWayRad = 0.35;

/// Depth past this, m, is too coarse to tell what a view shows.
constexpr double kShownDepthM = 6.0;

/// A box that shows smaller than this, pixels, cannot be made out.
constexpr int kSmallest = 14;

/// Best candidates whose depth is read to tell whether something stands before the box.
constexpr std::size_t kMostRead = 6;

std::string rowOf(const SavedView& view)
{
    std::string shows;
    for (const ShownCell& cell : view.shows)
    {
        shows += std::format("{}{}:{}:{}", shows.empty() ? "" : ";", cell.x, cell.y, cell.samples);
    }
    const Intrinsics&        k = view.intrinsics;
    const Eigen::Vector3d    t = view.map_from_camera.translation();
    const Eigen::Quaterniond q(view.map_from_camera.linear());
    return std::format(
        "{},{:.6f},{},{},{},{},{},{:.4f},{:.4f},{:.4f},{:.4f},{:.5f},{:.5f},{:.5f},{:.8f},{:.8f},"
        "{:.8f},{:.8f}\n",
        view.id,
        view.stamp_s,
        view.camera,
        view.robot,
        shows,
        k.width,
        k.height,
        k.fx,
        k.fy,
        k.cx,
        k.cy,
        t.x(),
        t.y(),
        t.z(),
        q.x(),
        q.y(),
        q.z(),
        q.w());
}

std::vector<std::string> split(const std::string& text, char by)
{
    std::vector<std::string> parts;
    std::istringstream       stream(text);
    for (std::string part; std::getline(stream, part, by);)
    {
        parts.push_back(std::move(part));
    }
    return parts;
}

/// The view an index row names; nothing for a damaged row, as a crash while writing one leaves.
std::optional<SavedView> viewFrom(const std::string& row)
{
    const std::vector<std::string> field = split(row, ',');
    if (field.size() != kFields)
    {
        return std::nullopt;
    }
    try
    {
        const auto number = [&](std::size_t at) { return std::stod(field[at]); };
        SavedView  view;
        view.id      = field[0];
        view.stamp_s = number(1);
        view.camera  = field[2];
        view.robot   = field[3];
        for (const std::string& cell : split(field[4], ';'))
        {
            const std::vector<std::string> part = split(cell, ':');
            view.shows.push_back(
                { std::stoi(part.at(0)), std::stoi(part.at(1)), std::stoi(part.at(2)) });
        }
        view.intrinsics = { number(7),  number(8),           number(9),
                            number(10), std::stoi(field[5]), std::stoi(field[6]) };
        const Eigen::Quaterniond turn(number(17), number(14), number(15), number(16));
        view.map_from_camera =
            Eigen::Translation3d(number(11), number(12), number(13)) * turn.normalized();
        return view;
    }
    catch (const std::exception&)
    {
        return std::nullopt;  // Not a number where one belongs.
    }
}

/// Bytes as the text a file is written from.
std::string_view textOf(std::span<const std::uint8_t> bytes)
{
    return { reinterpret_cast<const char*>(bytes.data()), bytes.size() };
}

std::vector<std::uint8_t> readWhole(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
}

}  // namespace

ViewStore::ViewStore(std::filesystem::path directory, std::uint64_t limit_bytes)
  : directory_(std::move(directory))
  , limit_bytes_(limit_bytes)
{}

std::filesystem::path ViewStore::fileOf(const std::string& id, const char* suffix) const
{
    return directory_ / (id + suffix);
}

void ViewStore::erase(const SavedView& view) const
{
    std::error_code ignored;
    std::filesystem::remove(fileOf(view.id, kPicture), ignored);
    std::filesystem::remove(fileOf(view.id, kDepth), ignored);
}

void ViewStore::sweep() const
{
    std::set<std::string> known{ kIndex };
    for (const SavedView& view : views_)
    {
        known.insert(view.id + kPicture);
        known.insert(view.id + kDepth);
    }
    std::error_code                    error;
    std::vector<std::filesystem::path> strays;
    for (const auto& entry : std::filesystem::directory_iterator(directory_, error))
    {
        if (!known.contains(entry.path().filename().string()))
        {
            strays.push_back(entry.path());
        }
    }
    for (const std::filesystem::path& stray : strays)
    {
        std::filesystem::remove(stray, error);
    }
}

std::string ViewStore::writeIndex() const
{
    std::string text = std::string(kHeading) + "\n";
    for (const SavedView& view : views_)
    {
        text += rowOf(view);
    }
    return detail::writeWhole(directory_ / kIndex, text);
}

std::string ViewStore::open(double shift_s)
{
    const std::scoped_lock lock(mutex_);
    views_.clear();
    bytes_ = 0;
    std::error_code error;
    if (!std::filesystem::is_directory(directory_, error))
    {
        return {};
    }
    std::ifstream index(directory_ / kIndex);
    std::string   row;
    std::getline(index, row);
    if (index && row != kHeading)
    {
        return (directory_ / kIndex).string() + " is not an index of views";
    }
    while (std::getline(index, row))
    {
        std::optional<SavedView> view = viewFrom(row);
        if (!view)
        {
            continue;
        }
        std::error_code missing;
        view->bytes = 0;
        for (const char* const suffix : { kPicture, kDepth })
        {
            const auto size = std::filesystem::file_size(fileOf(view->id, suffix), missing);
            if (missing)
            {
                break;
            }
            view->bytes += size;
        }
        if (missing)
        {
            continue;
        }
        view->stamp_s += shift_s;
        bytes_ += view->bytes;
        views_.push_back(std::move(*view));
    }
    index.close();  // writeIndex() replaces the file; one still open lingers on a network drive.
    sweep();
    std::ranges::stable_sort(views_, {}, &SavedView::stamp_s);
    return writeIndex();
}

std::string ViewStore::add(SavedView view, const cv::Mat& colour, const cv::Mat& depth)
{
    std::vector<std::uint8_t> picture;
    std::vector<std::uint8_t> distances;
    if (colour.empty() || depth.size() != colour.size() || depth.type() != CV_16UC1 ||
        !cv::imencode(kPicture, colour, picture, { cv::IMWRITE_JPEG_QUALITY, 85 }) ||
        // Depth hardly packs tighter at a higher level, and takes several times as long.
        !cv::imencode(kDepth, depth, distances, { cv::IMWRITE_PNG_COMPRESSION, 1 }))
    {
        return "not a picture with its depth";
    }
    const std::string instant = std::format("{}_{}", std::llround(view.stamp_s * 1e3), view.camera);
    view.id                   = instant;
    view.bytes                = picture.size() + distances.size();
    {
        const std::scoped_lock lock(mutex_);
        // A simulator's clock starts again: the same instant of an earlier session is another view.
        const auto taken = [&] {
            const auto same = std::ranges::find(views_, view.id, &SavedView::id);
            return same != views_.end() && same->stamp_s != view.stamp_s;
        };
        for (int n = 2; taken(); ++n)
        {
            view.id = std::format("{}_{}", instant, n);
        }
    }
    std::error_code error;
    std::filesystem::create_directories(directory_, error);
    if (error || !detail::writeWhole(fileOf(view.id, kPicture), textOf(picture)).empty() ||
        !detail::writeWhole(fileOf(view.id, kDepth), textOf(distances)).empty())
    {
        erase(view);
        return "cannot write a view into " + directory_.string();
    }
    const std::scoped_lock lock(mutex_);
    // The same instant of the same camera again takes the first one's place.
    const auto same = std::ranges::find(views_, view.id, &SavedView::id);
    if (same != views_.end())
    {
        bytes_ += view.bytes - same->bytes;
        *same = std::move(view);
        return writeIndex();
    }
    bytes_ += view.bytes;
    const std::string row = rowOf(view);
    // A late frame may be older than the newest kept.
    const auto place = std::ranges::upper_bound(views_, view.stamp_s, {}, &SavedView::stamp_s);
    const bool last  = place == views_.end();
    views_.insert(place, std::move(view));
    bool dropped = false;
    while (bytes_ > limit_bytes_ && views_.size() > 1)
    {
        erase(views_.front());
        bytes_ -= views_.front().bytes;
        views_.pop_front();
        dropped = true;
    }
    if (dropped || !last || views_.size() == 1)
    {
        return writeIndex();
    }
    std::ofstream index(directory_ / kIndex, std::ios::app);
    index << row;
    return index ? std::string{} : "cannot write " + (directory_ / kIndex).string();
}

std::vector<SavedView> ViewStore::views() const
{
    const std::scoped_lock lock(mutex_);
    return { views_.begin(), views_.end() };
}

std::vector<std::uint8_t> ViewStore::picture(const std::string& id) const
{
    {
        const std::scoped_lock lock(mutex_);
        if (std::ranges::find(views_, id, &SavedView::id) == views_.end())
        {
            return {};  // Nor is any other file read by a name that is no view's.
        }
    }
    return readWhole(fileOf(id, kPicture));
}

cv::Mat ViewStore::depth(const std::string& id) const
{
    {
        const std::scoped_lock lock(mutex_);
        if (std::ranges::find(views_, id, &SavedView::id) == views_.end())
        {
            return {};
        }
    }
    const std::vector<std::uint8_t> bytes = readWhole(fileOf(id, kDepth));
    return bytes.empty() ? cv::Mat{} : cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
}

std::size_t ViewStore::forget(const std::function<bool(const SavedView&)>& which)
{
    const std::scoped_lock lock(mutex_);
    const auto             forgotten = std::erase_if(views_, [&](const SavedView& view) {
        if (!which(view))
        {
            return false;
        }
        erase(view);
        bytes_ -= view.bytes;
        return true;
    });
    if (forgotten > 0)
    {
        std::ignore = writeIndex();  // A failed write leaves rows without files, dropped on open.
    }
    return forgotten;
}

std::size_t ViewStore::clear()
{
    const std::scoped_lock lock(mutex_);
    const std::size_t      count = views_.size();
    views_.clear();
    bytes_ = 0;
    sweep();
    std::ignore = writeIndex();
    return count;
}

std::uint64_t ViewStore::bytes() const
{
    const std::scoped_lock lock(mutex_);
    return bytes_;
}

bool ViewFilter::passes(const SavedView& view) const
{
    if (view.stamp_s < from_s || view.stamp_s > to_s)
    {
        return false;
    }
    int in  = 0;
    int all = 0;
    for (const ShownCell& cell : view.shows)
    {
        all += cell.samples;
        in += in_place && in_place((cell.x + 0.5) * kShownCellM, (cell.y + 0.5) * kShownCellM) ?
                  cell.samples :
                  0;
    }
    return !in_place || (in > 0 && in >= kShownShare * all);
}

std::vector<ShownCell> cellsShown(
    const DepthImage& depth, const Intrinsics& intrinsics, const Eigen::Isometry3d& map_from_camera)
{
    std::map<std::pair<int, int>, int> cells;
    constexpr int                      kAcross = 16;
    constexpr int                      kDown   = 9;
    for (int n = 0; n < kAcross * kDown; ++n)
    {
        const int   u = ((2 * (n % kAcross)) + 1) * depth.width / (2 * kAcross);
        const int   v = ((2 * (n / kAcross)) + 1) * depth.height / (2 * kDown);
        const float z = depth.at(u, v);
        if (!std::isfinite(z) || z <= 0.0F || z > kShownDepthM)
        {
            continue;
        }
        const Eigen::Vector3d point = map_from_camera * Eigen::Vector3d(
                                                            (u - intrinsics.cx) * z / intrinsics.fx,
                                                            (v - intrinsics.cy) * z / intrinsics.fy,
                                                            z);
        ++cells[{ static_cast<int>(std::floor(point.x() / kShownCellM)),
                  static_cast<int>(std::floor(point.y() / kShownCellM)) }];
    }
    std::vector<ShownCell> shown;
    shown.reserve(cells.size());
    for (const auto& [at, samples] : cells)
    {
        shown.push_back({ at.first, at.second, samples });
    }
    return shown;
}

std::vector<std::size_t>
viewsToSearch(std::span<const SavedView> views, const ViewFilter& filter, std::size_t most)
{
    std::vector<std::size_t> outlooks;
    for (std::size_t back = views.size(); back > 0; --back)
    {
        const SavedView& view = views[back - 1];
        const bool       seen = std::ranges::any_of(outlooks, [&](std::size_t newer) {
            const ViewChange change =
                viewChange(views[newer].map_from_camera, view.map_from_camera);
            return change.move_m <= kSamePlaceM && change.turn_rad <= kSameWayRad;
        });
        if (!seen && filter.passes(view))
        {
            outlooks.push_back(back - 1);
        }
    }
    if (outlooks.size() <= most)
    {
        return outlooks;
    }
    // The newest alone would all be from where the robot was last: each next one is the outlook
    // that is farthest from all those chosen, in place and in the way it looks.
    std::vector<double>      apart(outlooks.size(), std::numeric_limits<double>::infinity());
    std::vector<std::size_t> chosen;
    chosen.reserve(most);
    for (std::size_t next = 0; chosen.size() < most;
         next = static_cast<std::size_t>(std::ranges::max_element(apart) - apart.begin()))
    {
        chosen.push_back(outlooks[next]);
        const Eigen::Isometry3d& from = views[outlooks[next]].map_from_camera;
        for (std::size_t i = 0; i < outlooks.size(); ++i)
        {
            const ViewChange change = viewChange(from, views[outlooks[i]].map_from_camera);
            apart[i]                = std::min(
                apart[i],
                std::hypot(change.move_m / kSamePlaceM, change.turn_rad / kSameWayRad));
        }
    }
    std::ranges::sort(chosen, std::ranges::greater{});
    return chosen;
}

std::optional<BoxInView>
boxInView(const SavedView& view, const Footprint& box, double z_min, double z_max)
{
    const Intrinsics&       k               = view.intrinsics;
    const Eigen::Isometry3d camera_from_map = view.map_from_camera.inverse();
    double                  left            = std::numeric_limits<double>::infinity();
    double                  top             = left;
    double                  right           = -left;
    double                  bottom          = -left;
    for (const Eigen::Vector2d& corner : corners(box))
    {
        for (const double z : { z_min, z_max })
        {
            const Eigen::Vector3d point =
                camera_from_map * Eigen::Vector3d(corner.x(), corner.y(), z);
            if (point.z() < 0.1)
            {
                return std::nullopt;
            }
            const double u = (k.fx * point.x() / point.z()) + k.cx;
            const double v = (k.fy * point.y() / point.z()) + k.cy;
            left           = std::min(left, u);
            right          = std::max(right, u);
            top            = std::min(top, v);
            bottom         = std::max(bottom, v);
        }
    }
    const cv::Rect2d whole(left, top, right - left, bottom - top);
    const cv::Rect2d shown = whole & cv::Rect2d(0.0, 0.0, k.width, k.height);
    if (whole.width < kSmallest || whole.height < kSmallest ||
        shown.area() < 2.0 / 3.0 * whole.area())
    {
        return std::nullopt;
    }
    const double off_centre = std::max(
        std::abs(shown.x + (0.5 * shown.width) - k.cx) / (0.5 * k.width),
        std::abs(shown.y + (0.5 * shown.height) - k.cy) / (0.5 * k.height));
    // Larger is better up to a third of the picture, past which the surroundings that say where it
    // is are lost. By its size and distance: towards the picture's edges, pixels stretch.
    const Eigen::Vector3d middle(box.centre.x(), box.centre.y(), 0.5 * (z_min + z_max));
    const double          range  = (camera_from_map * middle).norm();
    const double          across = k.fx * std::hypot(box.size.norm(), z_max - z_min) / range;
    const double          share  = across * across / (static_cast<double>(k.width) * k.height);
    return BoxInView{ .area  = shown,
                      .score = std::min(share, 0.35) * (shown.area() / whole.area()) *
                               (1.0 - (0.5 * std::min(off_centre, 1.0))) };
}

std::optional<std::pair<std::size_t, BoxInView>> bestViewOf(
    std::span<const SavedView> views, const ViewFilter& filter, const Footprint& box, double z_min,
    double z_max, const std::function<bool(const SavedView&)>& shows)
{
    std::vector<std::pair<std::size_t, BoxInView>> showing;
    for (std::size_t at = 0; at < views.size(); ++at)
    {
        if (!filter.passes(views[at]))
        {
            continue;
        }
        if (const auto in_view = boxInView(views[at], box, z_min, z_max))
        {
            showing.emplace_back(at, *in_view);
        }
    }
    std::ranges::sort(showing, std::ranges::greater{}, [](const auto& one) {
        return one.second.score;
    });
    showing.resize(std::min(showing.size(), kMostRead));
    const auto found =
        std::ranges::find_if(showing, [&](const auto& one) { return shows(views[one.first]); });
    return found == showing.end() ? std::nullopt : std::optional(*found);
}

}  // namespace canopy
