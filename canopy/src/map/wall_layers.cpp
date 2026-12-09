/**
 * @file wall_layers.cpp
 * @brief Where a LiDAR saw walls: returns at wall height, and rays that crossed that height empty.
 */

#include "canopy/map/wall_layers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <utility>

namespace canopy
{
namespace
{

constexpr auto kLimit = std::numeric_limits<std::uint16_t>::max();

}  // namespace

WallLayers::WallLayers(WallParams params)
  : params_(params)
{}

void WallLayers::setGeometry(const GridGeometry& geometry)
{
    if (geometry == geometry_ && hits_.size() == geometry.cellCount())
    {
        return;
    }
    hits_     = remapLayer<std::uint16_t>(hits_, geometry_, geometry, 0);
    clear_    = remapLayer<std::uint16_t>(clear_, geometry_, geometry, 0);
    geometry_ = geometry;
    recount();
}

void WallLayers::addReturn(const Eigen::Vector3f& origin, const Eigen::Vector3f& point)
{
    if (hits_.size() != geometry_.cellCount())
    {
        return;
    }
    const auto low  = static_cast<float>(params_.min_z);
    const auto high = static_cast<float>(params_.max_z);
    const bool wall = point.z() >= low && point.z() <= high;
    if (wall)
    {
        const CellIndex cell = geometry_.toCell(point.x(), point.y());
        if (geometry_.contains(cell))
        {
            auto& hits = hits_[static_cast<std::size_t>(geometry_.index(cell))];
            if (hits < kLimit)
            {
                ++hits;
                wall_cells_ += static_cast<int>(hits == params_.min_hits);
            }
        }
    }

    // Where the ray runs through the band, nothing stood there: that is what tells a table the ray
    // passed over from a wall it has not reached yet.
    const Eigen::Vector3f ray   = point - origin;
    float                 enter = 0.0F;
    float                 leave = 1.0F;
    if (std::abs(ray.z()) > 1e-4F)
    {
        const float a = (low - origin.z()) / ray.z();
        const float b = (high - origin.z()) / ray.z();
        enter         = std::max(0.0F, std::min(a, b));
        leave         = std::min(1.0F, std::max(a, b));
    }
    else if (origin.z() < low || origin.z() > high)
    {
        return;
    }
    const float across = ray.head<2>().norm();
    if (leave <= enter || across < 1e-3F)
    {
        return;
    }
    // Stop short of the return itself, which may be the wall.
    const auto  step  = static_cast<float>(0.5 * geometry_.resolution);
    const float stop  = (leave * across) - (wall ? static_cast<float>(geometry_.resolution) : 0.0F);
    const float start = enter * across;
    const int   steps = static_cast<int>((stop - start) / step);
    int         last  = -1;
    for (int n = 0; n < steps; ++n)
    {
        const float     share = (start + (static_cast<float>(n) * step)) / across;
        const CellIndex cell =
            geometry_.toCell(origin.x() + (share * ray.x()), origin.y() + (share * ray.y()));
        if (!geometry_.contains(cell))
        {
            break;
        }
        const int index = geometry_.index(cell);
        if (index == last)
        {
            continue;
        }
        last        = index;
        auto& clear = clear_[static_cast<std::size_t>(index)];
        if (clear < kLimit)
        {
            ++clear;
            cleared_cells_ += static_cast<int>(clear == params_.min_clear);
        }
    }
}

void WallLayers::restore(std::vector<std::uint16_t> hits, std::vector<std::uint16_t> clear)
{
    if (hits.size() != geometry_.cellCount() || clear.size() != geometry_.cellCount())
    {
        return;
    }
    hits_  = std::move(hits);
    clear_ = std::move(clear);
    recount();
}

bool WallLayers::ready() const
{
    return wall_cells_ >= params_.min_cells && hits_.size() == geometry_.cellCount();
}

cv::Mat WallLayers::walls(int reach) const
{
    cv::Mat walls(geometry_.height, geometry_.width, CV_8UC1, cv::Scalar(0));
    for (std::size_t index = 0; index < hits_.size(); ++index)
    {
        if (hits_[index] >= params_.min_hits)
        {
            walls.ptr<std::uint8_t>(0)[index] = 255;
        }
    }
    cv::dilate(
        walls,
        walls,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size((2 * reach) + 1, (2 * reach) + 1)));
    return walls;
}

cv::Mat WallLayers::cleared() const
{
    cv::Mat cleared(geometry_.height, geometry_.width, CV_8UC1, cv::Scalar(0));
    for (std::size_t index = 0; index < clear_.size(); ++index)
    {
        if (clear_[index] >= params_.min_clear)
        {
            cleared.ptr<std::uint8_t>(0)[index] = 255;
        }
    }
    return cleared;
}

void WallLayers::recount()
{
    wall_cells_    = static_cast<int>(std::ranges::count_if(hits_, [this](std::uint16_t hits) {
        return hits >= params_.min_hits;
    }));
    cleared_cells_ = static_cast<int>(std::ranges::count_if(clear_, [this](std::uint16_t clear) {
        return clear >= params_.min_clear;
    }));
}

}  // namespace canopy
