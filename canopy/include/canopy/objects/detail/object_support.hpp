#ifndef CANOPY__OBJECTS__DETAIL__OBJECT_SUPPORT_HPP_
#define CANOPY__OBJECTS__DETAIL__OBJECT_SUPPORT_HPP_

/**
 * @file object_support.hpp
 * @brief Thinning and footprint tests the object map's sources share. Not part of the public
 *        API.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "canopy/objects/object_map.hpp"

namespace canopy::detail
{

/// Every n-th element, keeping at most @p limit.
template <typename T>
std::vector<T> thinned(const std::vector<T>& values, std::size_t limit)
{
    if (values.size() <= limit)
    {
        return values;
    }
    const std::size_t step = (values.size() + limit - 1) / limit;
    std::vector<T>    out;
    out.reserve(limit);
    for (std::size_t i = 0; i < values.size(); i += step)
    {
        out.push_back(values[i]);
    }
    return out;
}

/// Share of what @p object is called that @p label has: of the votes, or all or nothing once an
/// operator said what it is, whatever detectors took it for before.
inline double labelShare(const MappedObject& object, const std::string& label)
{
    if (!object.operator_label.empty())
    {
        return label == object.operator_label || label == object.words ? 1.0 : 0.0;
    }
    float total = 0.0F;
    for (const auto& [name, weight] : object.votes)
    {
        total += weight;
    }
    const auto vote = object.votes.find(label);
    return vote == object.votes.end() || total <= 0.0F ? 0.0 :
                                                         static_cast<double>(vote->second) / total;
}

/// Whether @p point lies within a footprint grown by @p grow on every side, m.
inline bool within(const Footprint& box, const Eigen::Vector2d& point, double grow = 0.0)
{
    const Eigen::Vector2d offset = point - box.centre;
    const double          c      = std::cos(box.yaw);
    const double          s      = std::sin(box.yaw);
    return std::abs((c * offset.x()) + (s * offset.y())) <= (0.5 * box.size.x()) + grow &&
           std::abs((c * offset.y()) - (s * offset.x())) <= (0.5 * box.size.y()) + grow;
}

/// The point of a footprint nearest to @p point: @p point itself inside it.
inline Eigen::Vector2d nearestWithin(const Footprint& box, const Eigen::Vector2d& point)
{
    const Eigen::Rotation2Dd turned(box.yaw);
    const Eigen::Vector2d    offset = turned.inverse() * (point - box.centre);
    const Eigen::Vector2d    half   = 0.5 * box.size;
    return box.centre + (turned * Eigen::Vector2d(offset.cwiseMax(-half).cwiseMin(half)));
}

/// Whether two footprints, grown by @p gap between them, overlap.
inline bool footprintsMeet(const Footprint& a, const Footprint& b, double gap)
{
    const std::array<Eigen::Vector2d, 2> along_a{
        Eigen::Vector2d(std::cos(a.yaw), std::sin(a.yaw)),
        Eigen::Vector2d(-std::sin(a.yaw), std::cos(a.yaw))
    };
    const std::array<Eigen::Vector2d, 2> along_b{
        Eigen::Vector2d(std::cos(b.yaw), std::sin(b.yaw)),
        Eigen::Vector2d(-std::sin(b.yaw), std::cos(b.yaw))
    };
    const Eigen::Vector2d offset = b.centre - a.centre;
    const auto            meet   = [&](const Eigen::Vector2d& axis) {
        const double reach_a = 0.5 * ((a.size.x() * std::abs(axis.dot(along_a[0]))) +
                                      (a.size.y() * std::abs(axis.dot(along_a[1]))));
        const double reach_b = 0.5 * ((b.size.x() * std::abs(axis.dot(along_b[0]))) +
                                      (b.size.y() * std::abs(axis.dot(along_b[1]))));
        return std::abs(axis.dot(offset)) <= reach_a + reach_b + gap;
    };
    // Separating axes: two rectangles are apart iff one of their four edge directions parts them.
    return std::ranges::all_of(std::array{ along_a[0], along_a[1], along_b[0], along_b[1] }, meet);
}

/// Whether two objects' footprints, grown by @p gap between them, overlap and their heights meet.
inline bool touching(const MappedObject& a, const MappedObject& b, double gap)
{
    if (a.z_min > b.z_max + gap || b.z_min > a.z_max + gap)
    {
        return false;
    }
    return footprintsMeet(a.box(), b.box(), gap);
}

/// The lowest and highest values once @p trim are dropped from each end.
inline std::pair<double, double> trimmedRange(std::vector<double>& values, std::size_t trim)
{
    trim            = std::min(trim, (values.size() - 1) / 2);
    const auto low  = values.begin() + static_cast<std::ptrdiff_t>(trim);
    const auto high = values.end() - 1 - static_cast<std::ptrdiff_t>(trim);
    std::nth_element(values.begin(), low, values.end());
    const double lowest = *low;
    std::nth_element(values.begin(), high, values.end());
    return { lowest, *high };
}

}  // namespace canopy::detail

#endif  // CANOPY__OBJECTS__DETAIL__OBJECT_SUPPORT_HPP_
