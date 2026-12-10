/**
 * @file second_look.hpp
 * @brief Second looks at glimpsed objects: which glimpses share one stop, and which have had
 *        their look.
 */

#ifndef CANOPY__PLANNING__SECOND_LOOK_HPP_
#define CANOPY__PLANNING__SECOND_LOOK_HPP_

#include <Eigen/Core>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <vector>

namespace canopy
{

/// What a second look needs of a glimpsed object.
struct Glimpse
{
    int             id         = 0;
    Eigen::Vector2d seen_from  = Eigen::Vector2d::Zero();  ///< Where the base stood, m.
    Eigen::Vector2d box_centre = Eigen::Vector2d::Zero();  ///< The object's centre, m.
};

/// How glimpses share a stop and a heading.
struct SecondLookLimits
{
    /// Glimpses seen from within this of a stop share it, m: where the robot stood for one
    /// keyframe stands within Nav2's goal tolerance and a turn's drift of the next.
    double same_spot_m = 0.3;
    /// Glimpses within this bearing of each other share a heading there, rad (20 deg): one view
    /// holds both.
    double same_heading_rad = 0.35;
};

/// The glimpses one stop looks at again, and the headings to look along.
struct GlimpseGroup
{
    std::vector<int>    ids;
    std::vector<double> headings_rad;  ///< Map-frame yaws, one per direction.
};

/**
 * @brief The glimpses a stop at @p spot looks at, with one heading per direction.
 *
 * A stop's cameras glimpse several things at once, and the pieces of one object lie the same way.
 *
 * @param[in] glimpses The candidates, already limited to those still due a look.
 * @param[in] spot     The stop, in the map, m.
 * @param[in] limits   What counts as the same spot and the same heading.
 * @return The ids seen from within the limit of @p spot, in input order, and their headings.
 */
[[nodiscard]] GlimpseGroup groupGlimpses(
    std::span<const Glimpse> glimpses, const Eigen::Vector2d& spot, const SecondLookLimits& limits);

/// Which glimpses have been given a second look, and by which viewpoint.
class LookLedger
{
public:
    /// Whether @p id has a look issued and not given up on.
    [[nodiscard]] bool contains(int id) const { return looked_.contains(id); }

    /// Records that viewpoint @p viewpoint is to look at @p ids.
    void claim(std::uint32_t viewpoint, std::span<const int> ids);

    /**
     * @brief Records how the viewpoint went.
     *
     * @param reached False releases its glimpses for another look: a stop that was never reached
     *                looked at nothing.
     */
    void settle(std::uint32_t viewpoint, bool reached);

    void clear();

private:
    std::set<int>                             looked_;
    std::map<std::uint32_t, std::vector<int>> by_viewpoint_;
};

}  // namespace canopy

#endif  // CANOPY__PLANNING__SECOND_LOOK_HPP_
