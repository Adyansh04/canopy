/**
 * @file room_uses.cpp
 * @brief Weighing one room against two, by what stands on each side of a line.
 */

#include "canopy/rooms/room_uses.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <set>

namespace canopy
{
namespace
{

/// How well a set of things fits its best type of room.
struct Fit
{
    std::size_t type  = 0;
    double      score = -std::numeric_limits<double>::infinity();  // A logarithm.
    int         kinds = 0;  // That say something about a room.
};

/// The best fit of @p labels, in the table's words, among @p types.
Fit fitOf(
    const std::set<std::string>& labels, const std::vector<std::size_t>& types,
    const RoomTypeTable& table)
{
    Fit best;
    for (const std::size_t type : types)
    {
        double score = std::log(std::max(table.priors[type], 1e-6));
        int    kinds = 0;
        for (const std::string& label : labels)
        {
            if (const auto row = table.likelihood.find(label); row != table.likelihood.end())
            {
                score += std::log(std::max(row->second[type], 1e-6));
                ++kinds;
            }
        }
        if (score > best.score)
        {
            best = { .type = type, .score = score, .kinds = kinds };
        }
    }
    return best;
}

/// Something in the room, and how far along a direction it reaches.
struct Along
{
    std::string label;
    double      low  = 0.0;  // m.
    double      high = 0.0;
};

}  // namespace

std::optional<RoomCut> cutByUse(
    const std::vector<Furnishing>& things, double yaw, const RoomTypeTable& table,
    const RoomUseParams& params)
{
    std::vector<std::size_t> types;
    for (const std::string& name : table.open_plan)
    {
        if (const auto found = std::ranges::find(table.types, name); found != table.types.end())
        {
            types.push_back(static_cast<std::size_t>(found - table.types.begin()));
        }
    }
    if (types.size() < 2)
    {
        return std::nullopt;
    }
    std::set<std::string> all;
    for (const Furnishing& thing : things)
    {
        all.insert(table.canonical(thing.label));
    }
    // Whatever the room is, two rooms have to fit better.
    std::vector<std::size_t> any(table.types.size());
    for (std::size_t type = 0; type < any.size(); ++type)
    {
        any[type] = type;
    }
    const double whole = fitOf(all, any, table).score;

    std::optional<RoomCut> cut;
    double                 best = params.min_gain;
    for (const double turn : { 0.0, 0.5 * std::numbers::pi })
    {
        const Eigen::Vector2d across(std::cos(yaw + turn), std::sin(yaw + turn));
        std::vector<Along>    row;
        for (const Furnishing& thing : things)
        {
            double low  = std::numeric_limits<double>::infinity();
            double high = -low;
            for (const Eigen::Vector2d& corner : corners(thing.box))
            {
                low  = std::min(low, corner.dot(across));
                high = std::max(high, corner.dot(across));
            }
            row.push_back({ .label = table.canonical(thing.label), .low = low, .high = high });
        }
        std::ranges::sort(row, {}, [](const Along& thing) { return thing.low + thing.high; });
        std::set<std::string> near;
        double                reach = -std::numeric_limits<double>::infinity();
        for (std::size_t split = 1; split < row.size(); ++split)
        {
            near.insert(row[split - 1].label);
            reach = std::max(reach, row[split - 1].high);
            std::set<std::string> far;
            double                begins = std::numeric_limits<double>::infinity();
            for (std::size_t n = split; n < row.size(); ++n)
            {
                far.insert(row[n].label);
                begins = std::min(begins, row[n].low);
            }
            const Fit one   = fitOf(near, types, table);
            const Fit other = fitOf(far, types, table);
            if (one.type == other.type || one.kinds < params.min_kinds ||
                other.kinds < params.min_kinds)
            {
                continue;
            }
            const double gain = one.score + other.score - whole;
            if (gain > best)
            {
                best              = gain;
                const double line = 0.5 * (reach + begins);
                // A point of it, abreast of the room's things.
                Eigen::Vector2d middle = Eigen::Vector2d::Zero();
                for (const Furnishing& thing : things)
                {
                    middle += thing.box.centre / static_cast<double>(things.size());
                }
                cut = RoomCut{ .at     = middle + ((line - middle.dot(across)) * across),
                               .across = across };
            }
        }
    }
    return cut;
}

}  // namespace canopy
