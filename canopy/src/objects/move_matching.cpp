/**
 * @file move_matching.cpp
 * @brief The best story of who went where, and how much worse the next one is.
 */

#include "canopy/objects/move_matching.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace canopy
{
namespace
{

/// The worth of each pair of a group of missing and new things that may be one another, row by
/// missing thing; a pair that cannot be is worth nothing, as leaving both apart is.
class Worths
{
public:
    Worths(std::size_t gone, std::size_t found)
      : found_(found)
      , worth_(gone * found, 0.0)
    {}

    double& at(std::size_t gone, std::size_t found) { return worth_[(gone * found_) + found]; }

    [[nodiscard]] double at(std::size_t gone, std::size_t found) const
    {
        return worth_[(gone * found_) + found];
    }

private:
    std::size_t         found_;
    std::vector<double> worth_;
};

/// The worth of the best way to pair the missing things @p gone with the new ones @p found, each
/// with one at most: the Hungarian method, with a dummy for each missing thing left unpaired.
double bestWorth(
    const Worths& worths, std::span<const std::size_t> gone, std::span<const std::size_t> found)
{
    constexpr double  kFar = std::numeric_limits<double>::infinity();
    const std::size_t rows = gone.size();
    const std::size_t cols = found.size() + rows;
    const auto        cost = [&](std::size_t row, std::size_t col) {
        return col <= found.size() ? -std::max(0.0, worths.at(gone[row - 1], found[col - 1])) : 0.0;
    };
    // Row and column 0 stand for none: potentials, and the row paired with each column.
    std::vector<double>      of_row(rows + 1, 0.0);
    std::vector<double>      of_col(cols + 1, 0.0);
    std::vector<std::size_t> row_of(cols + 1, 0);
    std::vector<std::size_t> way(cols + 1, 0);
    std::vector<double>      least(cols + 1);
    std::vector<bool>        used(cols + 1);
    for (std::size_t row = 1; row <= rows; ++row)
    {
        row_of[0]       = row;
        std::size_t col = 0;
        least.assign(cols + 1, kFar);
        used.assign(cols + 1, false);
        while (row_of[col] != 0)
        {
            used[col]               = true;
            const std::size_t at    = row_of[col];
            double            delta = kFar;
            std::size_t       next  = 0;
            for (std::size_t other = 1; other <= cols; ++other)
            {
                if (used[other])
                {
                    continue;
                }
                const double slack = cost(at, other) - of_row[at] - of_col[other];
                if (slack < least[other])
                {
                    least[other] = slack;
                    way[other]   = col;
                }
                if (least[other] < delta)
                {
                    delta = least[other];
                    next  = other;
                }
            }
            for (std::size_t other = 0; other <= cols; ++other)
            {
                if (used[other])
                {
                    of_row[row_of[other]] += delta;
                    of_col[other] -= delta;
                }
                else
                {
                    least[other] -= delta;
                }
            }
            col = next;
        }
        while (col != 0)
        {
            row_of[col] = row_of[way[col]];
            col         = way[col];
        }
    }
    double worth = 0.0;
    for (std::size_t col = 1; col <= cols; ++col)
    {
        worth -= row_of[col] != 0 ? cost(row_of[col], col) : 0.0;
    }
    return worth;
}

std::vector<std::size_t> without(std::span<const std::size_t> all, std::size_t one)
{
    std::vector<std::size_t> rest(all.begin(), all.end());
    std::erase(rest, one);
    return rest;
}

/// The verdict on the new thing @p on, of a group in which any may be any.
MoveVerdict verdictOn(
    const Worths& worths, std::span<const std::size_t> gone, std::span<const std::size_t> found,
    std::size_t on, double margin)
{
    const std::vector<std::size_t> others = without(found, on);
    // Each story's worth: the thing is that missing one, and the rest as well as may be.
    std::vector<std::pair<double, std::size_t>> stories;
    for (const std::size_t one : gone)
    {
        if (const double worth = worths.at(one, on); worth > 0.0)
        {
            stories.emplace_back(worth + bestWorth(worths, without(gone, one), others), one);
        }
    }
    const double something_new = bestWorth(worths, gone, others);
    std::ranges::sort(stories, std::ranges::greater{});
    if (stories.empty() || stories.front().first < something_new)
    {
        return {};
    }
    const double best = stories.front().first;
    const double next = std::max(something_new, stories.size() > 1 ? stories[1].first : 0.0);
    if (best - next >= margin)
    {
        return { .is = stories.front().second, .may_be = {} };
    }
    MoveVerdict doubt;
    for (const auto& [worth, one] : stories)
    {
        if (best - worth < margin)
        {
            doubt.may_be.push_back(one);
        }
    }
    return doubt;
}

}  // namespace

std::vector<MoveVerdict>
weighMoves(std::size_t gone, std::size_t found, std::span<const MovePair> pairs, double margin)
{
    Worths worths(gone, found);
    // Things that share no pair, not even through others, are told apart on their own.
    std::vector<std::size_t> group(gone + found);
    std::iota(group.begin(), group.end(), std::size_t{ 0 });
    const auto root = [&group](std::size_t one) {
        while (group[one] != one)
        {
            one = group[one] = group[group[one]];
        }
        return one;
    };
    for (const MovePair& pair : pairs)
    {
        if (pair.worth > 0.0)
        {
            worths.at(pair.gone, pair.found) = pair.worth;
            group[root(pair.gone)]           = root(gone + pair.found);
        }
    }
    std::vector<MoveVerdict> verdicts(found);
    for (std::size_t on = 0; on < found; ++on)
    {
        std::vector<std::size_t> gone_here;
        std::vector<std::size_t> found_here;
        for (std::size_t one = 0; one < gone + found; ++one)
        {
            if (root(one) == root(gone + on))
            {
                (one < gone ? gone_here : found_here).push_back(one < gone ? one : one - gone);
            }
        }
        verdicts[on] = verdictOn(worths, gone_here, found_here, on, margin);
    }
    return verdicts;
}

}  // namespace canopy
