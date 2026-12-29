#ifndef CANOPY__DETAIL__DISJOINT_SETS_HPP_
#define CANOPY__DETAIL__DISJOINT_SETS_HPP_

/**
 * @file disjoint_sets.hpp
 * @brief Things grouped by pairs that belong together (union-find).
 */

#include <algorithm>
#include <cstddef>
#include <memory_resource>
#include <numeric>
#include <vector>

namespace canopy::detail
{

/**
 * @class DisjointSets
 * @brief Groups of the numbers from 0 up to a count, each on its own at first.
 */
class DisjointSets
{
public:
    /**
     * @param count  How many there are.
     * @param memory Where the groups are kept; it outlives them.
     */
    explicit DisjointSets(
        std::size_t count, std::pmr::memory_resource* memory = std::pmr::get_default_resource())
      : up_(count, memory)
    {
        std::iota(up_.begin(), up_.end(), std::size_t{ 0 });
    }

    /// The number that stands for the group of @p one: the lowest in it.
    [[nodiscard]] std::size_t of(std::size_t one)
    {
        while (up_[one] != one)
        {
            up_[one] = up_[up_[one]];
            one      = up_[one];
        }
        return one;
    }

    /// Makes one group of those of @p a and @p b; whether they were two.
    bool join(std::size_t a, std::size_t b)
    {
        const std::size_t first      = of(a);
        const std::size_t second     = of(b);
        up_[std::max(first, second)] = std::min(first, second);
        return first != second;
    }

private:
    std::pmr::vector<std::size_t> up_;
};

}  // namespace canopy::detail

#endif  // CANOPY__DETAIL__DISJOINT_SETS_HPP_
