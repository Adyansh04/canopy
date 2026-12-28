#ifndef CANOPY__OBJECTS__MOVE_MATCHING_HPP_
#define CANOPY__OBJECTS__MOVE_MATCHING_HPP_

/**
 * @file move_matching.hpp
 * @brief Which of the things that went missing each new one is, all of them weighed together.
 *
 * Two new chairs may both be the missing one, and of two missing the nearer need not be the one that
 * came here. So what each may be is judged by the best story for all of them at once: who went where,
 * at the least cost in all. Where another story costs about as much, the answer is "one of these".
 */

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace canopy
{

/// A missing thing that a new one may be, by index.
struct MovePair
{
    std::size_t gone  = 0;
    std::size_t found = 0;
    /// What speaks for it, in metres that a thing would sooner be moved: above 0, else the new one
    /// is taken for another thing.
    double worth = 0.0;
};

/// What a new thing is.
struct MoveVerdict
{
    /// The missing thing it is, clear of every other story; nullopt when it is a new one, or in
    /// doubt.
    std::optional<std::size_t> is;
    /// In doubt, the missing things it may be, likeliest first.
    std::vector<std::size_t> may_be;
};

/**
 * @brief Weighs who went where.
 *
 * @param gone   How many things are missing.
 * @param found  How many are new.
 * @param pairs  Which of them may be one, each pair once.
 * @param margin How much better a story must be than the best one in which the new thing is
 *               something else, m.
 * @return A verdict per new thing. No missing thing is two of them.
 */
[[nodiscard]] std::vector<MoveVerdict>
weighMoves(std::size_t gone, std::size_t found, std::span<const MovePair> pairs, double margin);

}  // namespace canopy

#endif  // CANOPY__OBJECTS__MOVE_MATCHING_HPP_
