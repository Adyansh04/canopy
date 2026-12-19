#ifndef CANOPY_PERCEPTION__PHRASE_HPP_
#define CANOPY_PERCEPTION__PHRASE_HPP_

/**
 * @file phrase.hpp
 * @brief Detector phrases as ids.
 */

#include <string>
#include <string_view>

namespace canopy_perception
{

/// Turns a noun phrase into the id it is published under: "Red Block" is red_block.
[[nodiscard]] std::string slugify(std::string_view phrase);

/**
 * @brief Whether a ground-truth body is an instance of a class: "chair_3" of "chair", and
 *        "red_block" of itself.
 * @details Numbered bodies let one phrase stand for every chair in a scene, as it would for a
 * real detector.
 * @param class_id The body's name, as the simulator publishes it.
 * @param slug     The class, as slugify() turns its phrase.
 */
[[nodiscard]] bool isInstanceOf(std::string_view class_id, std::string_view slug);

/**
 * @brief Whether @p phrase is @p listed or only says more about it, as "red mug" does of "mug".
 * @details A detector that looks for a mug already finds the red one, under the name the rest of
 * the map uses.
 */
[[nodiscard]] bool narrows(std::string_view phrase, std::string_view listed);

}  // namespace canopy_perception

#endif  // CANOPY_PERCEPTION__PHRASE_HPP_
