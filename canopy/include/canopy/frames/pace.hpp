/**
 * @file pace.hpp
 * @brief How often canopy looks for one robot: closely while it explores, now and then while it
 *        works in a building canopy knows.
 */

#ifndef CANOPY__FRAMES__PACE_HPP_
#define CANOPY__FRAMES__PACE_HPP_

#include <cstdint>
#include <optional>
#include <string_view>

namespace canopy
{

/// How often a robot's cameras and sensors are used.
enum class Pace : std::uint8_t
{
    kExplore,  ///< Every new view, and the same one again within seconds.
    kRoutine,  ///< Now and then, and more where something changed.
};

/// What picks the pace.
enum class PaceMode : std::uint8_t
{
    kAuto,     ///< What the robot does: exploring, or not.
    kExplore,  ///< Always Pace::kExplore.
    kRoutine,  ///< Always Pace::kRoutine.
};

/// The mode called @p name: auto, explore or routine; nullopt for anything else.
[[nodiscard]] std::optional<PaceMode> paceModeNamed(std::string_view name);

/// "explore" or "routine".
[[nodiscard]] std::string_view paceName(Pace pace);

/**
 * @class PaceKeeper
 * @brief Picks one robot's pace.
 * @details In this order: a mode a mission holds, the configured mode, and in kAuto what the robot
 * does. It explores from its first call for a viewpoint until the exploration is done or it has
 * not called for a while; in a world nobody has explored yet, it counts as exploring throughout.
 * Times are the node's clock, s.
 */
class PaceKeeper
{
public:
    PaceKeeper() = default;

    /**
     * @param mode   The configured mode.
     * @param idle_s How long after its last call for a viewpoint a robot still counts as exploring,
     *               s: longer than the longest walk between two viewpoints.
     */
    PaceKeeper(PaceMode mode, double idle_s);

    /// The robot asked for a viewpoint, or reported one, at @p now.
    void exploring(double now) { called_s_ = now; }

    /// Its exploration or search is done.
    void finished() { called_s_.reset(); }

    /**
     * @brief Holds a mode over the configured one.
     * @param mode    The mode; kAuto lets go of what is held.
     * @param until_s When it ends by itself; infinity holds it until the next call.
     */
    void hold(PaceMode mode, double until_s);

    /**
     * @brief The robot's pace.
     * @param now         The time, s.
     * @param known_world Whether the world has been explored: loaded from disk, or an exploration
     *                    of it finished.
     */
    [[nodiscard]] Pace at(double now, bool known_world) const;

private:
    /// A mode a mission holds.
    struct Held
    {
        PaceMode mode    = PaceMode::kAuto;
        double   until_s = 0.0;
    };

    PaceMode              mode_   = PaceMode::kAuto;
    double                idle_s_ = 180.0;
    std::optional<double> called_s_;  // When the robot last asked for or reported a viewpoint.
    std::optional<Held>   held_;
};

}  // namespace canopy

#endif  // CANOPY__FRAMES__PACE_HPP_
