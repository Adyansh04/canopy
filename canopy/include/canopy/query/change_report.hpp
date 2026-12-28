#ifndef CANOPY__QUERY__CHANGE_REPORT_HPP_
#define CANOPY__QUERY__CHANGE_REPORT_HPP_

/**
 * @file change_report.hpp
 * @brief What is different in the building since some moment, and what nobody could check.
 *
 * Read from the snapshot: the objects, what the last looks at their places showed, and the history.
 * An object counts once, with what became of it in the end: one moved twice has moved, and one that
 * is back where it was has not.
 */

#include <Eigen/Core>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "canopy/map/grid.hpp"
#include "canopy/world/world_snapshot.hpp"

namespace canopy
{

/// Where something stands or stood, map frame.
struct Spot
{
    Footprint box;
    double    z_min = 0.0;  ///< m.
    double    z_max = 0.0;  ///< m.
};

/// What became of an object.
struct Change
{
    enum class Kind : std::uint8_t
    {
        kMoved,     ///< It stands elsewhere, or is in a robot's hand.
        kMissing,   ///< Its place was seen without it.
        kReplaced,  ///< The same, and `other` stands there.
        kNew,       ///< It was not there before; `other`, a missing one it may be.
        kUnseen,    ///< No look has shown whether it is still there; `other`, what hides it.
    };

    /// Why an object is kUnseen.
    enum class Unseen : std::uint8_t
    {
        kNotLookedAt,    ///< No still camera has had its place in view.
        kHidden,         ///< Something nearer hid most of it.
        kNotRecognised,  ///< Something stands there, and no detector called it this object.
        kUnsure,         ///< A look saw past it, which is too little to call it gone.
    };

    Kind                kind   = Kind::kMoved;
    Unseen              why    = Unseen::kNotLookedAt;
    const MappedObject* object = nullptr;  ///< Valid while the snapshot is.
    double              stamp  = 0.0;  ///< When it showed, s; for kUnseen, the best look since, 0
                                       ///< for none.
    double seen_before = 0.0;  ///< When it was last seen where it was before, s; 0 for kNew.
    Spot   before;             ///< Where it stood; for kNew, where it stands.
    Spot   after;              ///< Where it stands now; `before` unless it was moved.
    int    other = 0;          ///< By id; 0 for none known.
    /// How sure that is, 0 to 1; for kUnseen, that the object is still there.
    double belief = 0.0;
};

/// "moved", "missing", "replaced", "new", "unseen".
[[nodiscard]] std::string_view changeName(Change::Kind kind);

/// "not_looked_at", "hidden", "not_recognised", "unsure".
[[nodiscard]] std::string_view unseenName(Change::Unseen why);

/**
 * @brief What has changed since @p since, and what could not be checked, by object id.
 * @param world      The world now; the changes point into it.
 * @param since      Counted from, s.
 * @param now        The time, s.
 * @param gone_after Looks past an object's place that take it for gone
 *                   (ObjectMapParams::relink_misses).
 */
[[nodiscard]] std::vector<Change>
changesSince(const WorldSnapshot& world, double since, double now, int gone_after);

}  // namespace canopy

#endif  // CANOPY__QUERY__CHANGE_REPORT_HPP_
