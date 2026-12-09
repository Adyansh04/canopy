#ifndef CANOPY__DESCRIBE__DESCRIBE_SCHEDULER_HPP_
#define CANOPY__DESCRIBE__DESCRIBE_SCHEDULER_HPP_

/**
 * @file describe_scheduler.hpp
 * @brief Which room or object to ask a describer about next, and when to ask again.
 */

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>

#include "canopy/map/coverage_map.hpp"
#include "canopy/objects/object_map.hpp"
#include "canopy/rooms/room_model.hpp"

namespace canopy
{

/// When a room or an object is worth a description.
struct DescribeParams
{
    int    after         = 3;     ///< Sightings before an object is described.
    double retry_s       = 60.0;  ///< A subject asked about is not asked again sooner, s.
    double rooms_below   = 0.8;   ///< Rooms typed this surely or more need no describer.
    double room_coverage = 0.8;   ///< Share of a room's floor seen before it is described.
};

/// The next subject to describe, if any.
struct DescribeChoice
{
    enum class Kind : std::uint8_t
    {
        kNone,
        kRoom,
        kObject,
    };
    Kind        kind      = Kind::kNone;
    std::size_t room_slot = 0;  ///< Index into RoomModel::rooms() when kind is kRoom.
    int         object_id = 0;  ///< When kind is kObject.
};

/**
 * @class DescribeScheduler
 * @brief Picks one subject at a time for a rate-limited describer: rooms first, since a room's
 *        type steers every search in it, then objects seen often enough.
 */
class DescribeScheduler
{
public:
    explicit DescribeScheduler(DescribeParams params = {});

    /**
     * @brief The next subject to describe.
     * @details A room qualifies once the camera has seen room_coverage of its floor, while no
     * operator or describer typed it and its objects leave its type below rooms_below. An object
     * qualifies once seen DescribeParams::after times, active and not yet described. Neither is
     * asked again within retry_s.
     *
     * @param rooms     The rooms.
     * @param coverage  Camera coverage, tallied per room only when a room is a candidate.
     * @param objects   The object map.
     * @param has_views Whether a room id has views to show the describer.
     * @param has_crop  Whether an object id has a crop to show the describer.
     * @param now_s     The current time, s.
     */
    [[nodiscard]] DescribeChoice next(
        const RoomModel& rooms, const CoverageMap& coverage, const ObjectMap& objects,
        const std::function<bool(std::string_view)>& has_views,
        const std::function<bool(int)>& has_crop, double now_s) const;

    /// Notes that @p subject, a room id or "O12", was asked about at @p now_s.
    void asked(const std::string& subject, double now_s);

    /// Notes that object @p id has its description, or a name that makes one unneeded.
    void described(int id) { described_.insert(id); }

    /// Lets object @p id be described again, as when a better view of it came in.
    void redescribe(int id) { described_.erase(id); }

    /// Forgets every request and description, as when another world is loaded.
    void clear();

    [[nodiscard]] const DescribeParams& params() const { return params_; }

private:
    [[nodiscard]] bool askedSince(const std::string& subject, double now_s) const;

    DescribeParams                params_;
    std::map<std::string, double> requested_at_;  // Subject to when it was last asked about, s.
    std::set<int>                 described_;
};

}  // namespace canopy

#endif  // CANOPY__DESCRIBE__DESCRIBE_SCHEDULER_HPP_
