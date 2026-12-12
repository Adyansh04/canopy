/**
 * @file tracing.hpp
 * @brief canopy's tracepoints: LTTng-UST events with -DCANOPY_TRACING=ON, nothing otherwise.
 * @details Each function records one event of the `canopy` provider, which `lttng` or
 * `ros2 trace` records beside ROS's own (`canopy:*`). Built without tracing, each is an empty
 * inline function the compiler removes.
 */

#ifndef CANOPY__NODE__DETAIL__TRACING_HPP_
#define CANOPY__NODE__DETAIL__TRACING_HPP_

#include <cstdint>

#ifdef CANOPY_TRACING
#include "canopy/node/detail/tracing_provider.h"
#endif

namespace canopy::trace
{

/**
 * @brief A source's detections arrived.
 * @param source  The source's name.
 * @param stamp_s The stamp of the frame they were cut from, s.
 * @param count   How many detections.
 */
inline void observationReceived(
    [[maybe_unused]] const char* source, [[maybe_unused]] double stamp_s,
    [[maybe_unused]] std::uint32_t count)
{
#ifdef CANOPY_TRACING
    lttng_ust_tracepoint(canopy, observation_received, source, stamp_s, count);
#endif
}

/**
 * @brief One frame's detections were fused into the object map.
 * @param source     The source's name.
 * @param stamp_s    The frame's stamp, s.
 * @param detections How many detections the frame held.
 * @param objects    How many objects the map holds after it.
 */
inline void batchFused(
    [[maybe_unused]] const char* source, [[maybe_unused]] double stamp_s,
    [[maybe_unused]] std::uint32_t detections, [[maybe_unused]] std::uint32_t objects)
{
#ifdef CANOPY_TRACING
    lttng_ust_tracepoint(canopy, batch_fused, source, stamp_s, detections, objects);
#endif
}

/**
 * @brief A next-viewpoint request arrived.
 * @param mode The strategy the request names, or the default when it names none.
 */
inline void planRequested([[maybe_unused]] const char* mode)
{
#ifdef CANOPY_TRACING
    lttng_ust_tracepoint(canopy, plan_requested, mode);
#endif
}

/**
 * @brief The reply to a next-viewpoint request left.
 * @param viewpoint_id The viewpoint's id, 0 when there was none.
 * @param status       The reply's status.
 */
inline void
planReplied([[maybe_unused]] std::uint32_t viewpoint_id, [[maybe_unused]] std::uint8_t status)
{
#ifdef CANOPY_TRACING
    lttng_ust_tracepoint(canopy, plan_replied, viewpoint_id, status);
#endif
}

/**
 * @brief A snapshot of the world went out.
 * @param sequence The snapshot's sequence number.
 * @param objects  The objects in it.
 */
inline void
snapshotPublished([[maybe_unused]] std::uint64_t sequence, [[maybe_unused]] std::uint32_t objects)
{
#ifdef CANOPY_TRACING
    lttng_ust_tracepoint(canopy, snapshot_published, sequence, objects);
#endif
}

/**
 * @brief The world was written to disk, or failed to be.
 * @param ok Whether the save succeeded.
 */
inline void saveDone([[maybe_unused]] bool ok)
{
#ifdef CANOPY_TRACING
    lttng_ust_tracepoint(canopy, save_done, ok ? 1 : 0);
#endif
}

}  // namespace canopy::trace

#endif  // CANOPY__NODE__DETAIL__TRACING_HPP_
