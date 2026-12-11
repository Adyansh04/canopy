/*
 * canopy's LTTng-UST tracepoint provider, built only with -DCANOPY_TRACING=ON. C, as LTTng's
 * probe code is; C++ code calls these through canopy/node/detail/tracing.hpp.
 *
 * Record with lttng (or ros2 trace with -u 'canopy:*'):
 *   lttng create canopy && lttng enable-event -u 'canopy:*' && lttng start
 */

#undef LTTNG_UST_TRACEPOINT_PROVIDER
#define LTTNG_UST_TRACEPOINT_PROVIDER canopy

#undef LTTNG_UST_TRACEPOINT_INCLUDE
#define LTTNG_UST_TRACEPOINT_INCLUDE "canopy/node/detail/tracing_provider.h"

#if !defined(CANOPY__NODE__DETAIL__TRACING_PROVIDER_H_) ||                                         \
    defined(LTTNG_UST_TRACEPOINT_HEADER_MULTI_READ)
#define CANOPY__NODE__DETAIL__TRACING_PROVIDER_H_

#include <lttng/tracepoint.h>
#include <stdint.h>

/* LTTng's field lists are macro arguments without commas, which clang-format cannot lay out. */
/* clang-format off */

/* A source's detections arrived: which source, and the stamp of what they were cut from. */
LTTNG_UST_TRACEPOINT_EVENT(
    canopy, observation_received,
    LTTNG_UST_TP_ARGS(const char*, source, double, stamp_s, uint32_t, count),
    LTTNG_UST_TP_FIELDS(
        lttng_ust_field_string(source, source)
        lttng_ust_field_float(double, stamp_s, stamp_s)
        lttng_ust_field_integer(uint32_t, count, count)))

/* One frame's detections were fused into the object map. */
LTTNG_UST_TRACEPOINT_EVENT(
    canopy, batch_fused,
    LTTNG_UST_TP_ARGS(const char*, source, double, stamp_s, uint32_t, detections, uint32_t, objects),
    LTTNG_UST_TP_FIELDS(
        lttng_ust_field_string(source, source)
        lttng_ust_field_float(double, stamp_s, stamp_s)
        lttng_ust_field_integer(uint32_t, detections, detections)
        lttng_ust_field_integer(uint32_t, objects, objects)))

/* A next-viewpoint request arrived. */
LTTNG_UST_TRACEPOINT_EVENT(
    canopy, plan_requested,
    LTTNG_UST_TP_ARGS(const char*, mode),
    LTTNG_UST_TP_FIELDS(
        lttng_ust_field_string(mode, mode)))

/* The reply to it left: the viewpoint id, 0 when there was none, and its status. */
LTTNG_UST_TRACEPOINT_EVENT(
    canopy, plan_replied,
    LTTNG_UST_TP_ARGS(uint32_t, viewpoint_id, uint8_t, status),
    LTTNG_UST_TP_FIELDS(
        lttng_ust_field_integer(uint32_t, viewpoint_id, viewpoint_id)
        lttng_ust_field_integer(uint8_t, status, status)))

/* A new snapshot of the world went out: its sequence number and object count. */
LTTNG_UST_TRACEPOINT_EVENT(
    canopy, snapshot_published,
    LTTNG_UST_TP_ARGS(uint64_t, sequence, uint32_t, objects),
    LTTNG_UST_TP_FIELDS(
        lttng_ust_field_integer(uint64_t, sequence, sequence)
        lttng_ust_field_integer(uint32_t, objects, objects)))

/* The world was written to disk, or failed to be. */
LTTNG_UST_TRACEPOINT_EVENT(
    canopy, save_done,
    LTTNG_UST_TP_ARGS(int, ok),
    LTTNG_UST_TP_FIELDS(
        lttng_ust_field_integer(int, ok, ok)))

/* clang-format on */

#endif /* CANOPY__NODE__DETAIL__TRACING_PROVIDER_H_ */

#include <lttng/tracepoint-event.h>
