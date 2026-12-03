#pragma once
#include <stddef.h>
#include <stdint.h>
#include "acquisition_wait.h"

#define CAPTURE_DIAGNOSTICS_VERSION 1
#define CAPTURE_DIAGNOSTICS_TRACE_LIMIT 32

/* Only the producer writes this structure; the consumer reads it after ACQ_DONE.
 * Times are wall time on ESP32, including preemption, not CPU/I2C bus time alone.
 * Diagnostics observe the existing policy and never change a sample timestamp. */
typedef struct {
    uint32_t sample_id;
    int32_t previous_sample_id;
    unsigned result;
    uint64_t schedule_late_us, read_max_us, poll_us;
    uint32_t retries;
    int64_t interval_us;
} capture_diag_event_t;

typedef struct {
    uint32_t fs_hz, slots_polled, slots_skipped, reads;
    uint32_t poll_ok, poll_timeout, poll_error, poll_stopped;
    uint32_t schedule_late_ge_half_period, slots_with_slow_read, retries_max_per_slot;
    uint64_t schedule_late_total_us, schedule_late_max_us;
    uint64_t read_call_total_us, read_call_max_us, poll_total_us, poll_max_us;
    uint64_t retry_wait_requested_us;
    uint32_t interval_count, interval_short, interval_long, interval_id_gaps;
    int64_t interval_min_us, interval_max_us, previous_t_us;
    int32_t previous_sample_id;
    uint32_t trace_total, trace_stored;
    capture_diag_event_t trace[CAPTURE_DIAGNOSTICS_TRACE_LIMIT];
} capture_diagnostics_t;

void capture_diagnostics_reset(capture_diagnostics_t *d, uint32_t fs_hz);
void capture_diagnostics_skip(capture_diagnostics_t *d, uint32_t sample_id, uint64_t late_us);
void capture_diagnostics_poll(capture_diagnostics_t *d, uint32_t sample_id,
    uint64_t late_us, capture_poll_result_t result, const capture_poll_stats_t *stats,
    int64_t sample_t_us);
/* Returns JSON length, or 0 on insufficient capacity. No I/O or allocation. */
size_t capture_diagnostics_json(char *dst, size_t capacity, const capture_diagnostics_t *d);
