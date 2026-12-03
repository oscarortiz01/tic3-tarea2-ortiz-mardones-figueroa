#pragma once
#include <stdbool.h>
#include <stdint.h>

/* Pure timing policy shared with the host regression test. The read callback
 * owns the sample AND its real timestamp; this policy never creates either. */
typedef enum { CAPTURE_READ_OK, CAPTURE_READ_AGAIN, CAPTURE_READ_ERROR } capture_read_result_t;
typedef enum { CAPTURE_POLL_OK, CAPTURE_POLL_TIMEOUT, CAPTURE_POLL_STOPPED, CAPTURE_POLL_ERROR } capture_poll_result_t;
typedef struct {
    int64_t (*now_us)(void *);
    bool (*stopped)(void *);
    capture_read_result_t (*read_once)(void *);
    void (*wait_us)(void *, uint32_t);
} capture_poll_ops_t;
typedef struct {
    uint32_t retries, not_ready_checks, read_calls;
    uint64_t read_total_us, read_max_us, elapsed_us, wait_requested_us;
} capture_poll_stats_t;

capture_poll_result_t capture_poll_until(const capture_poll_ops_t *ops, void *ctx,
    int64_t deadline_us, uint32_t retry_pause_us, uint32_t max_retries,
    capture_poll_stats_t *stats);
