#include "acquisition_wait.h"

static capture_poll_result_t finish(const capture_poll_ops_t *ops, void *ctx,
    int64_t start_us, capture_poll_stats_t *stats, capture_poll_result_t result)
{
    int64_t elapsed = ops->now_us(ctx) - start_us;
    stats->elapsed_us = elapsed > 0 ? (uint64_t)elapsed : 0;
    return result;
}

capture_poll_result_t capture_poll_until(const capture_poll_ops_t *ops, void *ctx,
    int64_t deadline_us, uint32_t retry_pause_us, uint32_t max_retries,
    capture_poll_stats_t *stats)
{
    *stats = (capture_poll_stats_t){0};
    int64_t start_us = ops->now_us(ctx);
    bool first = true;
    for (;;) {
        if (ops->stopped(ctx)) return finish(ops,ctx,start_us,stats,CAPTURE_POLL_STOPPED);
        int64_t read_start_us = ops->now_us(ctx);
        if (read_start_us >= deadline_us) return finish(ops,ctx,start_us,stats,CAPTURE_POLL_TIMEOUT);
        if (!first) stats->retries++;
        first = false;
        capture_read_result_t result = ops->read_once(ctx);
        int64_t elapsed = ops->now_us(ctx) - read_start_us;
        uint64_t read_us = elapsed > 0 ? (uint64_t)elapsed : 0;
        stats->read_calls++;
        stats->read_total_us += read_us;
        if (read_us > stats->read_max_us) stats->read_max_us = read_us;
        if (result == CAPTURE_READ_OK) return finish(ops,ctx,start_us,stats,CAPTURE_POLL_OK);
        if (result != CAPTURE_READ_AGAIN) return finish(ops,ctx,start_us,stats,CAPTURE_POLL_ERROR);
        stats->not_ready_checks++;
        if (ops->stopped(ctx)) return finish(ops,ctx,start_us,stats,CAPTURE_POLL_STOPPED);
        int64_t remaining = deadline_us - ops->now_us(ctx);
        if (remaining <= 0 || stats->retries >= max_retries) return finish(ops,ctx,start_us,stats,CAPTURE_POLL_TIMEOUT);
        uint32_t delay = retry_pause_us;
        if ((int64_t)delay > remaining) delay = (uint32_t)remaining;
        stats->wait_requested_us += delay;
        ops->wait_us(ctx, delay);
    }
}
