#include "capture_diagnostics.h"
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static void trace(capture_diagnostics_t *d, capture_diag_event_t event)
{
    d->trace_total++;
    if (d->trace_stored < CAPTURE_DIAGNOSTICS_TRACE_LIMIT)
        d->trace[d->trace_stored++] = event;
}

void capture_diagnostics_reset(capture_diagnostics_t *d, uint32_t fs_hz)
{
    memset(d,0,sizeof(*d));
    d->fs_hz = fs_hz;
    d->previous_sample_id = -1;
}

void capture_diagnostics_skip(capture_diagnostics_t *d, uint32_t sample_id, uint64_t late_us)
{
    d->slots_skipped++;
    trace(d,(capture_diag_event_t){.sample_id=sample_id,
        .previous_sample_id=d->previous_sample_id,.result=4,.schedule_late_us=late_us});
}

void capture_diagnostics_poll(capture_diagnostics_t *d, uint32_t sample_id,
    uint64_t late_us, capture_poll_result_t result, const capture_poll_stats_t *s,
    int64_t sample_t_us)
{
    uint64_t period_us = 1000000 / d->fs_hz;
    d->slots_polled++;
    d->reads += s->read_calls;
    d->schedule_late_total_us += late_us;
    if (late_us > d->schedule_late_max_us) d->schedule_late_max_us = late_us;
    if (late_us >= period_us/2) d->schedule_late_ge_half_period++;
    d->read_call_total_us += s->read_total_us;
    if (s->read_max_us > d->read_call_max_us) d->read_call_max_us = s->read_max_us;
    if (s->read_max_us >= period_us/2) d->slots_with_slow_read++;
    d->poll_total_us += s->elapsed_us;
    if (s->elapsed_us > d->poll_max_us) d->poll_max_us = s->elapsed_us;
    d->retry_wait_requested_us += s->wait_requested_us;
    if (s->retries > d->retries_max_per_slot) d->retries_max_per_slot = s->retries;
    switch (result) {
        case CAPTURE_POLL_OK: d->poll_ok++; break;
        case CAPTURE_POLL_TIMEOUT: d->poll_timeout++; break;
        case CAPTURE_POLL_ERROR: d->poll_error++; break;
        case CAPTURE_POLL_STOPPED: d->poll_stopped++; break;
    }
    int64_t interval_us = 0;
    bool irregular = result != CAPTURE_POLL_OK || late_us >= period_us/2 ||
        s->read_max_us >= period_us/2 || s->elapsed_us >= period_us;
    int32_t previous_id = d->previous_sample_id;
    if (result == CAPTURE_POLL_OK) {
        if (previous_id >= 0) {
            interval_us = sample_t_us - d->previous_t_us;
            if (!d->interval_count || interval_us < d->interval_min_us) d->interval_min_us = interval_us;
            if (!d->interval_count || interval_us > d->interval_max_us) d->interval_max_us = interval_us;
            d->interval_count++;
            if (interval_us < (int64_t)(period_us/2)) { d->interval_short++; irregular=true; }
            if (interval_us > (int64_t)(period_us*3/2)) { d->interval_long++; irregular=true; }
            if (sample_id != (uint32_t)previous_id+1) { d->interval_id_gaps++; irregular=true; }
        }
        d->previous_sample_id = (int32_t)sample_id;
        d->previous_t_us = sample_t_us;
    }
    if (irregular) trace(d,(capture_diag_event_t){.sample_id=sample_id,
        .previous_sample_id=previous_id,.result=(unsigned)result,.schedule_late_us=late_us,
        .read_max_us=s->read_max_us,.poll_us=s->elapsed_us,.retries=s->retries,.interval_us=interval_us});
}

static bool append(char *dst, size_t cap, size_t *used, const char *fmt, ...)
{
    if (*used >= cap) return false;
    va_list args; va_start(args,fmt);
    int n = vsnprintf(dst+*used,cap-*used,fmt,args);
    va_end(args);
    if (n < 0 || (size_t)n >= cap-*used) return false;
    *used += (size_t)n;
    return true;
}

size_t capture_diagnostics_json(char *dst, size_t cap, const capture_diagnostics_t *d)
{
    size_t used=0;
    if (!append(dst,cap,&used,"{\"version\":%d,\"fs_hz\":%"PRIu32,
        CAPTURE_DIAGNOSTICS_VERSION,d->fs_hz)) return 0;
#define U32(key) if (!append(dst,cap,&used,",\""#key"\":%"PRIu32,d->key)) return 0
#define U64(key) if (!append(dst,cap,&used,",\""#key"\":%"PRIu64,d->key)) return 0
    U32(slots_polled); U32(slots_skipped); U32(reads);
    U32(poll_ok); U32(poll_timeout); U32(poll_error); U32(poll_stopped);
    U32(schedule_late_ge_half_period); U32(slots_with_slow_read); U32(retries_max_per_slot);
    U64(schedule_late_total_us); U64(schedule_late_max_us);
    U64(read_call_total_us); U64(read_call_max_us); U64(poll_total_us); U64(poll_max_us);
    U64(retry_wait_requested_us);
    U32(interval_count); U32(interval_short); U32(interval_long); U32(interval_id_gaps);
    U32(trace_total); U32(trace_stored);
#undef U32
#undef U64
    if (!append(dst,cap,&used,",\"interval_min_us\":%"PRId64",\"interval_max_us\":%"PRId64
        ",\"trace_overflow\":%"PRIu32",\"trace\":[",d->interval_min_us,d->interval_max_us,
        d->trace_total-d->trace_stored)) return 0;
    static const char *names[]={"ok","timeout","stopped","error","missed_deadline"};
    for (uint32_t i=0;i<d->trace_stored;i++) {
        const capture_diag_event_t *e=&d->trace[i];
        if (!append(dst,cap,&used,"%s{\"sample_id\":%"PRIu32",\"previous_sample_id\":%"PRId32
            ",\"result\":\"%s\",\"schedule_late_us\":%"PRIu64",\"read_max_us\":%"PRIu64
            ",\"poll_us\":%"PRIu64",\"retries\":%"PRIu32",\"interval_us\":%"PRId64"}",
            i?",":"",e->sample_id,e->previous_sample_id,names[e->result],e->schedule_late_us,
            e->read_max_us,e->poll_us,e->retries,e->interval_us)) return 0;
    }
    if (!append(dst,cap,&used,"]}")) return 0;
    return used;
}
