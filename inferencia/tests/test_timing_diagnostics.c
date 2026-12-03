/* Pure synthetic fixtures: no sensor, radio or physical capture. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "capture_diagnostics.h"

int main(void)
{
    capture_diagnostics_t d;
    capture_diagnostics_reset(&d,200);
    capture_poll_stats_t normal={.read_calls=1,.read_total_us=50,.read_max_us=50,.elapsed_us=50};
    capture_diagnostics_poll(&d,0,100,CAPTURE_POLL_OK,&normal,1050);
    capture_diagnostics_poll(&d,1,200,CAPTURE_POLL_OK,&normal,6050);
    assert(d.interval_count==1 && d.interval_min_us==5000 && d.interval_max_us==5000);
    assert(d.trace_total==0 && d.poll_ok==2);

    capture_poll_stats_t delayed={.read_calls=2,.read_total_us=100,.read_max_us=50,
        .elapsed_us=350,.wait_requested_us=200,.retries=1};
    capture_diagnostics_poll(&d,2,3000,CAPTURE_POLL_OK,&delayed,14050);
    capture_diagnostics_poll(&d,3,0,CAPTURE_POLL_OK,&normal,16050);
    assert(d.interval_long==1 && d.interval_short==1 && d.schedule_late_ge_half_period==1);
    assert(d.trace[0].sample_id==2 && d.trace[0].previous_sample_id==1 && d.trace[0].interval_us==8000);
    assert(d.trace[1].interval_us==2000);
    capture_diagnostics_skip(&d,4,6000);
    capture_poll_stats_t timeout={.read_calls=20,.read_total_us=1000,.read_max_us=50,
        .elapsed_us=5000,.wait_requested_us=4000,.retries=19};
    capture_diagnostics_poll(&d,5,0,CAPTURE_POLL_TIMEOUT,&timeout,0);
    capture_diagnostics_poll(&d,6,0,CAPTURE_POLL_ERROR,&normal,0);
    capture_poll_stats_t stopped={0};
    capture_diagnostics_poll(&d,7,0,CAPTURE_POLL_STOPPED,&stopped,0);
    capture_diagnostics_poll(&d,8,0,CAPTURE_POLL_OK,&normal,41050);
    assert(d.slots_polled==8 && d.slots_skipped==1);
    assert(d.poll_ok==5 && d.poll_timeout==1 && d.poll_error==1 && d.poll_stopped==1);
    assert(d.interval_count==4 && d.interval_long==2 && d.interval_id_gaps==1);
    assert(d.interval_min_us==2000 && d.interval_max_us==25000);
    assert(d.reads==27 && d.read_call_total_us==1350 && d.read_call_max_us==50);
    assert(d.retry_wait_requested_us==4200 && d.retries_max_per_slot==19);
    assert(d.schedule_late_max_us==3000 && d.poll_max_us==5000);

    capture_diagnostics_reset(&d,200);
    capture_poll_stats_t slow={.read_calls=1,.read_total_us=9000,.read_max_us=9000,.elapsed_us=9000};
    capture_diagnostics_poll(&d,0,0,CAPTURE_POLL_OK,&slow,9000);
    assert(d.slots_with_slow_read==1 && d.schedule_late_ge_half_period==0);
    assert(d.trace[0].read_max_us==9000 && d.trace[0].poll_us==9000);

    /* Trace truncation is explicit; counters cover all attempts. */
    capture_diagnostics_reset(&d,200);
    for (uint32_t i=0;i<40;i++) capture_diagnostics_poll(&d,i,0,CAPTURE_POLL_TIMEOUT,&timeout,0);
    assert(d.trace_total==40 && d.trace_stored==32 && d.poll_timeout==40);
    static char json[12288];
    size_t n=capture_diagnostics_json(json,sizeof(json),&d);
    assert(n>0 && n==strlen(json) && strstr(json,"\"trace_overflow\":8"));
    puts(json); /* Parsed by the Python protocol validator as well. */
    char guard[4]={'a','b','c','d'};
    assert(capture_diagnostics_json(guard+1,1,&d)==0 && guard[0]=='a' && guard[2]=='c');
    assert(capture_diagnostics_json(guard,0,&d)==0 && guard[3]=='d');

    /* Worst-width numbers leave room for session_end's fixed fields. */
    d.schedule_late_total_us=d.schedule_late_max_us=UINT64_MAX;
    d.read_call_total_us=d.read_call_max_us=d.poll_total_us=d.poll_max_us=UINT64_MAX;
    d.retry_wait_requested_us=UINT64_MAX;
    for(uint32_t i=0;i<d.trace_stored;i++) {
        d.trace[i].sample_id=UINT32_MAX;
        d.trace[i].previous_sample_id=INT32_MAX;
        d.trace[i].schedule_late_us=d.trace[i].read_max_us=d.trace[i].poll_us=UINT64_MAX;
        d.trace[i].retries=UINT32_MAX;
        d.trace[i].interval_us=INT64_MIN;
    }
    n=capture_diagnostics_json(json,sizeof(json),&d);
    assert(n>0 && n<sizeof(json)-900);
    puts(json);
    puts("timing diagnostics software fixtures OK");
    return 0;
}
