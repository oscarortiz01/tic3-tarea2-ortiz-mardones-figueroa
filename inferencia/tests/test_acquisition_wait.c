/* Software-only deterministic sensor/clock fixtures; not a hardware validation. */
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include "acquisition_wait.h"

typedef struct {
    int64_t clock, ready_at, stop_at, sample_time;
    unsigned reads, samples, wait_total, error_on_call;
    bool frozen;
} fixture_t;
static int64_t now_us(void *p){return ((fixture_t*)p)->clock;}
static bool stopped(void *p){fixture_t *f=p;return f->stop_at>=0 && f->clock>=f->stop_at;}
static capture_read_result_t read_once(void *p){
    fixture_t *f=p;f->reads++;
    bool ready=f->clock>=f->ready_at;
    if(!f->frozen)f->clock+=50; /* synthetic duration, not a hardware measurement */
    if(f->reads==f->error_on_call)return CAPTURE_READ_ERROR;
    if(!ready)return CAPTURE_READ_AGAIN;
    f->sample_time=f->clock;f->samples++;f->ready_at+=5000;
    return CAPTURE_READ_OK;
}
static void wait_us(void *p,uint32_t delay){fixture_t *f=p;f->wait_total+=delay;if(!f->frozen)f->clock+=delay;}
static const capture_poll_ops_t ops={now_us,stopped,read_once,wait_us};
static fixture_t fixture(int64_t ready){return (fixture_t){.ready_at=ready,.stop_at=-1,.sample_time=-1};}
int main(void){
    capture_poll_stats_t st;
    fixture_t f=fixture(1000);
    assert(capture_poll_until(&ops,&f,5000,200,32,&st)==CAPTURE_POLL_OK);
    assert(f.samples==1 && f.reads==5 && st.retries==4 && st.not_ready_checks==4);
    assert(f.sample_time==1050); /* policy must not replace this with the slot time */
    assert(st.read_calls==5 && st.read_total_us==250 && st.read_max_us==50);
    assert(st.wait_requested_us==800 && st.elapsed_us==1050);

    f=fixture(INT64_MAX);
    assert(capture_poll_until(&ops,&f,5000,200,32,&st)==CAPTURE_POLL_TIMEOUT);
    assert(f.clock==5000 && f.samples==0 && f.sample_time==-1 && st.not_ready_checks==20);
    assert(st.read_calls==20 && st.read_total_us==1000 && st.elapsed_us==5000);
    assert(st.wait_requested_us==4000);

    f=fixture(INT64_MAX);f.frozen=true;
    assert(capture_poll_until(&ops,&f,5000,200,3,&st)==CAPTURE_POLL_TIMEOUT);
    assert(f.reads==4 && st.retries==3); /* bounded even if the clock does not advance */
    assert(st.read_total_us==0 && st.elapsed_us==0 && st.wait_requested_us==600);

    f=fixture(INT64_MAX);f.stop_at=600;
    assert(capture_poll_until(&ops,&f,5000,200,32,&st)==CAPTURE_POLL_STOPPED);
    assert(f.clock<=850 && f.samples==0 && f.reads==3);
    assert(st.read_calls==3 && st.read_total_us==150 && st.wait_requested_us==600 && st.elapsed_us==750);
    f=fixture(0);f.stop_at=0;
    assert(capture_poll_until(&ops,&f,5000,200,32,&st)==CAPTURE_POLL_STOPPED && f.reads==0);
    assert(st.read_calls==0 && st.read_total_us==0 && st.elapsed_us==0);

    f=fixture(INT64_MAX);f.error_on_call=1;
    assert(capture_poll_until(&ops,&f,5000,200,32,&st)==CAPTURE_POLL_ERROR);
    assert(f.reads==1 && st.retries==0 && f.sample_time==-1);
    assert(st.read_calls==1 && st.read_total_us==50 && st.elapsed_us==50);

    f=fixture(5000);
    assert(capture_poll_until(&ops,&f,5000,200,32,&st)==CAPTURE_POLL_TIMEOUT && f.samples==0);
    assert(capture_poll_until(&ops,&f,10000,200,32,&st)==CAPTURE_POLL_OK && f.samples==1 && f.sample_time==5050);

    /* Same nominal 200-Hz sensor with a phase offset and varying OS wake jitter.
     * The old single check discards early slots. This policy waits for fresh data. */
    f=fixture(1000);uint32_t retries=0;int64_t previous=-1;
    for(int slot=0;slot<1000;slot++){
        f.clock=(int64_t)slot*5000+(slot%7)*200;
        assert(capture_poll_until(&ops,&f,(int64_t)(slot+1)*5000,200,32,&st)==CAPTURE_POLL_OK);
        assert(f.sample_time>previous);previous=f.sample_time;retries+=st.retries;
    }
    assert(f.samples==1000 && retries>0);
    puts("C timing policy: phase jitter, bounded retries, deadline, STOP, errors and real timestamps OK (software fixtures).");
    return 0;
}
