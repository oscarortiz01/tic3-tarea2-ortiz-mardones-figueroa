/* Tarea 2: control TCP, muestras TCP/UDP; STOP drena cola y bloque parcial.
 * El driver y el cableado BMI270 provienen de la Tarea 1 (SDA42/SCL2).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_rom_sys.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "lwip/sockets.h"
#include "lwip/inet.h"
#include "bmi270_sensor.h"
#include "acquisition_wait.h"
#include "capture_diagnostics.h"
#include "b2_model_store.h"
#include "b2_local_infer.h"
#include "esp_system.h"
#define CONNECTED BIT0
#define STOP BIT0
#define ACQ_DONE BIT1
#define TX_DONE BIT2
#define SERVER "10.42.0.1"
#define PORT 8080
static EventGroupHandle_t wifi_events,session_events;
static SemaphoreHandle_t tcp_lock;
static QueueHandle_t samples_queue;
static int tcp_sock=-1,udp_sock=-1;
static struct sockaddr_in udp_dest;
static bool sensor_ok,active,transport_ok;
static char sid[64],protocol[4];
static int range_g=8,target_samples=1500,sample_hz=CAPTURE_DEFAULT_HZ;
static uint32_t attempted,acquired,queue_dropped,sensor_errors,not_ready,missed_deadlines,packets_sent,samples_sent;
// Retries are additional reads within ONE slot, never extra attempted samples.
// not_ready counts slots exhausted without fresh data, after all bounded retries.
static uint32_t ready_retries,not_ready_checks;
static int64_t start_us,end_us;
static capture_diagnostics_t timing_diagnostics;

/* Validated flat JSON: commands contain only ASCII identifiers and integers.
 * Deliberately no generic expressions, truncation or nested JSON accepted.
 */
static void spaces(const char **p){while(isspace((unsigned char)**p))++*p;}
static bool quoted(const char **p,char *dst,size_t cap){
    if(*(*p)++!='"')return false;
    size_t n=0;
    while(**p && **p!='"'){
        unsigned char c=*(*p)++;
        if(c<32 || c=='\\' || n+1>=cap)return false;
        dst[n++]=c;
    }
    if(**p!='"')return false;
    ++*p;dst[n]=0;return true;
}
static bool field(const char *json,const char *wanted,char *out,size_t cap){
    const char *p=json;bool found=false;
    spaces(&p);if(*p++!='{')return false;
    for(int i=0;i<16;i++){
        char key[40],val[96];spaces(&p);
        if(!quoted(&p,key,sizeof(key)))return false;
        spaces(&p);if(*p++!=':')return false;spaces(&p);
        if(*p=='"'){if(!quoted(&p,val,sizeof(val)))return false;}
        else{
            size_t n=0;if(*p=='-')val[n++]=*p++;
            if(!isdigit((unsigned char)*p))return false;
            while(isdigit((unsigned char)*p)){if(n+1>=sizeof(val))return false;val[n++]=*p++;}
            val[n]=0;
        }
        if(!strcmp(key,wanted)){
            if(found || strlen(val)>=cap)return false;
            strcpy(out,val);found=true;
        }
        spaces(&p);
        if(*p=='}'){p++;spaces(&p);return *p==0 && found;}
        if(*p++!=',')return false;
    }
    return false;
}
static bool integer(const char *s,const char *key,int *value,int lo,int hi){
    char v[32],*end;if(!field(s,key,v,sizeof(v)))return false;
    long n=strtol(v,&end,10);if(*end || n<lo || n>hi)return false;
    *value=(int)n;return true;
}
static bool send_tcp(const char *text,size_t len){
    bool ok=true;xSemaphoreTake(tcp_lock,portMAX_DELAY);
    while(len){int n=send(tcp_sock,text,len,0);if(n<=0){ok=false;break;}text+=n;len-=n;}
    xSemaphoreGive(tcp_lock);return ok;
}
static void status(const char *text){send_tcp(text,strlen(text));}
static void error_msg(const char *reason){
    char msg[200];snprintf(msg,sizeof(msg),"{\"status\":\"error\",\"reason\":\"%s\"}\n",reason);status(msg);
}
static bool transmit(capture_sample_t *b,int n,uint32_t block){
    int parts=(n+9)/10;
    // Identical payload partition for both protocols; under WLAN MTU.
    for(int part=0;part<parts;part++){
        int count=n-part*10;if(count>10)count=10;
        char msg[1800];
        int w=snprintf(msg,sizeof(msg),"{\"type\":\"block\",\"sid\":\"%s\",\"block\":%"PRIu32",\"part\":%d,\"total_parts\":%d,\"protocol\":\"%s\",\"unit\":\"m/s2\",\"samples\":[",sid,block,part+1,parts,protocol);
        for(int i=0;i<count;i++){
            capture_sample_t *s=&b[part*10+i];
            int k=snprintf(msg+w,sizeof(msg)-w,"%s[%"PRIu32",%"PRId64",%.5f,%.5f,%.5f,%.5f,%.5f,%.5f]",i?",":"",s->sample_id,s->t_us,s->v[0],s->v[1],s->v[2],s->v[3],s->v[4],s->v[5]);
            if(k<0 || (size_t)k>=sizeof(msg)-w)return false;
            w+=k;
        }
        if((size_t)w+4>=sizeof(msg))return false;
        memcpy(msg+w,"]}\n",3);w+=3;
        bool ok=!strcmp(protocol,"UDP")?sendto(udp_sock,msg,w,0,(struct sockaddr*)&udp_dest,sizeof(udp_dest))==w:send_tcp(msg,w);
        if(!ok)return false;
        packets_sent++;samples_sent+=count;
        // Apply identical inter-chunk yield in both protocols.
        vTaskDelay(pdMS_TO_TICKS(1));
    }
    return true;
}
static int64_t poll_now(void *ctx){return esp_timer_get_time();}
static bool poll_stopped(void *ctx){return (xEventGroupGetBits(session_events)&STOP)!=0;}
static capture_read_result_t poll_read(void *ctx){
    esp_err_t e=capture_sensor_read((capture_sample_t *)ctx);
    if(e==ESP_OK)return CAPTURE_READ_OK;
    return e==ESP_ERR_NOT_FINISHED?CAPTURE_READ_AGAIN:CAPTURE_READ_ERROR;
}
static void poll_wait(void *ctx,uint32_t us){esp_rom_delay_us(us);}
static const capture_poll_ops_t poll_ops={poll_now,poll_stopped,poll_read,poll_wait};
static void producer(void *arg){
    int64_t next=esp_timer_get_time();start_us=next;
    const int64_t period_us=1000000/sample_hz;
    while(attempted<(uint32_t)target_samples && !(xEventGroupGetBits(session_events)&STOP)){
        int64_t now=esp_timer_get_time();
        if(now<next){
            // Yield while far from the deadline; avoid rounding the last part
            // to a whole RTOS tick, which introduced phase jitter at 200 Hz.
            if(next-now>1500)vTaskDelay(pdMS_TO_TICKS(1));
            else esp_rom_delay_us((uint32_t)(next-now));
            continue;
        }
        // Count overdue slots; never fabricate catch-up samples.
        while(now-next>=period_us && attempted<(uint32_t)target_samples){
            capture_diagnostics_skip(&timing_diagnostics,attempted,(uint64_t)(now-next));
            attempted++;missed_deadlines++;next+=period_us;
        }
        if(attempted>=(uint32_t)target_samples)break;
        capture_sample_t s={.sample_id=attempted};
        int64_t scheduled_us=next;next+=period_us;
        capture_poll_stats_t stats;
        int64_t poll_start_us=esp_timer_get_time();
        capture_poll_result_t result=capture_poll_until(&poll_ops,&s,next,
            CAPTURE_READY_RETRY_US,CAPTURE_READY_MAX_RETRIES,&stats);
        capture_diagnostics_poll(&timing_diagnostics,attempted,
            poll_start_us>scheduled_us?(uint64_t)(poll_start_us-scheduled_us):0,
            result,&stats,s.t_us);
        ready_retries+=stats.retries;not_ready_checks+=stats.not_ready_checks;
        if(result==CAPTURE_POLL_STOPPED)break;
        attempted++;
        if(result==CAPTURE_POLL_OK){acquired++;if(xQueueSend(samples_queue,&s,0)!=pdTRUE)queue_dropped++;}
        else if(result==CAPTURE_POLL_TIMEOUT)not_ready++;
        else sensor_errors++;
    }
    end_us=esp_timer_get_time();xEventGroupSetBits(session_events,ACQ_DONE);vTaskDelete(NULL);
}
static void consumer(void *arg){
    static capture_sample_t b[CAPTURE_MAX_HZ];int count=0;uint32_t block=0;
    while(1){
        if(xQueueReceive(samples_queue,&b[count],pdMS_TO_TICKS(20))==pdTRUE)count++;
        bool done=(xEventGroupGetBits(session_events)&ACQ_DONE) && uxQueueMessagesWaiting(samples_queue)==0;
        if(count==sample_hz || (done && count)){
            if(transport_ok && !transmit(b,count,block++)){transport_ok=false;xEventGroupSetBits(session_events,STOP);}
            count=0;
        }
        if(done)break;
    }
    // Serialize only after ACQ_DONE and queue drain; bounded buffer lives in BSS.
    static char msg[12288];
    int n=snprintf(msg,sizeof(msg),"{\"status\":\"session_end\",\"sid\":\"%s\",\"attempted\":%"PRIu32",\"acquired\":%"PRIu32",\"queue_dropped\":%"PRIu32",\"sensor_errors\":%"PRIu32",\"not_ready\":%"PRIu32",\"missed_deadlines\":%"PRIu32",\"samples_sent\":%"PRIu32",\"packets_sent\":%"PRIu32",\"start_us\":%"PRId64",\"end_us\":%"PRId64",\"ready_retries\":%"PRIu32",\"not_ready_checks\":%"PRIu32",\"omitted_samples\":%"PRIu32",\"acquisition_revision\":%d,\"transport_ok\":%s,\"stopped\":%s,\"timing_diagnostics\":",sid,attempted,acquired,queue_dropped,sensor_errors,not_ready,missed_deadlines,samples_sent,packets_sent,start_us,end_us,ready_retries,not_ready_checks,attempted-acquired,CAPTURE_ACQUISITION_REVISION,transport_ok?"true":"false",(xEventGroupGetBits(session_events)&STOP)?"true":"false");
    size_t diagnostic_size=0;
    if(n>0 && (size_t)n<sizeof(msg))
        diagnostic_size=capture_diagnostics_json(msg+n,sizeof(msg)-(size_t)n,&timing_diagnostics);
    if(diagnostic_size && (size_t)n+diagnostic_size+3<=sizeof(msg)){
        memcpy(msg+n+diagnostic_size,"}\n",3);status(msg);
    }else error_msg("diagnostics_summary_too_large");
    xEventGroupSetBits(session_events,TX_DONE);vTaskDelete(NULL);
}
static bool unsigned_u32(const char *s,const char *key,uint32_t *value){
    char v[32],*end;if(!field(s,key,v,sizeof(v)) || v[0]=='-')return false;
    unsigned long long n=strtoull(v,&end,10);if(*end || n>0xFFFFFFFFULL)return false;
    *value=(uint32_t)n;return true;
}
static void send_model_info(const char *status_name,int64_t load_ms){
    const tic3_active_model_t *m=b2_store_active_model();
    tic3_memory_report_t mem;b2_store_memory_report(&mem);
    char msg[448];
    if(m){
        snprintf(msg,sizeof(msg),
            "{\"status\":\"%s\",\"loaded\":true,\"model\":\"%s\",\"model_id\":%d,"
            "\"flash_bytes\":%u,\"crc32\":\"0x%08"PRIx32"\",\"descriptor_ram_bytes\":%u,"
            "\"scratch_ram_bytes\":%u,\"input_window_bytes\":%u,\"total_runtime_ram_bytes\":%u,"
            "\"free_heap_bytes\":%"PRIu32",\"min_free_heap_bytes\":%"PRIu32",\"load_ms\":%"PRId64"}\n",
            status_name,tic3_model_name((int)m->header.model_id),(int)m->header.model_id,
            (unsigned)mem.flash_bytes,m->header.payload_crc32,(unsigned)mem.descriptor_ram_bytes,
            (unsigned)mem.scratch_ram_bytes,(unsigned)mem.input_window_bytes,(unsigned)mem.total_runtime_ram_bytes,
            (uint32_t)esp_get_free_heap_size(),(uint32_t)esp_get_minimum_free_heap_size(),load_ms);
    }else{
        snprintf(msg,sizeof(msg),
            "{\"status\":\"%s\",\"loaded\":false,\"model\":\"none\",\"model_id\":-1,"
            "\"flash_bytes\":0,\"crc32\":\"0x00000000\",\"slot_bytes\":%u,"
            "\"free_heap_bytes\":%"PRIu32",\"min_free_heap_bytes\":%"PRIu32"}\n",
            status_name,(unsigned)b2_store_slot_size(),
            (uint32_t)esp_get_free_heap_size(),(uint32_t)esp_get_minimum_free_heap_size());
    }
    status(msg);
}
static bool valid_sid_chars(const char *s){
    if(!s || !s[0])return false;
    for(size_t i=0;s[i];i++)if(!(isalnum((unsigned char)s[i])||s[i]=='_'||s[i]=='-'))return false;
    return true;
}
static bool handle_load_model(const char *json){
    if(active && (xEventGroupGetBits(session_events)&TX_DONE)){active=false;if(udp_sock>=0){close(udp_sock);udp_sock=-1;}}
    if(active || b2_infer_is_active()){error_msg("session_busy");return true;}
    char model_name[32];uint32_t bin_size=0,expected_crc=0;
    if(!field(json,"model",model_name,sizeof(model_name)) || !unsigned_u32(json,"size",&bin_size)){
        error_msg("invalid_load_config");return true;
    }
    bool has_crc=unsigned_u32(json,"crc32",&expected_crc);
    if(bin_size<TIC3_BIN_HEADER_SIZE || bin_size>b2_store_slot_size()){
        error_msg("model_too_large");return true;
    }
    int64_t t0=esp_timer_get_time();
    if(b2_store_begin_write(bin_size)!=ESP_OK){error_msg("flash_erase_failed");return true;}
    char ready_msg[160];
    snprintf(ready_msg,sizeof(ready_msg),"{\"status\":\"load_ready\",\"model\":\"%s\",\"size\":%"PRIu32"}\n",model_name,bin_size);
    status(ready_msg);

    static uint8_t rx_chunk[4096];
    uint32_t remaining=bin_size;
    int64_t last_rx=esp_timer_get_time();
    while(remaining>0){
        size_t want=remaining>sizeof(rx_chunk)?sizeof(rx_chunk):remaining;
        int r=recv(tcp_sock,rx_chunk,want,0);
        if(r>0){
            if(b2_store_write_chunk(rx_chunk,(size_t)r)!=ESP_OK){
                error_msg("flash_write_failed");return true;
            }
            remaining-=(uint32_t)r;
            last_rx=esp_timer_get_time();
            continue;
        }
        if(r==0){b2_store_abort();return false;}
        if(errno==EAGAIN || errno==EWOULDBLOCK){
            if((esp_timer_get_time()-last_rx)>15000000LL){
                b2_store_abort();error_msg("model_transfer_timeout");return true;
            }
            continue;
        }
        b2_store_abort();return false;
    }
    const char *reason=NULL;
    if(b2_store_commit(model_name,expected_crc,has_crc,&reason)!=ESP_OK){
        error_msg(reason?reason:"model_commit_failed");return true;
    }
    int64_t load_ms=(esp_timer_get_time()-t0)/1000;
    send_model_info("model_loaded",load_ms);
    return true;
}
static bool command(const char *json){
    char cmd[32],request_sid[64];
    if(!field(json,"cmd",cmd,sizeof(cmd))){error_msg("invalid_json");return true;}
    if(!strcmp(cmd,"ping")){status("{\"status\":\"pong\"}\n");return true;}
    if(!strcmp(cmd,"model_info")){send_model_info("model_info",0);return true;}
    if(!strcmp(cmd,"load_model")){return handle_load_model(json);}
    if(!strcmp(cmd,"start_infer")){
        if(active && (xEventGroupGetBits(session_events)&TX_DONE)){active=false;if(udp_sock>=0){close(udp_sock);udp_sock=-1;}}
        if(active || b2_infer_is_active()){error_msg("session_busy");return true;}
        if(!sensor_ok){error_msg("bmi270_not_ready");return true;}
        if(!field(json,"sid",request_sid,sizeof(request_sid)) || !valid_sid_chars(request_sid)){error_msg("invalid_sid");return true;}
        const char *reason=NULL;
        if(b2_infer_start(request_sid,status,&reason)!=ESP_OK){error_msg(reason?reason:"infer_start_failed");}
        return true;
    }
    if(!strcmp(cmd,"stop_infer")){
        if(b2_infer_is_active()){
            if(!field(json,"sid",request_sid,sizeof(request_sid)) || b2_infer_matches_sid(request_sid)){
                b2_infer_request_stop();
            }
        }
        return true;
    }
    if(!strcmp(cmd,"stop")){
        if(b2_infer_is_active()){
            if(!field(json,"sid",request_sid,sizeof(request_sid)) || b2_infer_matches_sid(request_sid)){
                b2_infer_request_stop();
            }
            return true;
        }
        if(active && field(json,"sid",request_sid,sizeof(request_sid)) && !strcmp(request_sid,sid)){
            xEventGroupSetBits(session_events,STOP);status("{\"status\":\"draining\"}\n");
        }
        return true;
    }
    if(strcmp(cmd,"start")){error_msg("unknown_command");return true;}
    // END has already been sent; allow immediate next segment without a 2s recv timeout.
    if(active && (xEventGroupGetBits(session_events)&TX_DONE)){active=false;if(udp_sock>=0){close(udp_sock);udp_sock=-1;}}
    if(active || b2_infer_is_active()){error_msg("session_busy");return true;}
    if(!sensor_ok){error_msg("bmi270_not_ready");return true;}
    int hz,range,n;char proto[8],mode[20];
    if(!field(json,"sid",request_sid,sizeof(request_sid)) || !request_sid[0] ||
       !integer(json,"odr",&hz,50,CAPTURE_MAX_HZ) || !(hz==50||hz==200) || !integer(json,"range",&range,2,16) || !(range==2||range==4||range==8||range==16) ||
       !integer(json,"samples",&n,1,720001) || !field(json,"protocol",proto,sizeof(proto)) || (strcmp(proto,"TCP")&&strcmp(proto,"UDP")) ||
       !field(json,"mode",mode,sizeof(mode)) || strcmp(mode,"parallel")){error_msg("invalid_config");return true;}
    if(!valid_sid_chars(request_sid)){error_msg("invalid_sid");return true;}
    if(capture_sensor_config(hz,range)!=ESP_OK){error_msg("sensor_config_failed");return true;}
    strcpy(sid,request_sid);strcpy(protocol,proto);range_g=range;target_samples=n;sample_hz=hz;
    if(!strcmp(protocol,"UDP")){
        udp_sock=socket(AF_INET,SOCK_DGRAM,IPPROTO_IP);
        if(udp_sock<0){error_msg("udp_socket_failed");return true;}
        memset(&udp_dest,0,sizeof(udp_dest));udp_dest.sin_family=AF_INET;udp_dest.sin_port=htons(PORT);inet_pton(AF_INET,SERVER,&udp_dest.sin_addr);
    }
    attempted=acquired=queue_dropped=sensor_errors=not_ready=missed_deadlines=packets_sent=samples_sent=0;
    ready_retries=not_ready_checks=0;
    capture_diagnostics_reset(&timing_diagnostics,(uint32_t)sample_hz);
    start_us=end_us=0;transport_ok=true;xQueueReset(samples_queue);xEventGroupClearBits(session_events,STOP|ACQ_DONE|TX_DONE);active=true;
    char ack[220];snprintf(ack,sizeof(ack),"{\"status\":\"started\",\"sid\":\"%s\",\"odr\":%d,\"range\":%d,\"protocol\":\"%s\"}\n",sid,sample_hz,range_g,protocol);status(ack);
    if(xTaskCreatePinnedToCore(consumer,"capture_tx",8192,NULL,5,NULL,1)!=pdPASS){active=false;error_msg("no_tx_memory");if(udp_sock>=0){close(udp_sock);udp_sock=-1;}return true;}
    if(xTaskCreatePinnedToCore(producer,"capture_sensor",4096,NULL,6,NULL,0)!=pdPASS){sensor_errors++;xEventGroupSetBits(session_events,STOP|ACQ_DONE);}
    return true;
}
static void wifi_event(void *arg,esp_event_base_t base,int32_t id,void *data){
    if(base==WIFI_EVENT && id==WIFI_EVENT_STA_START)esp_wifi_connect();
    else if(base==WIFI_EVENT && id==WIFI_EVENT_STA_DISCONNECTED){xEventGroupClearBits(wifi_events,CONNECTED);if(active)xEventGroupSetBits(session_events,STOP);if(b2_infer_is_active())b2_infer_request_stop();esp_wifi_connect();}
    else if(base==IP_EVENT && id==IP_EVENT_STA_GOT_IP)xEventGroupSetBits(wifi_events,CONNECTED);
}
void app_main(void){
    esp_err_t e=nvs_flash_init();
    if(e==ESP_ERR_NVS_NO_FREE_PAGES||e==ESP_ERR_NVS_NEW_VERSION_FOUND){ESP_ERROR_CHECK(nvs_flash_erase());e=nvs_flash_init();}ESP_ERROR_CHECK(e);
    sensor_ok=capture_sensor_init()==ESP_OK;ESP_LOGI("captura_v2","BMI270: %s; %d Hz; acquisition r%d (bounded retries; timing diagnostics v%d)",sensor_ok?"OK":"ERROR",CAPTURE_DEFAULT_HZ,CAPTURE_ACQUISITION_REVISION,CAPTURE_DIAGNOSTICS_VERSION);
    b2_store_init();
    samples_queue=xQueueCreate(CAPTURE_QUEUE_LENGTH,sizeof(capture_sample_t));tcp_lock=xSemaphoreCreateMutex();wifi_events=xEventGroupCreate();session_events=xEventGroupCreate();assert(samples_queue&&tcp_lock&&wifi_events&&session_events);
    ESP_ERROR_CHECK(esp_netif_init());ESP_ERROR_CHECK(esp_event_loop_create_default());esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg=WIFI_INIT_CONFIG_DEFAULT();ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT,ESP_EVENT_ANY_ID,wifi_event,NULL));ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT,IP_EVENT_STA_GOT_IP,wifi_event,NULL));
    wifi_config_t sta={.sta={.ssid="TIC3_RED",.password="raspi123"}};sta.sta.pmf_cfg.capable=true;
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA,&sta));ESP_ERROR_CHECK(esp_wifi_start());esp_wifi_set_ps(WIFI_PS_NONE);
    while(1){
        xEventGroupWaitBits(wifi_events,CONNECTED,pdFALSE,pdTRUE,portMAX_DELAY);tcp_sock=socket(AF_INET,SOCK_STREAM,IPPROTO_IP);
        if(tcp_sock<0){vTaskDelay(pdMS_TO_TICKS(2000));continue;}
        struct sockaddr_in dest={.sin_family=AF_INET,.sin_port=htons(PORT)};inet_pton(AF_INET,SERVER,&dest.sin_addr);
        struct timeval timeout={.tv_sec=2};setsockopt(tcp_sock,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));setsockopt(tcp_sock,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
        int one=1;setsockopt(tcp_sock,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one));
        if(connect(tcp_sock,(struct sockaddr*)&dest,sizeof(dest))!=0){close(tcp_sock);vTaskDelay(pdMS_TO_TICKS(2000));continue;}
        const tic3_active_model_t *am=b2_store_active_model();
        char hello[480];snprintf(hello,sizeof(hello),
            "{\"status\":\"ready\",\"version\":2,\"device\":\"esp32_bmi270\",\"source\":\"sensor_real\","
            "\"supported_rates\":[50,200],\"acquisition_revision\":%d,\"timing_diagnostics_version\":%d,"
            "\"sensor_ok\":%s,\"b2_supported\":true,\"model_slot_bytes\":%u,"
            "\"active_model\":\"%s\",\"active_model_id\":%d,\"active_model_bytes\":%u,"
            "\"active_model_crc32\":\"0x%08"PRIx32"\",\"free_heap_bytes\":%"PRIu32"}\n",
            CAPTURE_ACQUISITION_REVISION,CAPTURE_DIAGNOSTICS_VERSION,sensor_ok?"true":"false",
            (unsigned)b2_store_slot_size(),
            am?tic3_model_name((int)am->header.model_id):"none",
            am?(int)am->header.model_id:-1,
            am?(unsigned)am->header.total_size:0u,
            am?am->header.payload_crc32:0u,
            (uint32_t)esp_get_free_heap_size());
        status(hello);
        char line[512];int used=0;bool overflow=false;
        while(xEventGroupGetBits(wifi_events)&CONNECTED){
            if(active && (xEventGroupGetBits(session_events)&TX_DONE)){active=false;if(udp_sock>=0){close(udp_sock);udp_sock=-1;}}
            b2_infer_is_active();
            char buf[256];int n=recv(tcp_sock,buf,sizeof(buf),0);
            if(n==0 || (n<0 && errno!=EAGAIN && errno!=EWOULDBLOCK))break;
            bool conn_ok=true;
            for(int i=0;i<n && conn_ok;i++){
                if(buf[i]=='\n'){line[used]=0;if(!overflow&&used)conn_ok=command(line);else if(overflow)error_msg("line_too_long");used=0;overflow=false;}
                else if(used<(int)sizeof(line)-1)line[used++]=buf[i];else overflow=true;
            }
            if(!conn_ok)break;
        }
        if(active){xEventGroupSetBits(session_events,STOP);xEventGroupWaitBits(session_events,TX_DONE,pdFALSE,pdTRUE,portMAX_DELAY);active=false;}
        if(b2_infer_is_active()){b2_infer_stop_and_wait();}
        if(udp_sock>=0){close(udp_sock);udp_sock=-1;}close(tcp_sock);tcp_sock=-1;vTaskDelay(pdMS_TO_TICKS(1500));
    }
}
