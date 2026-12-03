"""Servidor de captura v2 e inferencia B1. Control TCP y datos TCP/UDP."""
from collections import deque
from datetime import datetime
import json, logging, queue, select, socket, struct, threading, time, uuid, zlib
from logging.handlers import RotatingFileHandler
from pathlib import Path
from sessions import G, ROOT, Segment
from capture_protocol import session_end_error, valid_block


class LiveStream:
    """Flujo en memoria a 200 Hz (±8 g) para inferencia en vivo B1, sin crear CSV en sensores/."""

    def __init__(self, protocol='UDP', fs_hz=200, range_g=8, target_samples=720000):
        self.lock = threading.RLock()
        self.sid = 'b1_' + datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:6]
        self.meta = dict(
            session_id=self.sid,
            fs_hz=int(fs_hz),
            range_g=int(range_g),
            protocol=protocol,
            target_samples=int(target_samples),
        )
        self.parts = set()
        self.seen_ids = set()
        self.plot_rows = deque(maxlen=max(400, int(fs_hz * 3)))
        self.pending = deque()
        self.received = 0

    def ingest(self, msg):
        rx_mono = time.monotonic()
        with self.lock:
            if msg.get('sid') != self.sid:
                return
            part = (msg['block'], msg['part'])
            if part in self.parts:
                return
            self.parts.add(part)
            for s in msg['samples']:
                sample_id = int(s[0])
                if sample_id in self.seen_ids:
                    continue
                self.seen_ids.add(sample_id)
                if len(self.seen_ids) > 4096:
                    cutoff = sample_id - 2048
                    self.seen_ids = {k for k in self.seen_ids if k >= cutoff}
                t_us = int(s[1])
                ax_g = float(s[2]) / G
                ay_g = float(s[3]) / G
                az_g = float(s[4]) / G
                self.plot_rows.append((t_us, ax_g, ay_g, az_g))
                self.pending.append((sample_id, t_us, ax_g, ay_g, az_g, rx_mono))
                self.received += 1

    def drain_samples(self):
        with self.lock:
            if not self.pending:
                return []
            items = list(self.pending)
            self.pending.clear()
            return items

    def plot_snapshot(self):
        with self.lock:
            return list(self.plot_rows), self.received


class CaptureServer:
    def __init__(self,port=8080,root=ROOT):
        self.port=port;self.root=Path(root);self.events=queue.Queue();self.commands=queue.Queue()
        self.current=None;self.last=None;self.live_stream=None;self.connected=False;self.ready=False;self.device=None;self.state='idle'
        self.pending_upload=None;self.esp_active_model=None;self.esp_infer_active=False;self.esp_infer_sid=None
        self._esp_plot_lock=threading.RLock();self._esp_plot_rows=deque(maxlen=150)
        self.running=False;self.client=None;self.peer=None;self.pending_end=None;self.last_rx=0;self.drain_started=None;self.start_sent=None
        logs=self.root.parent/'registros';logs.mkdir(parents=True,exist_ok=True)
        self.log=logging.getLogger(f'captura_{id(self)}');self.log.setLevel(logging.INFO);self.log.propagate=False
        h=RotatingFileHandler(logs/'captura.log',maxBytes=2_000_000,backupCount=3,encoding='utf8')
        h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));self.log.addHandler(h)
    def emit(self,kind,**data):
        self.events.put(dict(kind=kind,**data));self.log.info('%s %s',kind,json.dumps(data,ensure_ascii=False))
    def start(self):
        self.tcp=socket.socket();self.tcp.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        self.udp=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);self.udp.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        self.udp.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
        try:
            self.tcp.bind(('0.0.0.0',self.port));self.port=self.tcp.getsockname()[1];self.udp.bind(('0.0.0.0',self.port));self.tcp.listen(2)
            self.tcp.setblocking(False);self.udp.setblocking(False)
        except Exception:self.tcp.close();self.udp.close();raise
        self.running=True;self.thread=threading.Thread(target=self._loop,daemon=True,name='captura-red');self.thread.start();self.emit('listening',port=self.port)
    def request_start(self,cfg):self.commands.put(('start',dict(cfg)))
    def request_stop(self):self.commands.put(('stop',None))
    def request_start_stream(self,protocol='UDP',fs_hz=200,range_g=8,target_samples=720000):
        self.commands.put(('start_stream',dict(protocol=protocol,fs_hz=fs_hz,range_g=range_g,target_samples=target_samples)))
    def request_stop_stream(self):self.commands.put(('stop_stream',None))
    def request_model_info(self):self.commands.put(('model_info',None))
    def request_load_model(self,model_name,bin_path,expected_crc32=None):
        self.commands.put(('load_model',dict(model=model_name,path=str(bin_path),crc32=expected_crc32)))
    def request_start_esp_infer(self):self.commands.put(('start_infer',None))
    def request_stop_esp_infer(self):self.commands.put(('stop_infer',None))
    def drain_stream_samples(self):
        stream=self.live_stream
        return stream.drain_samples() if stream is not None else []
    def stream_plot_snapshot(self):
        stream=self.live_stream
        return stream.plot_snapshot() if stream is not None else ([],0)
    def esp_plot_snapshot(self):
        with self._esp_plot_lock:
            return list(self._esp_plot_rows)
    def close(self):
        if self.current:raise RuntimeError('Primero detener y esperar el vaciado.')
        if self.live_stream:self.live_stream=None
        self.running=False
        if hasattr(self,'thread'):self.thread.join(timeout=3)
        for h in self.log.handlers[:]:h.close();self.log.removeHandler(h)
    def _send(self,obj):
        if not self.client:raise ConnectionError('ESP32 desconectado.')
        self.client.sendall((json.dumps(obj,separators=(',',':'))+'\n').encode())
    def _finish(self,summary=None,reason='completed'):
        if not self.current:return
        seg=self.current;seg.finish(summary,reason);self.last=seg;self.current=None;self.state='idle'
        self.pending_end=None;self.drain_started=None;self.start_sent=None
        self.emit('finished',path=str(seg.path),metrics=seg.meta['metrics'],reason=reason)
    def _finish_stream(self,reason='completed'):
        if not self.live_stream:return
        received=self.live_stream.received
        self.live_stream=None;self.state='idle';self.pending_end=None;self.drain_started=None;self.start_sent=None
        self.emit('stream_finished',received=received,reason=reason)
    def _send_raw(self,data):
        if not self.client:raise ConnectionError('ESP32 desconectado.')
        prev_timeout=self.client.gettimeout()
        self.client.settimeout(15)
        try:
            view=memoryview(data);sent=0;total=len(data)
            while sent<total:
                chunk=view[sent:sent+16384]
                self.client.sendall(chunk)
                sent+=len(chunk)
        finally:
            try:self.client.settimeout(prev_timeout)
            except OSError:pass
    def _drop(self,reason):
        if self.current:self._finish(None,reason)
        if self.live_stream:self._finish_stream(reason)
        if self.pending_upload:
            info=self.pending_upload;self.pending_upload=None
            self.emit('model_load_failed',model=info['model'],reason=reason)
        if self.esp_infer_active or self.esp_infer_sid:
            sid=self.esp_infer_sid;self.esp_infer_active=False;self.esp_infer_sid=None
            with self._esp_plot_lock:self._esp_plot_rows.clear()
            self.emit('esp_infer_stopped',sid=sid,reason=reason)
        self.esp_active_model=None;self.state='idle';self.start_sent=None
        if self.client:
            try:self.client.close()
            except OSError:pass
        self.client=None;self.connected=self.ready=False;self.device=None;self.emit('disconnected',reason=reason)
    def _commands(self):
        while True:
            try:cmd,arg=self.commands.get_nowait()
            except queue.Empty:return
            created=None;created_stream=None
            try:
                if cmd=='start':
                    if not self.ready or self.current or self.live_stream or self.esp_infer_active or self.pending_upload:
                        raise RuntimeError('ESP32 v2 real no está listo o hay una sesión activa.')
                    capture_cfg=dict(arg,device_info=dict(self.device))
                    self.current=Segment(capture_cfg,self.device['source'],self.root);created=self.current;self.state='starting';self.start_sent=time.monotonic()
                    self._send(dict(cmd='start',sid=self.current.sid,odr=arg['fs_hz'],range=arg['range_g'],samples=arg['target_samples'],protocol=arg['protocol'],mode='parallel'))
                    self.emit('created',sid=self.current.sid,path=str(self.current.path))
                elif cmd=='start_stream':
                    if not self.ready or self.current or self.live_stream or self.esp_infer_active or self.pending_upload:
                        raise RuntimeError('ESP32 v2 real no está listo o hay una sesión activa.')
                    self.live_stream=LiveStream(arg['protocol'],arg['fs_hz'],arg['range_g'],arg['target_samples']);created_stream=self.live_stream
                    self.state='stream_starting';self.start_sent=time.monotonic()
                    self._send(dict(cmd='start',sid=self.live_stream.sid,odr=arg['fs_hz'],range=arg['range_g'],samples=arg['target_samples'],protocol=arg['protocol'],mode='parallel'))
                    self.emit('stream_created',sid=self.live_stream.sid,protocol=arg['protocol'])
                elif cmd=='model_info':
                    if not self.ready:raise RuntimeError('ESP32 no está listo.')
                    self._send(dict(cmd='model_info'))
                elif cmd=='load_model':
                    if not self.ready or self.current or self.live_stream or self.esp_infer_active or self.pending_upload:
                        raise RuntimeError('ESP32 no está listo o hay una operación activa.')
                    blob=Path(arg['path']).read_bytes()
                    if len(blob)<64 or blob[:4]!=b'T3M1':
                        raise ValueError('Archivo binario TIC3M1 inválido.')
                    total_size,hdr_crc=struct.unpack_from('<II',blob,16)
                    if total_size!=len(blob):
                        raise ValueError('Tamaño del binario inconsistente con la cabecera.')
                    calc_crc=zlib.crc32(blob[64:])&0xFFFFFFFF
                    if calc_crc!=hdr_crc:
                        raise ValueError('CRC32 local del binario inválido.')
                    expected_crc=arg.get('crc32')
                    if expected_crc is not None:
                        exp_val=int(expected_crc,16) if isinstance(expected_crc,str) else int(expected_crc)
                        if exp_val!=calc_crc:
                            raise ValueError('CRC32 del binario no coincide con el manifiesto.')
                    self.pending_upload=dict(model=arg['model'],data=blob,size=len(blob),crc32=calc_crc,phase='waiting_ready',started_at=time.monotonic())
                    self.state='uploading_model'
                    self._send(dict(cmd='load_model',model=arg['model'],size=len(blob),crc32=calc_crc))
                    self.emit('model_load_started',model=arg['model'],size=len(blob),crc32=f'0x{calc_crc:08x}')
                elif cmd=='start_infer':
                    if not self.ready or self.current or self.live_stream or self.esp_infer_active or self.pending_upload:
                        raise RuntimeError('ESP32 no está listo o hay una operación activa.')
                    sid='b2_'+datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:6]
                    self.esp_infer_sid=sid;self.state='esp_infer_starting';self.start_sent=time.monotonic()
                    self._send(dict(cmd='start_infer',sid=sid))
                    self.emit('esp_infer_requested',sid=sid)
                elif cmd=='stop_infer':
                    if self.esp_infer_active or self.esp_infer_sid:
                        self._send(dict(cmd='stop_infer',sid=self.esp_infer_sid or ''))
                elif cmd=='stop' and self.current and self.state!='draining':
                    self.state='draining';self.drain_started=time.monotonic();self.current.event('stop_requested')
                    self._send(dict(cmd='stop',sid=self.current.sid));self.emit('draining')
                elif cmd in ('stop','stop_stream') and self.live_stream and self.state!='stream_draining':
                    self.state='stream_draining';self.drain_started=time.monotonic()
                    self._send(dict(cmd='stop',sid=self.live_stream.sid));self.emit('stream_draining')
            except Exception as e:
                self.emit('error',message=str(e))
                if created is not None and self.current is created:self._finish(None,'start_failed')
                if created_stream is not None and self.live_stream is created_stream:self._finish_stream('start_failed')
                if cmd=='load_model' and self.pending_upload is not None:
                    model_n=self.pending_upload['model'];self.pending_upload=None;self.state='idle'
                    self.emit('model_load_failed',model=model_n,reason=str(e))
                if cmd=='start_infer' and not self.esp_infer_active:
                    self.esp_infer_sid=None;self.state='idle';self.start_sent=None
    def _message(self,msg,transport):
        if not isinstance(msg,dict):return
        status=msg.get('status')
        if status=='ready' and transport=='TCP':
            self.device=msg;self.ready=(msg.get('version')==2 and msg.get('device')=='esp32_bmi270' and msg.get('source')=='sensor_real' and msg.get('sensor_ok') is True)
            if msg.get('active_model') and msg.get('active_model')!='none':
                self.esp_active_model=dict(
                    loaded=True,model=msg.get('active_model'),model_id=msg.get('active_model_id',-1),
                    flash_bytes=msg.get('active_model_bytes',0),crc32=msg.get('active_model_crc32','0x00000000'),
                    free_heap_bytes=msg.get('free_heap_bytes',0),
                )
            else:
                self.esp_active_model=None
            self.emit('ready',ok=self.ready,device=msg);return
        if status=='load_ready' and transport=='TCP' and self.pending_upload:
            info=self.pending_upload
            try:
                self._send_raw(info['data'])
                info['phase']='waiting_confirm';info['sent_at']=time.monotonic()
                self.emit('model_upload_sent',model=info['model'],size=info['size'])
            except Exception as exc:
                self.pending_upload=None;self.state='idle'
                self.emit('model_load_failed',model=info['model'],reason=str(exc))
                self.emit('error',message=f'Fallo enviando binario al ESP32: {exc}')
            return
        if status in ('model_loaded','model_info') and transport=='TCP':
            if status=='model_loaded':
                self.pending_upload=None;self.state='idle'
            self.esp_active_model=dict(msg) if msg.get('loaded') else None
            self.emit(status,info=dict(msg));return
        if status=='infer_started' and transport=='TCP':
            self.esp_infer_active=True;self.esp_infer_sid=msg.get('sid',self.esp_infer_sid)
            with self._esp_plot_lock:self._esp_plot_rows.clear()
            self.state='esp_inferring';self.start_sent=None
            self.emit('esp_infer_started',info=dict(msg));return
        if status=='infer_plot' and transport=='TCP':
            samples=msg.get('samples')
            if isinstance(samples,list):
                with self._esp_plot_lock:
                    for item in samples:
                        if isinstance(item,list) and len(item)==4:
                            self._esp_plot_rows.append((int(item[0]),float(item[1]),float(item[2]),float(item[3])))
            return
        if status=='infer_result' and transport=='TCP':
            payload=dict(msg);payload['rx_mono']=time.monotonic()
            self.emit('esp_infer_result',result=payload);return
        if status=='infer_reset' and transport=='TCP':
            self.emit('esp_infer_reset',info=dict(msg));return
        if status=='infer_stopped' and transport=='TCP':
            self.esp_infer_active=False;self.esp_infer_sid=None;self.state='idle';self.start_sent=None
            self.emit('esp_infer_stopped',info=dict(msg));return
        if status=='error':
            reason=str(msg.get('reason'))
            self.emit('error',message='ESP32: '+reason)
            if self.current and self.state=='starting':self._finish(None,'device_rejected')
            if self.live_stream and self.state=='stream_starting':self._finish_stream('device_rejected')
            if self.pending_upload:
                model_n=self.pending_upload['model'];self.pending_upload=None;self.state='idle'
                self.emit('model_load_failed',model=model_n,reason=reason)
            if self.state=='esp_infer_starting':
                self.esp_infer_sid=None;self.esp_infer_active=False;self.state='idle';self.start_sent=None
            return
        if self.live_stream:
            live=self.live_stream
            if status=='started' and transport=='TCP' and msg.get('sid')==live.sid:
                if msg.get('odr')!=live.meta['fs_hz'] or msg.get('range')!=live.meta['range_g'] or msg.get('protocol')!=live.meta['protocol']:
                    self._send(dict(cmd='stop',sid=live.sid));self._finish_stream('configuration_mismatch');return
                if self.state!='stream_draining':self.state='streaming'
                self.start_sent=None;self.emit('stream_started',sid=live.sid,protocol=live.meta['protocol']);return
            if status=='session_end' and transport=='TCP' and msg.get('sid')==live.sid:
                self._finish_stream('manual_stop' if msg.get('stopped') else 'target_reached');return
            if not valid_block(msg,live.meta,transport):return
            live.ingest(msg);self.last_rx=time.monotonic();return
        seg=self.current
        if not seg:return
        if status=='started' and transport=='TCP' and msg.get('sid')==seg.sid:
            if msg.get('odr')!=seg.meta['fs_hz'] or msg.get('range')!=seg.meta['range_g'] or msg.get('protocol')!=seg.meta['protocol']:
                self._send(dict(cmd='stop',sid=seg.sid));self._finish(None,'configuration_mismatch');return
            if self.state!='draining':self.state='recording'
            self.start_sent=None;seg.event('started',msg);self.emit('started',sid=seg.sid);return
        if status=='session_end' and transport=='TCP' and msg.get('sid')==seg.sid:
            error=session_end_error(msg,seg.meta)
            if error:self.emit('error',message=error);return
            seg.event('device_end',msg);self.state='draining';self.pending_end=(msg,time.monotonic());self.emit('draining');return
        if not valid_block(msg,seg.meta,transport):return
        seg.ingest(msg,time.monotonic_ns());self.last_rx=time.monotonic()
    def _loop(self):
        rx=b''
        try:
            while self.running:
                self._commands();readable,_,_=select.select([self.tcp,self.udp]+([self.client] if self.client else []),[],[],.05)
                for sock in readable:
                    if sock is self.tcp:
                        cli,addr=self.tcp.accept()
                        if self.client:cli.close();continue
                        cli.settimeout(2);cli.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);cli.setsockopt(socket.SOL_SOCKET,socket.SO_KEEPALIVE,1)
                        for name,value in [('TCP_KEEPIDLE',5),('TCP_KEEPINTVL',2),('TCP_KEEPCNT',3)]:
                            if hasattr(socket,name):cli.setsockopt(socket.IPPROTO_TCP,getattr(socket,name),value)
                        self.client=cli;self.peer=addr[0];self.connected=True;rx=b'';self.emit('connected',ip=self.peer)
                    elif sock is self.udp:
                        data,addr=self.udp.recvfrom(65535)
                        if addr[0]!=self.peer:continue
                        try:self._message(json.loads(data),'UDP')
                        except (ValueError,TypeError,KeyError,OverflowError) as e:self.emit('invalid_packet',message=str(e))
                    else:
                        try:data=sock.recv(65536)
                        except OSError:data=b''
                        if not data:self._drop('connection_lost');rx=b'';continue
                        rx+=data
                        while b'\n' in rx:
                            line,rx=rx.split(b'\n',1)
                            try:self._message(json.loads(line),'TCP')
                            except (ValueError,TypeError,KeyError,OverflowError) as e:self.emit('invalid_packet',message=str(e))
                        if len(rx)>65536:self._drop('oversized_message');rx=b''
                now=time.monotonic()
                if self.pending_end:
                    msg,when=self.pending_end
                    if self.current.meta['protocol']=='TCP' or ((now-when>=1.2 and now-self.last_rx>=.6) or now-when>=4):self._finish(msg,'manual_stop' if msg.get('stopped') else 'target_reached')
                elif self.pending_upload and now-self.pending_upload['started_at']>25:
                    model_n=self.pending_upload['model'];self.pending_upload=None;self.state='idle'
                    self.emit('model_load_failed',model=model_n,reason='upload_timeout')
                    self.emit('error',message='Tiempo agotado esperando confirmación de carga en ESP32.')
                elif self.start_sent and now-self.start_sent>8:
                    if self.current:
                        self._send(dict(cmd='stop',sid=self.current.sid));self.start_sent=None;self.state='draining';self.drain_started=now
                        self.emit('error',message='No llegó confirmación de inicio; deteniendo.')
                    elif self.live_stream:
                        self._send(dict(cmd='stop',sid=self.live_stream.sid));self.start_sent=None;self.state='stream_draining';self.drain_started=now
                        self.emit('error',message='No llegó confirmación de inicio de inferencia B1; deteniendo.')
                    elif self.state=='esp_infer_starting':
                        self.esp_infer_sid=None;self.esp_infer_active=False;self.state='idle';self.start_sent=None
                        self.emit('error',message='No llegó confirmación de inicio de inferencia en ESP32.')
                elif self.drain_started and now-self.drain_started>30:self._drop('drain_timeout_unconfirmed')
        except Exception as e:self.log.exception('network_failure');self.emit('error',message=str(e));self._drop('network_failure')
        finally:
            if self.current:self._finish(None,'server_closed')
            if self.live_stream:self._finish_stream('server_closed')
            if self.client:self.client.close()
            self.tcp.close();self.udp.close()
