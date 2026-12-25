"""Desktop supervisor. Only a child server gets an owner pipe."""
import json, sys, os, threading, socket, subprocess, queue, traceback
from pathlib import Path
from http.client import HTTPConnection

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'server'), str(root/'tools')]
output = sys.stdout
sys.stdout = sys.stderr
import wizza_launcher as L

log = root / 'logs' / 'desktop-engine.log'
log.parent.mkdir(exist_ok=True)
inbox = queue.Queue()

def listen():
    for line in sys.stdin:
        try:
            msg = json.loads(line)
            if isinstance(msg, dict):
                inbox.put(msg)
        except ValueError:
            pass
    inbox.put(None)

def health():
    try:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind(('127.0.0.1',8090))
            return 'offline', ''
    except OSError:
        pass
    c = HTTPConnection('127.0.0.1', 8090, timeout=1)
    try:
        c.request('GET', '/health')
        r = c.getresponse()
        h = json.loads(r.read(65536))
        if r.status == 200 and isinstance(h, dict) and h.get('service') == 'wizza':
            return ('online' if h.get('loaded') else 'loading'), h.get('model', '')
    except Exception:
        pass
    finally:
        c.close()
    return 'busy', ''

def context_choices(m):
    sizes = (8, 16, 32, 64, 128, 256)
    if ((m.backend == 'hypercore' and L._qwen(m)) or m.arch == 'nemochonk'
            or (m.arch == 'muse-glimmer' and not m.expert_count)):
        sizes += (512, 1024)
    return [n * 1024 for n in sizes if n * 1024 <= m.context_length]


def launch(m, mode, context_cap=None):
    if context_cap is not None and (type(context_cap) is not int or context_cap not in context_choices(m)):
        raise ValueError("Unsupported context length for this model.")
    cfg = L._prepare(m, mode)
    if health()[0] != 'offline':
        raise RuntimeError('Port 8090 changed while preparing the model. Please retry.')
    cmd = [sys.executable, '-B','-u','-X','utf8', str(root/'server/wizza_server.py'),
           '--config', str(cfg), '--host','127.0.0.1','--port','8090','--owner-fd','0']
    if context_cap is not None:
        cmd.extend(['--context-cap', str(context_cap)])
    with log.open('wb') as f:
        return subprocess.Popen(cmd, cwd=root, stdin=subprocess.PIPE, stdout=f,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                                env=dict(os.environ, WIZZA_COLOR='0', PYTHONUTF8='1'))

def main():
    threading.Thread(target=listen, daemon=True).start()
    child = selected = None
    models = []
    hardware = {}
    mode, error, previous = 'focus', '', ''
    pending, stopping = None, False
    try:
        while True:
            try:
                msg = inbox.get(timeout=1.5)
            except queue.Empty:
                msg = {}
            if msg is None:
                break
            action = msg.get('action')
            if child and child.poll() is not None:
                if not stopping:
                    error = 'Engine exited. Check logs/desktop-engine.log.'
                child.stdin.close()
                child, stopping = None, False
            if not action and not models and not child:
                continue
            status, live = health()
            if status == 'busy' and not child:
                error = 'Port 8090 is busy. Close the other service to start Wizza.'
            elif status != 'busy' and error.startswith('Port 8090 is busy'):
                error = ''
            try:
                if action in ('init','scan'):
                    previous = ''
                    models = L._library()
                    try:
                        hw = L.probe_hardware(root)
                        gpu = hw.primary_gpu
                        hardware = dict(cpu_brand=hw.cpu_brand, logical_cores=hw.logical_cores,
                                        physical_cores=hw.physical_cores, ram_total_gib=hw.ram_total_gib,
                                        gpu_name=gpu.name if gpu else '', vram_total_gib=gpu.vram_total_gib if gpu else 0)
                    except Exception as exc:
                        print('Hardware unavailable:', exc, file=sys.stderr)
                    if selected not in models and not child:
                        selected, mode, _ = L._restore(models)
                        if selected and selected not in models:
                            models.append(selected)
                        selected = selected or next(iter(models), None)
                if action in ('select','start'):
                    if child or status != 'offline':
                        raise RuntimeError('Stop the current engine before selecting another model.')
                    i = msg.get('index')
                    if not isinstance(i,int) or not 0 <= i < len(models) or models[i].key != msg.get('key'):
                        raise ValueError('Refresh the model library and select a model.')
                    selected = models[i]
                    mode = msg.get('mode','focus') if L._has_modes(selected) else 'focus'
                    if mode not in L.MODES:
                        raise ValueError('Unknown mode')
                    error = ''
                    if action == 'start':
                        pending = (selected, mode, msg.get('contextCap'))
                if action == 'stop' and child and not stopping:
                    child.stdin.close()
                    stopping = True
                if pending:
                    child = launch(*pending)
                    status = 'loading'
            except Exception as exc:
                traceback.print_exc()
                error = str(exc)[:300]
            finally:
                pending = None
            if child and status != 'online':
                status = 'loading'
            if stopping:
                status = 'stopping'
            rows = [dict(key=m.key, label=L._label(m), file=m.primary_gguf.name,
                         size=round(m.total_gib,1), backend=m.backend, modes=L._has_modes(m),
                         contexts=context_choices(m), ident=L._identity(m,mode)) for m in models]
            index = models.index(selected) if selected in models else -1
            if live and not child:
                index = next((i for i,r in enumerate(rows) if r['ident']==live),-1)
            state = json.dumps(dict(status=status, hardware=hardware, owned=bool(child), live=live,
                                    index=index,mode=mode,models=rows,error=error))
            if previous != state or action:
                print(state,file=output,flush=True)
                previous = state
    finally:
        if child:
            child.stdin.close()
            child.wait()

if __name__=='__main__':
    main()
