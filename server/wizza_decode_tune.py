"""RTX Focus decode calibration. Synthetic workloads only. Never modify user requests."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import threading
import time


def _arg(args, name):
    return args[args.index(name) + 1] if name in args else None


def variant(cfg, name):
    """Keep the math and expert routing fixed. Only tune dispatch and waits."""
    plan = copy.deepcopy(cfg)
    args, env = plan['args'], plan['env']
    if name in ('pool', 'fine'):
        workers = int(_arg(args, '--pool-workers') or 0)
        per_worker = 2 if name == 'pool' else 4
        args.extend(['--pool-tasks', str(min(4096, per_worker * (workers + 1)))])
    if name == 'cache':
        # Prefetch hints only. No change to L2 allocation, expert ownership or VRAM.
        env['WIZZA_L2_PF_MIB'] = '24'
    return plan


# The short, fixed sample measures throughput on equivalent generated prefixes.
# It never sets a generation limit in the returned config or any user request.
_SAMPLE = 320
_PROBES = (
    'Write a Python implementation of a thread-safe queue with delayed retries, timeouts, and unit tests.',
    'Explain the pros and cons of replacing a central train station with two smaller ones. Give a detailed plan.',
    'Return an array of 120 JSON objects with fields id, region, online, and uptime. Start at id 1.',
)


def measure(cfg, tokenizer, path, seed, deadline):
    from wizza_engine import WizzaEngineBridge
    engine = WizzaEngineBridge(cfg, path)
    engine.bind_code_rows(tokenizer)
    rows = []
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('calibration time budget reached')
    # Only the short-lived probe owns this process, never a serving engine.
    def expire():
        child = engine.proc
        if child is not None and child.poll() is None:
            child.terminate()

    watchdog = threading.Timer(remaining, expire)
    watchdog.daemon = True
    watchdog.start()
    try:
        engine.start(ready_timeout_s=remaining)
        for i, text in enumerate(('What is one plus one? Give one digit.', *_PROBES)):
            ids = tokenizer.render_chat_prompt([dict(role='user', content=text)],
                                               reasoning_effort='high', enable_thinking=True)[1]
            sample = dict(temperature=0 if i == 3 else .6, seed=seed, top_p=.95, top_k=20)
            tokens = list(engine.generate(ids, _SAMPLE if i else 24, sample, thinking_on=True))
            if not i:
                continue
            info = engine.last_done
            ms = float(info.get('decode_ms') or 0)
            if len(tokens) != _SAMPLE or info.get('reused') or not math.isfinite(ms) or ms <= 0:
                raise RuntimeError('incomplete or cached synthetic sample')
            digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
            rows.append(dict(ms=round(ms, 3), digest=digest))
    finally:
        watchdog.cancel()
        watchdog.join()
        engine.stop()
    return rows


def _paired(reference, trial):
    if len(reference) != len(_PROBES) or len(trial) != len(reference):
        return False
    for a, b in zip(reference, trial):
        if (not isinstance(a['digest'], str) or len(a['digest']) != 64 or a['digest'] != b['digest']
                or not all(type(r['ms']) in (int, float) and 0 < r['ms'] < 1e6 for r in (a, b))):
            return False
    return True


def cost(rows):
    return sum(r['ms'] for r in rows)


def choose(trials, names):
    """Compare identical tokens on both seeds, rejecting single-workload wins."""
    accepted = {}
    for name in names:
        if name == 'stock' or len(trials) != 2 or not all('stock' in p for p in trials):
            continue
        ratios = []
        for pair in trials:
            a, b = pair['stock'], pair.get(name, [])
            if not _paired(a, b):
                break
            ratios.append(cost(b) / cost(a))
        if len(ratios) != 2 or max(ratios) >= 1 or statistics.mean(ratios) > .98:
            continue
        per_task = [sum(pair[name][i]['ms'] for pair in trials) /
                    sum(pair['stock'][i]['ms'] for pair in trials) for i in range(len(_PROBES))]
        if max(per_task) <= 1.04 and statistics.median(per_task) < 1:
            accepted[name] = statistics.mean(ratios)
    return min(accepted, key=accepted.get, default='stock')


def calibrate(names, run):
    first = {name: run(name, 42) for name in ['stock', *names]}
    eligible = [name for name in names if _paired(first['stock'], first[name])
                and cost(first[name]) < cost(first['stock'])]
    if not eligible:
        return [first, {}]
    winner = min(eligible, key=lambda name: cost(first[name]))
    return [first, {name: run(name, 73) for name in (winner, 'stock')}]


def _options(cfg, raw, report):
    hw = report.hardware
    gpu = hw.device(report.primary_gpu_index)
    env, args = cfg.get("env", {}), cfg.get("args", [])
    mode = os.getenv("WIZZA_ADAPTIVE_DECODE", env.get("WIZZA_ADAPTIVE_DECODE", "auto"))
    if (mode not in ("auto", "1") or (mode == "auto" and not raw.get("_auto_ada"))
            or os.getenv("WIZZA_CALIBRATION", env.get("WIZZA_CALIBRATION")) == "0" or not report.enabled
            or report.preset_kind != "focus" or report.calibration != "hardware plan"
            or not gpu or "RTX" not in gpu.name.upper() or gpu.cc < 75 or gpu.is_uma
            or report.multi_gpu_indices or len(hw.gpus) != 1
            or gpu.vram_free_mib < max(4096, .65 * gpu.vram_total_mib)
            or not Path(cfg.get("exe", "")).stem.startswith("wizza-engine")
            or _arg(args, "--draft") != "dflash2" or "--native" not in args
            or "--pack" not in args or "--draft-model" not in args
            or os.getenv("WIZZA_RTX_MODE", env.get("WIZZA_RTX_MODE", "auto")) != "auto"
            or any(k in os.environ or k in env for k in ("WIZZA_DETERMINISTIC", "WIZZA_POOL_CORES",
                   "WIZZA_HOST_CORE", "WIZZA_POOL_WORKERS"))
            or set(args).intersection(("--pool-tasks", "--pool-cores", "--pool-affinity",
                                       "--deterministic", "--no-host-worker"))
            or set(raw.get("args", ())).intersection(("--pool-workers", "--host-core"))):
        return []
    if not report.pool_workers or int(report.pool_workers) < 2:
        return []
    # Keep architecture-specific exclusions from the hardware plan. In
    # particular, never switch L2 prefetch back on for Ampere or Blackwell.
    if (env.get('WIZZA_L2_PF') == '1'
            and not any(k in os.environ or k in env for k in ('WIZZA_L2_PF_MIB', 'WIZZA_L2_PF_BLOCKS'))
            and 'WIZZA_L2_PF' not in os.environ):
        return ['pool', 'cache', 'fine']
    return ['pool', 'fine']


def _cache_path(cfg, report, root, names):
    from wizza_calibration import cache_file
    gpu = report.hardware.device(report.primary_gpu_index)
    key = cache_file(cfg, report.hardware, gpu, root).stem
    pack = root / _arg(cfg['args'], '--pack')
    paths = [pack / 'native_experts.txt', pack / 'index.txt', pack / 'dense.bin',
             root / cfg['tokenizer'] / 'tokenizer.json']
    stamps = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    flags = {k: v for k, v in os.environ.items() if k.startswith('WIZZA_')
             and k not in cfg['env'] and k not in ('WIZZA_COLOR', 'WIZZA_ADAPTIVE_DECODE', 'WIZZA_DIR', 'WIZZA_PY')}
    ident = [key, names, stamps, dict(sorted(flags.items())), report.hardware.l3_cores, report.hardware.is_hybrid_intel,
             hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    return root / 'cache' / 'autotune' / ('decode-' + hashlib.sha256(json.dumps(ident).encode()).hexdigest()[:24] + '.json')


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_text(json.dumps(record, allow_nan=False, indent=2), encoding="utf8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _winner(record, path, names):
    if not isinstance(record, dict) or record.get("key") != path.stem:
        raise ValueError("invalid device key")
    trials = record['trials']
    if (not isinstance(trials, list) or len(trials) != 2 or not all(isinstance(t, dict) for t in trials)
            or set(trials[0]) != {'stock', *names}):
        raise ValueError("invalid calibration structure")
    if record.get('load_failed'):
        return 'stock'
    return choose(trials, names)


def record_load_failure(cfg, report):
    """Suppress reapplication of a profile that failed to start on this device."""
    report.changes[:] = [x for x in report.changes if not x.startswith("RTX adaptive decode")]
    report.changes.append("RTX adaptive decode · stock (startup fallback)")
    try:
        path = Path(cfg['_decode_cache'])
        record = json.loads(path.read_bytes())
        record['load_failed'] = True
        _write(path, record)
    except (OSError, KeyError, ValueError, TypeError):
        report.warnings.append("Unable to persist decode fallback.")


def tune(cfg, raw, report, root, emit):
    """Called only by the serving entry point, never during discovery or plan preview."""
    try:
        names = _options(cfg, raw, report)
        if not names:
            return cfg
        path = _cache_path(cfg, report, root, names)
        if path.is_file():
            if path.stat().st_size > 32768:
                raise ValueError('oversized calibration')
            record = json.loads(path.read_bytes())
            winner = _winner(record, path, names)
            origin = 'cached'
        else:
            from wizza_tokenizer import WizzaTokenizer
            deadline = time.monotonic() + 180
            tok = WizzaTokenizer(root / cfg['tokenizer'])
            emit("RTX decode calibration · first launch · testing synthetic prompts")
            with tempfile.TemporaryDirectory(prefix='wizza-decode-') as work:
                def run(name, seed):
                    emit(f"RTX decode trial · {name} · seed {seed}")
                    rows = measure(variant(cfg, name), tok, Path(work) / f'{name}-{seed}.log', seed, deadline)
                    emit(f"RTX decode · {name} · {1000 * _SAMPLE * len(rows) / cost(rows):.1f} tok/s")
                    return rows
                trials = calibrate(names, run)
            record = dict(key=path.stem, trials=trials)
            winner = _winner(record, path, names)
            _write(path, record)
            origin = 'measured'
        report.changes.append(f"RTX adaptive decode · {winner} ({origin})")
        emit(report.changes[-1])
        if winner == 'stock':
            return cfg
        selected = variant(cfg, winner)
        selected['_decode_cache'] = str(path)
        return selected
    except Exception as exc:
        report.warnings.append(f"RTX decode calibration skipped ({exc}). Keeping hardware plan.")
        emit(report.warnings[-1])
        return cfg
