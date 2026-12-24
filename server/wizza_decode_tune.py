"""RTX Focus decode calibration. Synthetic workloads only. Never modify user requests."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import re
from types import SimpleNamespace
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
    if name == 'locality':
        n = args.index('--pool-workers') + 1
        args[n] = str(max(1, int(args[n]) - 1))
        args[args.index('--host-core') + 1] = 'first'
    if name == 'confidence':
        # Isolate the proposal threshold from the cost policy in this arm.
        n = args.index('--draft-conf') + 1
        args[n] = '0.20' if float(args[n]) > .25 else '0.32'
    if name == 'verify':
        # Use the native online cost learner, including phase-specific DFlash2
        # confidence feedback. Never reuse the reference machine's timings.
        for key in ('WIZZA_SPEC_FIXED', 'WIZZA_SPEC_FIXED_TABLE'):
            env.pop(key, None)
        env['WIZZA_DF2_PHASE'] = '1'
        env['WIZZA_DF2_ADAPTIVE'] = '1'
    if name == 'iq-prefetch':
        # CPU IQ rows only. The prefetch distance is in bytes, not tokens.
        env['WIZZA_IQ_PREFETCH'] = '4096'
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


def kernel_status(log):
    match = re.search(r'prompt kernels: .*?run (\d+) of (\d+) layers on the fused kernels', log)
    slots = re.search(r'expert cache (\d+) slots,', log)
    timing = re.findall(r'windows, avg T [\d.]+, .*?\+ verify ([\d.]+) .*?\+ draft ([\d.]+)', log)
    return dict(fused=list(map(int, match.groups())) if match else None,
                slots=int(slots[1]) if slots else None,
                kdown='Q4_K and Q5_K down ready' in log,
                verify_draft_ms=[list(map(float, pair)) for pair in timing[-len(_PROBES):]])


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
            prefill = float(info.get('prompt_ms') or 0)
            if not math.isfinite(prefill) or prefill <= 0:
                raise RuntimeError('missing prefill measurement')
            rows.append(dict(ms=round(ms, 3), digest=digest, prefill_ms=prefill))
    finally:
        watchdog.cancel()
        watchdog.join()
        engine.stop()
    rows[0]['native'] = kernel_status(path.read_text('utf8', errors='replace'))
    return rows


def _paired(reference, trial):
    if len(reference) != len(_PROBES) or len(trial) != len(reference):
        return False
    base = reference[0].get('native', {}).get('fused')
    actual = trial[0].get('native', {}).get('fused')
    if base and (not actual or actual[1] != base[1] or actual[0] < base[0]):
        return False
    for key in ('slots', 'kdown'):
        initial = reference[0].get('native', {}).get(key)
        if initial is not None and initial != trial[0].get('native', {}).get(key):
            return False
    for a, b in zip(reference, trial):
        if ('prefill_ms' in a or 'prefill_ms' in b) and not all(
                type(r.get('prefill_ms')) in (int, float) and 0 < r['prefill_ms'] < 1e6 for r in (a, b)):
            return False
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
        # Count prompt time too, so a faster decode cannot hide a slower job.
        if any(sum(row['ms'] + (row.get('prefill_ms') or 0) for row in pair[name]) >
               sum(row['ms'] + (row.get('prefill_ms') or 0) for row in pair['stock'])
               for pair in trials):
            continue
        if max(per_task) <= 1.0 and statistics.median(per_task) < 1:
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
            or not gpu or gpu.cc not in (75, 86, 89, 120) or gpu.is_uma
            or report.multi_gpu_indices or len(hw.gpus) != 1
            or gpu.vram_free_mib < max(3072, .65 * gpu.vram_total_mib)
            or not Path(cfg.get("exe", "")).stem.startswith("wizza-engine")
            or _arg(args, "--draft") != "dflash2" or "--native" not in args
            or "--pack" not in args or "--draft-model" not in args
            or os.getenv("WIZZA_RTX_MODE", env.get("WIZZA_RTX_MODE", "auto")) != "auto"
            or any(k in os.environ or k in env for k in ("WIZZA_DETERMINISTIC", "WIZZA_POOL_CORES",
                   "WIZZA_HOST_CORE", "WIZZA_POOL_WORKERS"))
            or set(args).intersection(("--pool-tasks", "--pool-cores",
                                       "--deterministic", "--no-host-worker"))
            or set(raw.get("args", ())).intersection(("--pool-workers", "--host-core", "--pool-affinity"))):
        return []
    if not report.pool_workers or int(report.pool_workers) < 2 or not _arg(args, "--pool-workers"):
        return []
    # Keep architecture-specific exclusions from the hardware plan. In
    # particular, never switch L2 prefetch back on for Ampere or Blackwell.
    if (env.get('WIZZA_L2_PF') == '1'
            and not any(k in os.environ or k in env for k in ('WIZZA_L2_PF_MIB', 'WIZZA_L2_PF_BLOCKS'))
            and 'WIZZA_L2_PF' not in os.environ):
        names = ['pool', 'cache', 'fine']
    else:
        names = ['pool', 'fine']
    # Compare with the resolved stock configuration. Changing the raw plan
    # would change cache residency and CPU placement before the trial.
    if ('IQ4_XS' in Path(str(_arg(args, '--native'))).name.upper()
            and 'WIZZA_IQ_PREFETCH' not in os.environ and 'WIZZA_IQ_PREFETCH' not in env
            and 'WIZZA_IQ_PREFETCH' not in raw.get('env', {})):
        names.insert(0, 'iq-prefetch')
    if (os.getenv("WIZZA_ADA_SCHEDULE", env.get("WIZZA_ADA_SCHEDULE")) == "0"
            or "--draft-costs" in args or any(k in os.environ or k in raw.get("env", {}) for k in
               ("WIZZA_DF2_PHASE", "WIZZA_DF2_ADAPTIVE", "WIZZA_SPEC_FIXED", "WIZZA_SPEC_FIXED_TABLE"))):
        return names
    if (_arg(args, "--host-core") == "last" and "--pool-affinity" not in args
            and 2 < report.pool_workers <= hw.l3_cores and not hw.is_hybrid_intel):
        names.append('locality')
    widths = {"4", "5", "6", "7", "8"}
    if (_arg(args, "--draft-conf") in ("0.32", "0.20") and _arg(args, "--spec") in widths
            and _arg(args, "--draft-cap") in widths and
            _arg(raw.get("args", []), "--draft-conf") in (None, "0.32")):
        names.extend(['confidence', 'verify'])
    return names


def previous_measurement(cfg, hw, gpu, root):
    """Import only a local 2.5.7 stock measurement matching model, binary and hardware."""
    if not cfg.get('env', {}).get('WIZZA_SPEC_FIXED_TABLE'):
        return False
    try:
        report = SimpleNamespace(hardware=hw, primary_gpu_index=gpu.index)
        names = ['pool', 'cache', 'fine']
        path = _cache_path(cfg, report, root, names, legacy=True)
        if not path.is_file() or path.stat().st_size > 32768:
            return False
        record = json.loads(path.read_bytes())
        stock = record['trials'][0]['stock']
        return (not record.get('load_failed') and _paired(stock, stock)
                and _winner(record, path, names) == 'stock')
    except (OSError, AttributeError, ValueError, KeyError, IndexError, TypeError):
        return False


def _cache_path(cfg, report, root, names, legacy=False):
    if __package__:
        from .wizza_calibration import cache_file
    else:
        from wizza_calibration import cache_file
    gpu = report.hardware.device(report.primary_gpu_index)
    identity = cfg
    if legacy and 'WIZZA_IQ_PREFETCH' in cfg['env']:
        identity = dict(cfg, env={k: v for k, v in cfg['env'].items() if k != 'WIZZA_IQ_PREFETCH'})
    key = cache_file(identity, report.hardware, gpu, root).stem
    pack = root / _arg(cfg['args'], '--pack')
    paths = [pack / 'native_experts.txt', pack / 'index.txt', pack / 'dense.bin',
             root / cfg['tokenizer'] / 'tokenizer.json']
    stamps = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    flags = {k: v for k, v in os.environ.items() if k.startswith('WIZZA_')
             and k not in cfg['env'] and k not in ('WIZZA_COLOR', 'WIZZA_ADAPTIVE_DECODE', 'WIZZA_DIR', 'WIZZA_PY')}
    # CPU prefetch changes load timing only. Do not discard the previously
    # validated launch geometry when varying this hint. The active decode
    # cache below still keys on the actual hint so trials cannot be reused.
    if legacy:
        flags.pop('WIZZA_IQ_PREFETCH', None)
    ident = [key, names, stamps, dict(sorted(flags.items())), report.hardware.l3_cores, report.hardware.is_hybrid_intel,
             ("76fdff98c914bd6b6a0752d05ee9aee093cb6e550f68a9e9b0cd42788c2d1487" if legacy
              else hashlib.sha256(Path(__file__).read_bytes()).hexdigest())]
    if not legacy:
        ident.append(gpu.vram_free_mib // 1024)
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
    if '_stock_pool' in cfg:
        report.pool_workers = cfg['_stock_pool']
    report.changes[:] = [x for x in report.changes if not x.startswith(("RTX adaptive decode", "Native probe ·"))]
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
            deadline = time.monotonic() + 240
            tok = WizzaTokenizer(root / cfg['tokenizer'])
            probe_times = []
            emit("RTX decode calibration · first launch · testing synthetic prompts")
            with tempfile.TemporaryDirectory(prefix='wizza-decode-') as work:
                def run(name, seed):
                    started = time.monotonic()
                    # On constrained cards reserve time for the reverse pair rather
                    # than repeatedly hitting the hard watchdog on every launch.
                    need = 3 if seed == 42 else (1 if name == "stock" else 2)
                    if probe_times and deadline - started < need * max(probe_times) * 1.1:
                        emit(f"RTX decode · skipping {name} (calibration budget)")
                        return []
                    emit(f"RTX decode trial · {name} · seed {seed}")
                    try:
                        rows = measure(variant(cfg, name), tok, Path(work) / f'{name}-{seed}.log', seed, deadline)
                    except (RuntimeError, OSError) as exc:
                        if name == 'stock' or isinstance(exc, TimeoutError):
                            raise
                        emit(f"RTX decode · rejected {name} ({exc})")
                        return []
                    probe_times.append(time.monotonic() - started)
                    emit(f"RTX decode · {name} · {1000 * _SAMPLE * len(rows) / cost(rows):.1f} tok/s")
                    return rows
                trials = calibrate(names, run)
                if not all(trials[0].values()):
                    report.warnings.append("Some decode candidates were skipped or failed. Only complete pairs count.")
            record = dict(key=path.stem, trials=trials)
            winner = _winner(record, path, names)
            _write(path, record)
            origin = 'measured'
        status = record['trials'][0][winner][0].get("native", {})
        if status.get("fused"):
            count, total = status["fused"]
            report.changes.append(f"Native probe · fused {count}/{total} layers, "
                                  f"K-down ready={status['kdown']}, expert slots={status['slots']}")
            if count < total:
                report.warnings.append(f"Native fallback on {total-count} prompt layers.")
        report.changes.append(f"RTX adaptive decode · {winner} ({origin})")
        emit(report.changes[-1])
        if winner == 'stock':
            return cfg
        selected = variant(cfg, winner)
        if winner == 'locality':
            selected['_stock_pool'] = report.pool_workers
            report.pool_workers = int(_arg(selected['args'], '--pool-workers'))
        selected['_decode_cache'] = str(path)
        return selected
    except Exception as exc:
        report.warnings.append(f"RTX decode calibration skipped ({exc}). Keeping hardware plan.")
        emit(report.warnings[-1])
        return cfg
