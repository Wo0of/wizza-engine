"""Offline, bounded native Qwen4 Focus and Flash Next calibration. No chat history is used."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

SCHEMA = 1


def candidates(workers):
    # Leave room for the host thread. Never increase the CPU or VRAM budget.
    widths = sorted({workers, max(1, round(workers * .75)), max(1, workers // 2)}, reverse=True)
    return [(n, False) for n in widths]


def cache_file(cfg, hw, gpu, root):
    # A binary or weight change must invalidate measured choices. Avoid hashing GB at boot.
    def stamp(path):
        try:
            stat = path.stat()
            return [str(path), stat.st_size, stat.st_mtime_ns]
        except OSError:
            return [str(path), None]
    exe = root / cfg['exe']
    if os.name != 'nt' and not exe.is_file():
        exe = exe.with_suffix('')
    args = cfg['args']
    def weight_stamp(flag):
        value = args[args.index(flag) + 1]
        current = stamp(root / value)
        if flag in ('--draft-model', '--expert-profile', '--mtp-draft-vocab'):
            assets = cfg.get('_flash_assets')
            spec = assets.get(value) if isinstance(assets, dict) else None
            if isinstance(spec, list) and len(spec) == 3 and current[1:] == spec[:2]:
                return [current[0], spec[0], spec[2]]
        return current

    files = [stamp(exe)] + [weight_stamp(k) for k in
            ('--native', '--ple-gguf', '--draft-model', '--expert-profile', '--mtp-draft-vocab') if k in args]
    # Fingerprint any middle shards too. The first and PLE files are already included.
    if cfg.get("_flash_layout"):
        known = {str((root / args[args.index(k)+1]).resolve()) for k in ("--native","--ple-gguf") if k in args}
        for path in cfg["_flash_layout"]["shards"]:
            if str((root / path).resolve()) not in known:
                files.append(stamp(root / path))
    ident = [SCHEMA, os.name, gpu.index, gpu.name, gpu.cc, gpu.vram_total_mib, gpu.pcie_gen,
             gpu.pcie_width, hw.cpu_brand, hw.logical_cores, hw.physical_cores, round(hw.ram_total_gib),
             cfg.get('model_name'), args, cfg['env'], files]
    key = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:24]
    return root / 'cache' / 'autotune' / (key + '.json')


FLASH_PROFILE = 'flashnext-v1'
FLASH_RETAINED = 'flashnext-retained-v1'


def valid_flash_record(saved, path):
    if (saved.get('workers') != 6 or saved.get('adaptive') is not False
            or saved.get('schema') != SCHEMA or saved.get('key') != path.stem):
        return False
    if saved.get('profile') == FLASH_PROFILE:
        return True
    if saved.get('profile') != FLASH_RETAINED:
        return False
    # Explicitly retained incumbent after a rebuild, never a new calibration win.
    trials = saved.get('trials')
    if not isinstance(trials, list) or len(trials) != 2:
        return False
    for trial, seed in zip(trials, (42, 73)):
        if not isinstance(trial, dict) or not isinstance(trial.get('rows'), list):
            return False
        rows = trial['rows']
        if len(rows) != 3 or any(not isinstance(row, dict) or row.get('seed') != seed
                or row.get('task') != task or row.get('ok') is not True
                or row.get('reused') != 0 or row.get('mode') != 'baseline'
                for task, row in zip(('code','high','json'), rows)):
            return False
    return True



FLASH_LOOKUP = ('--lookup-chain', '4', '--lookup-max-t', '16', '--lookup-sizes', '12,16')
FLASH_ARGS = ('--pool-workers', '6', '--host-core', 'last', '--pcie-frac', '0', *FLASH_LOOKUP)
FLASH_ENV = dict(WIZZA_VERIFY_DEVICE_HITS='1', WIZZA_FUSED_PICK='1', WIZZA_MERGE_TAIL='1',
                 WIZZA_PLE_HOT_CACHE='1', WIZZA_DF2_LOOKUP_SKIP='8', WIZZA_SPEC_PROB='1',
                 WIZZA_COPY='1')


def flash_eligible(cfg, hw):
    args = cfg['args']
    return (Path(cfg['exe']).name.lower() in ('wizza-flashnext.exe', 'wizza-flashnext', 'wizza-flashnext-allbits.exe', 'wizza-flashnext-allbits')
            and (hw.physical_cores or 0) >= 7
            and all(k in args and args[args.index(k)+1:args.index(k)+2] == [v]
                    for k, v in [('--spec', '4'), ('--draft-cap', '8'), ('--draft', 'dflash2')])
            and not set(FLASH_ARGS[::2]).intersection(args)
            and not any(k in cfg['env'] or k in os.environ for k in FLASH_ENV))


def schedule_flash(cfg, raw, hw, gpu, *, budget_gib, ram_gib, peers, changes):
    """Pick a launch plan for an unmeasured, verified Flash Next bundle.

    Never import another machine's calibration or change router/precision/sampling.
    The native allocator and PCIe controller still measure available resources.
    """
    args, env = cfg["args"], cfg["env"]
    source = raw.get("args", [])
    switches = FLASH_ARGS[::2]
    if (set(source).intersection(switches)
            or any(k in os.environ or k in raw.get("env", {}) for k in FLASH_ENV)
            or any(k in os.environ for k in ("WIZZA_HOST_CORE", "WIZZA_POOL_WORKERS", "WIZZA_PCIE_FRAC"))
            or not all(k in args and args[args.index(k)+1:args.index(k)+2] == [v]
                       for k,v in (("--draft","dflash2"),("--spec","4"),("--draft-cap","8")))):
        return False
    physical = max(1, min(hw.logical_cores, hw.physical_cores or max(1, hw.logical_cores // 2)))
    available = max(1, physical - 1)
    local = (hw.l3_cores if "AMD" in hw.cpu_brand.upper() and 4 <= hw.l3_cores <= physical
             else physical)
    compact = (budget_gib < 10.5 or ram_gib < 24 or gpu.cc < 80
               or (0 <= gpu.vram_free_mib < 8192 and not gpu.is_uma))
    resident = "--pcie-frac" in args and args[args.index("--pcie-frac")+1] == "0"
    workers = min(available, local, 12 if gpu.is_uma else 8)
    if "--pool-workers" not in args and not hw.is_hybrid_intel and physical >= 3:
        args.extend(("--pool-workers", str(workers), "--host-core", "last"))
    if (hw.is_hybrid_intel and "--pool-affinity" in args and "--pool-affinity" not in source
            and "--resident-experts" not in args and not compact and not peers and not resident):
        args[args.index("--pool-affinity")+1] = "measure"
        changes.append("Flash Next will time hybrid CPU affinity on the loaded experts")
    # Keep the native resident/peer schedule and preserve hybrid CPU affinity.
    wide = gpu.pcie_gen >= 5 and gpu.pcie_width >= 16
    if not compact and not peers and (available >= 4 or resident):
        args[args.index("--spec")+1] = "8"
        for k, v in FLASH_ENV.items():
            if k != "WIZZA_VERIFY_DEVICE_HITS":
                env.setdefault(k, v)
        # Avoid cross-CCD worker traffic on a split AMD L3. On wider PCIe,
        # smaller CPUs or hybrid CPUs let the native timing probe divide misses.
        if (not resident and not gpu.is_uma and not wide and not hw.is_hybrid_intel
                and local < physical and workers >= 6 and "--pcie-frac" not in args):
            args.extend(("--pcie-frac", "0"))
            resident = True
        args.extend(FLASH_LOOKUP)
        if resident:
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
    changes.append("Flash Next hardware plan: spec " + args[args.index("--spec")+1] +
                   (", device hit planning" if resident else ", automatic miss scheduling"))
    return True


def apply_choice(cfg, choice, flash):
    args = cfg['args']
    if flash:
        # Only the fixed, measured recipe can be selected by a cache entry.
        if choice == (6, False):
            args[args.index('--spec') + 1] = '8'
            args.extend(FLASH_ARGS)
            cfg['env'].update(FLASH_ENV)
        elif choice != (0, False):
            raise ValueError('Unsupported Flash Next choice')
    else:
        args[args.index('--pool-workers') + 1] = str(choice[0])
        cfg['env']['WIZZA_DF2_ADAPTIVE'] = str(int(choice[1]))


def _import_measurement(cfg, hw, gpu, root, path, *, flash=False):
    """Carry a measured profile through the one-time helper move, never across models."""
    prefix = "models/_shared/qwen38-flashnext/" if flash else "models/_shared/qwen4-35b-a3b/"
    legacy = "models/qwen38-flashnext-iq2-xs/" if flash else "models/qwen4-35b-a3b/"
    vocab = "mtp/draft_vocab.bin" if flash else "draft_vocab.bin"
    old = copy.deepcopy(cfg)
    checks = []
    for flag in ("--draft-model", "--expert-profile", "--mtp-draft-vocab"):
        if flag not in old["args"]:
            return
        i = old["args"].index(flag) + 1
        value = old["args"][i]
        if not value.startswith(prefix):
            return
        name = value[len(prefix):]
        if name not in ("dflash2/dflash2-q4.pack", "expert-profile.bin", vocab):
            return
        if name == "draft_vocab.bin":
            name = "mtp-wizza-iq4nl/" + name
        old["args"][i] = legacy + name
        checks.append((root / old["args"][i], root / value))
    before = cache_file(old, hw, gpu, root)
    if not before.is_file() or before.stat().st_size > 65536:
        return
    data = json.loads(before.read_bytes())
    if flash:
        if not valid_flash_record(data, before) or type(data["workers"]) is not int:
            return
    elif (data["key"] != before.stem or data["schema"] != SCHEMA or data.get("profile") != "focus"
            or not data.get("trials") or type(data["workers"]) is not int
            or type(data["adaptive"]) is not bool):
        return
    def digest(p):
        h = hashlib.sha256()
        with p.open("rb") as file:
            for block in iter(lambda: file.read(4 << 20), b""):
                h.update(block)
        return h.digest()
    if all(digest(a) == digest(b) for a, b in checks) and not path.exists():
        save_result(path, (data["workers"], data["adaptive"]), data["trials"],
                    profile=data["profile"])


def apply_calibration(cfg, hw, gpu, root, changes, warnings, *, flash=False):
    if os.getenv('WIZZA_CALIBRATION') == '0':
        return 'disabled'
    eligible = flash_eligible(cfg, hw) if flash else '--pool-workers' in cfg['args']
    if not eligible:
        return 'unavailable'
    path = cache_file(cfg, hw, gpu, root)
    if not path.exists():
        # Prefer a measurement at the current cache size. Otherwise retain
        # the existing CPU worker plan for this exact model and device.
        # A new calibration writes to the current size's own fingerprint.
        previous = cfg
        if not flash and cfg.get("_elastic_margin") and "--vram-reserve-mib" in cfg["args"]:
            previous = copy.deepcopy(cfg)
            args = previous["args"]
            args[args.index("--vram-reserve-mib") + 1] = "768"
            path = cache_file(previous, hw, gpu, root)
        try:
            if flash and cfg.get('_flash_assets') and not path.is_file():
                # Preserve a valid measurement taken before restore-stable fingerprints.
                prior = dict(cfg)
                prior.pop('_flash_assets')
                source = cache_file(prior, hw, gpu, root)
                if source.is_file() and source.stat().st_size <= 65536:
                    saved = json.loads(source.read_bytes())
                    if valid_flash_record(saved, source):
                        save_result(path, (6, False), saved['trials'], profile=saved['profile'])
            if not path.is_file():
                _import_measurement(previous, hw, gpu, root, path, flash=flash)
        except (OSError, IndexError, KeyError, ValueError, TypeError, AttributeError):
            warnings.append("Prior calibration unavailable. Using hardware plan.")
    if not path.is_file():
        if flash:
            if __package__:
                from .wizza_flash_lab import apply_measured
            else:
                from wizza_flash_lab import apply_measured
            if apply_measured(cfg,root,hw,gpu,changes,warnings):
                return 'measured'
        return 'hardware plan'
    try:
        if path.stat().st_size > 65536:
            raise ValueError('oversize')
        saved = json.loads(path.read_text(encoding='utf-8'))
        n, adaptive = saved['workers'], saved['adaptive']
        if (type(n) is not int or type(adaptive) is not bool or saved['schema'] != SCHEMA
                or saved['key'] != path.stem):
            raise ValueError('invalid calibration')
        if flash:
            if not valid_flash_record(saved, path):
                raise ValueError('invalid Flash Next profile')
        elif (saved.get('profile', 'focus') != 'focus'
              or (n, False) not in candidates(int(cfg['args'][cfg['args'].index('--pool-workers') + 1]))):
            raise ValueError('invalid calibration')
    except (OSError, ValueError, KeyError, TypeError):
        warnings.append('Invalid calibration ignored. Using hardware plan.')
        return 'ignored'
    apply_choice(cfg, (n, adaptive), flash)
    if flash:
        if __package__:
            from .wizza_flash_lab import apply_measured
        else:
            from wizza_flash_lab import apply_measured
        apply_measured(cfg, root, hw, gpu, changes, warnings)
        if saved.get('profile') == FLASH_RETAINED:
            changes.append('Retained Flash Next profile after validation: 6 workers, DFlash2 spec 8 with lookup')
            return 'retained'
        changes.append('Local measurement: Flash Next, 6 workers, DFlash2 spec 8 with lookup')
        return 'measured'
    changes.append(f'Local measurement: {n} workers, adaptive DFlash2 {"on" if adaptive else "off"}')
    return 'measured'


def save_result(path, winner, trials, *, profile="focus"):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(schema=SCHEMA, profile=profile, key=path.stem, workers=winner[0], adaptive=winner[1], trials=trials)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as tmp:
        json.dump(payload, tmp, indent=2, allow_nan=False)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def score(rows):
    """Equal weight per task. Latency includes TTFT once, then cost per 384 tokens."""
    return statistics.geometric_mean(r['ttft'] + 384 / r['tps'] for r in rows)


def qualifies(a, b):
    # Reject wins confined to a single fast prompt, or a materially slower first token.
    return (len(a) == len(b) >= 3 and score(b) <= .97 * score(a)
            and statistics.median(r['ttft'] for r in b) <= 1.15 * statistics.median(r['ttft'] for r in a)
            and all(y['tps'] >= .92*x['tps'] for x, y in zip(a,b)))


def measure(cfg, tokenizer, choice, seed, log, *, flash=False):
    from wizza_engine import WizzaEngineBridge
    candidate = copy.deepcopy(cfg)
    apply_choice(candidate, choice, flash)
    bridge = WizzaEngineBridge(candidate, log)
    tasks = [
        'Reply with a single word: ready.',
        'Explain in 800 words how a relational database processes a complex join. Include practical examples.',
        'Write a 1200 word short story set in a floating library during a storm. Start with dialogue.',
        'Output only a JSON array with 100 objects, each having fields id, name, active. Use consecutive IDs starting at 1 and names item_1, item_2, etc. Alternate true and false.',
    ]
    rows = []
    try:
        bridge.start()
        for i, prompt in enumerate(tasks):
            ids = tokenizer.render_chat_prompt([dict(role='user', content=prompt)], reasoning_effort='none')[1]
            sample = dict(temperature=.6 if i in (1,2) else 0, seed=seed, top_p=.95, top_k=20)
            start = time.perf_counter()
            out = []
            for token in bridge.generate(ids, 384 if i else 16, sample):
                if not out:
                    first = time.perf_counter() - start
                out.append(token)
            if i == 0:
                continue
            done = bridge.last_done
            duration = float(done.get('decode_ms') or 0)
            if (len(out) != 384 or done.get('reused') or not math.isfinite(duration)
                    or duration <= 0 or not tokenizer.decode(out).strip()):
                raise RuntimeError('Incomplete or cached calibration. No settings saved.')
            rows.append(dict(ttft=round(first, 5), tps=round(1000 * len(out) / duration, 3)))
        return rows
    finally:
        bridge.stop()


def main():
    from wizza_autotune import auto_tune_config, probe_hardware
    from wizza_tokenizer import WizzaTokenizer
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Measure Qwen4 Focus or Flash Next settings with the server stopped.')
    parser.add_argument('--config', type=Path, default=root / 'config/wizza-qwen4-focus.json')
    parser.add_argument('--adaptive', action='store_true', help='Also test experimental DFlash2 lookahead')
    parser.add_argument('--flash-lab', action='store_true', help='Compare Flash Next cache and mixed drafts after hardware calibration')
    ns = parser.parse_args()
    if ns.config.resolve() == (root / "config/wizza-qwen38-flashnext.json").resolve():
        from wizza_router import build_auto_config
        raw, _, _ = build_auto_config("flashnext", root)
    else:
        raw = json.loads(ns.config.read_text(encoding='utf-8-sig'))
    hw = probe_hardware(root, raw.get('lib_dirs'))
    cfg, plan = auto_tune_config(raw, root, ns.config, hw, use_calibration=False)
    flash = 'flashnext' in str(cfg.get('exe', '')).lower()
    if not plan.enabled or plan.calibration != 'bypassed' or not (flash or plan.pool_workers):
        parser.error('Calibration needs a supported single-GPU native Qwen4 Focus or Flash Next plan.')
    if flash and (ns.adaptive or not flash_eligible(cfg, hw)):
        parser.error('Flash Next requires stock DFlash2 spec 4, cap 8, 7+ physical cores and no overrides.')
    gpu = hw.device(plan.primary_gpu_index)
    if 0 <= gpu.vram_free_mib < min(5200, .5*gpu.vram_total_mib):
        parser.error('Insufficient free VRAM. Stop other inference jobs, then retry.')
    tok = WizzaTokenizer(root / cfg['tokenizer'])
    path = cache_file(cfg, hw, gpu, root)
    if ns.flash_lab:
        if not flash:
            parser.error('Select the Flash Next configuration.')
        from wizza_flash_lab import calibrate
        if path.is_file():
            saved = json.loads(path.read_text('utf8'))
            if not valid_flash_record(saved, path):
                parser.error('No compatible hardware measurement.')
            apply_choice(cfg,(6,False),True)
        calibrate(cfg,tok,root,hw,gpu)
        return
    log = root / 'logs/calibration.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    trials = []
    def trial(choice, seed):
        rows = measure(cfg, tok, choice, seed, log, flash=flash)
        trials.append(dict(workers=choice[0], adaptive=choice[1], seed=seed, rows=rows))
        print(f'[calibration] workers={choice[0]} adaptive={choice[1]} score={score(rows):.3f}s', flush=True)
        return rows
    options = [(0, False), (6, False)] if flash else candidates(plan.pool_workers)
    baseline = options[0]
    first = trial(baseline, 42)
    winner, best = baseline, first
    for choice in options[1:]:
        rows = trial(choice, 42)
        if qualifies(first, rows) and score(rows) < score(best):
            winner, best = choice, rows
    if ns.adaptive:
        choice = (winner[0], True)
        rows = trial(choice, 42)
        if qualifies(best, rows) and qualifies(first, rows):
            winner = choice
    if winner != baseline:
        # Reverse order for confirmation. No provisional results are installed.
        check = trial(winner, 73)
        reference = trial(baseline, 73)
        if not qualifies(reference, check):
            print('Confirmation failed. Keeping the hardware plan.')
            return
    if winner == baseline and (flash or path.exists()):
        print('No confirmed improvement. Existing calibration unchanged.')
        return
    save_result(path, winner, trials, profile=FLASH_PROFILE if flash else "focus")
    print(f'Applied on next launch: {winner[0]} workers, adaptive={winner[1]}. Saved {path}')


if __name__ == '__main__':
    main()
