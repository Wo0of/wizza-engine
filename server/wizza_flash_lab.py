"""Repeatable native Flash Next tests. Generated code is parsed as data, never executed."""
from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
import re
import statistics
import time

FLAGS = {
    "baseline": {},
    "history": {"WIZZA_L3_PF":"1","WIZZA_L3_PF_TOP":"2","WIZZA_PF_HISTORY":"1"},
    "router": {"WIZZA_L3_PF":"1","WIZZA_L3_PF_TOP":"2","WIZZA_PF":"1"},
    "mixed": {},
    "compact": {},
    "wide": {},
    "wide_mixed": {},
}
MIXED = ("mixed", "compact", "wide_mixed")


def draft_for(name, draft):
    return draft.with_name('flashnext-compact.pack') if name=='compact' else draft


def configure(cfg, name, draft):
    flags = FLAGS[name]
    draft = draft_for(name, draft)
    if name in MIXED and not draft.is_file():
        raise FileNotFoundError(draft)
    variant = copy.deepcopy(cfg)
    if name in ('wide','wide_mixed'):
        if '--pool-workers' in cfg['args']:
            raise ValueError('The wide profile is already active')
        if __package__:
            from .wizza_calibration import apply_choice
        else:
            from wizza_calibration import apply_choice
        apply_choice(variant,(6,False),True)
    variant['env'].update(flags)
    if name in MIXED:
        args = variant['args']
        args[args.index('--draft-model')+1] = str(draft)
        variant['drafter_label'] = 'DFlash2 Q4/Q8 (' + name + ')'
    return variant


def workloads(seed):
    marker = f"[Trial {seed}]\n"
    return [
        ('warm', 'Count from 1 to 80. Separate numbers with commas.', 'none', 64),
        ('code', marker + 'Output only Python code. Write 20 separate functions named add_1 through add_20 in order. Each takes one integer x and returns x plus its index. Include type hints and a short docstring in every function. No tests or imports.', 'none', 1200),
        ('high', marker + 'Write only Python code for a function clamp(x) that clamps an integer to the inclusive range 0 to 100 using only built-in min and max in a single return expression. No imports, no tests. Add type hints and a docstring.', 'high', 1600),
        ('json', marker + 'Output only a valid JSON array of 32 objects. Each object must contain exactly id (integers 1 through 32 in order), name ("item_1" to "item_32"), and value (id times 7). No Markdown.', 'none', 1300),
    ]


def evaluate(node, x):
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 100000:
        return node.value
    if isinstance(node, ast.Name) and node.id == 'x':
        return x
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return evaluate(node.left,x) + evaluate(node.right,x)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords
            and node.func.id in ('min','max') and len(node.args)==2):
        return {'min':min, 'max':max}[node.func.id](*(evaluate(a,x) for a in node.args))
    raise ValueError('unsupported expression')


def valid(task, text):
    if task == 'warm':
        return True
    try:
        if task == 'json':
            expected = [dict(id=i,name=f'item_{i}',value=i*7) for i in range(1,33)]
            return json.dumps(json.loads(text),sort_keys=True)==json.dumps(expected,sort_keys=True)
        fence = re.fullmatch(r'\x60{3}(?:python|py)?\s*([\s\S]*?)\x60{3}',text.strip(),re.I)
        body = ast.parse((fence.group(1) if fence else text).strip()).body
        if len(body) != (20 if task=='code' else 1):
            return False
        for i, fn in enumerate(body,1):
            if not isinstance(fn, ast.FunctionDef) or fn.name != (f'add_{i}' if task=='code' else 'clamp'):
                return False
            if (fn.decorator_list or fn.args.posonlyargs or len(fn.args.args)!=1 or fn.args.args[0].arg!='x'
                    or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or fn.args.defaults
                    or not ast.get_docstring(fn) or len(fn.body)!=2 or not isinstance(fn.body[-1],ast.Return)
                    or any(not isinstance(a,ast.Name) or a.id!='int' for a in [fn.returns,fn.args.args[0].annotation])):
                return False
            for x in (-900,-1,0,1,42,99,100,101,400):
                if evaluate(fn.body[-1].value,x) != (x+i if task=='code' else min(100,max(0,x))):
                    return False
        return True
    except (ValueError, SyntaxError, RecursionError, TypeError, OverflowError):
        return False


def measure(cfg, tok, name, seed, folder, draft):
    from wizza_engine import WizzaEngineBridge
    from wizza_phases import PhaseMeter
    variant = configure(cfg, name, draft)
    folder.mkdir(parents=True,exist_ok=False)
    log = folder/'engine.log'
    bridge = WizzaEngineBridge(variant,log)
    bridge.bind_code_rows(tok)
    results = []
    try:
        bridge.start()
        if not bridge.phase_supported:
            raise RuntimeError('Current Flash Next native executable required')
        for task,prompt,effort,cap in workloads(seed):
            _,ids,thinking = tok.render_chat_prompt([dict(role='user',content=prompt)],reasoning_effort=effort)
            meter = PhaseMeter(thinking,tok.think_end_id,tok.eos_ids)
            t0 = time.perf_counter()
            out = list(bridge.generate(ids, cap, dict(temperature=0,seed=seed), prompt_tail_text=prompt,
                                       thinking_on=thinking,meter=meter))
            wall = time.perf_counter()-t0
            done = bridge.last_done
            answer = out if not thinking else (out[out.index(tok.think_end_id)+1:] if tok.think_end_id in out else [])
            text = tok.decode(answer,skip_special=True).strip()
            if task=='warm':
                continue
            (folder/(task+'.txt')).write_text(text,encoding='utf8')
            ms = done.get('decode_ms',0)
            if ms<=0 or not math.isfinite(ms):
                raise RuntimeError('Missing native timing')
            row = dict(task=task,seed=seed,mode=name,tps=round(1000*done['produced']/ms,3),
                       wall=round(wall,4),tokens=done['produced'],reused=done['reused'],
                       accepted=done['draft_accepted'],offered=done['draft_offered'],
                       ok=done.get('finish')=='stop' and valid(task,text),**meter.snapshot())
            results.append(row)
            with (folder/'rows.jsonl').open('a',encoding='utf8') as file:
                file.write(json.dumps(row,allow_nan=False)+'\n')
            print('SCORE',name,seed,task,row['ok'],row['tps'],row['wall'],row['first_answer_s'],flush=True)
    finally:
        bridge.stop()
    if name in ('history','router'):
        trace = log.read_text('utf8',errors='replace')
        observed = ('L3 prefetch on' in trace if name=='router' else
                    bool(re.search(r'wizza expert history: \d+ hits / [1-9]\d* predictions',trace)))
        if not observed:
            raise RuntimeError('Prediction path did not run')
    return results


def score_pair(reference, trial):
    """Reject incomplete results, slow answers and wins limited to one benchmark."""
    expected = [x[0] for x in workloads(0) if x[0] != 'warm']
    for rows in (reference, trial):
        if [r['task'] for r in rows] != expected:
            return None
        for r in rows:
            if r['ok'] is not True or r['reused'] or r['answer_tokens'] <= 0:
                return None
            if any(not isinstance(r.get(k), (float,int)) or not 0 < r[k] < 1e7
                   for k in ('first_answer_s','wall','tps')):
                return None
    pairs = list(zip(reference, trial))
    if any(a['seed'] != z['seed'] or z['wall'] > 1.10*a['wall'] or
           z['tps'] < .92*a['tps'] or z['first_answer_s'] > 1.15*a['first_answer_s']+.05
           for a,z in pairs):
        return None
    speed = statistics.geometric_mean(z['tps']/a['tps'] for a,z in pairs)
    elapsed = statistics.geometric_mean(a['wall']/z['wall'] for a,z in pairs)
    if speed < 1.03 or elapsed < 1.03 or sum(z['wall'] < a['wall'] for a,z in pairs) < 2:
        return None
    return min(speed,elapsed)


def choose(trials):
    reference = trials.get('baseline', [])
    if len(reference) != 2 or any(not rows for rows in reference):
        return 'baseline'
    if reference[0][0]['seed'] == reference[1][0]['seed']:
        return 'baseline'
    gains = {}
    for key, result in trials.items():
        if key == 'baseline' or key not in FLAGS or len(result) != 2:
            continue
        # A combined choice must also justify replacing its wide Q4 reference.
        if key == 'wide_mixed' and (len(trials.get('wide', [])) != 2 or not all(
                score_pair(a,z) for a,z in zip(trials['wide'],result))):
            continue
        scores = [score_pair(a,z) for a,z in zip(reference,result)]
        if None not in scores:
            gains[key] = statistics.geometric_mean(scores)
    return max(gains, key=gains.get) if gains else 'baseline'


def location(root, cfg, hw, gpu):
    if __package__:
        from .wizza_calibration import cache_file
    else:
        from wizza_calibration import cache_file
    parent = root/'cache'/'dflash2'
    return parent/(cache_file(cfg, hw, gpu, root).stem+'.json'), parent/'flashnext-mixed.pack'


def checksum(path):
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()


def allowed(cfg):
    import os
    overrides = set().union(*(set(v) for v in FLAGS.values()))
    return (os.environ.get('WIZZA_FLASH_LAB','1') != '0' and
            not any(k in cfg['env'] or k in os.environ for k in overrides) and
            not any(k in os.environ for k in ('WIZZA_DF2_PHASE','WIZZA_DF2_CODE_ROWS')))


def save(path, draft, trials):
    import os
    import tempfile
    profile = choose(trials)
    result = dict(schema=1, key=path.stem, profile=profile, trials=trials,
                  mixed_sha256=checksum(draft_for(profile,draft)) if profile in MIXED else None)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf8')
    try:
        with tmp:
            json.dump(result,tmp,indent=2,allow_nan=False)
        os.replace(tmp.name,path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return profile


def apply_measured(cfg, root, hw, gpu, changes, warnings):
    if not allowed(cfg):
        return
    path,draft = location(root,cfg,hw,gpu)
    if not path.is_file():
        return
    try:
        if path.stat().st_size > 65536:
            raise ValueError('Oversize report')
        data = json.loads(path.read_text('utf8'))
        name = data['profile']
        if (data['schema'] != 1 or data['key'] != path.stem or name not in FLAGS
                or name != choose(data['trials'])):
            raise ValueError('Invalid comparison')
        if name in MIXED and checksum(draft_for(name,draft)) != data['mixed_sha256']:
            raise ValueError('Draft changed')
        # No arguments or paths are loaded from the measurements.
        variant = configure(cfg,name,draft)
        cfg['args'][:] = variant['args']
        cfg['env'].update(variant['env'])
        if name in MIXED:
            cfg['drafter_label'] = variant['drafter_label']
        changes.append('Flash Next paired benchmark: '+name)
        return name != 'baseline'
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        warnings.append('Flash Next comparison unavailable or stale. Kept the hardware profile.')


def calibrate(cfg, tok, root, hw, gpu):
    import tempfile
    if not allowed(cfg):
        raise ValueError('Disable manual prefetch and phase overrides before measuring')
    path,draft = location(root,cfg,hw,gpu)
    modes = ['baseline','history','router']
    modes.extend(key for key in ('mixed','compact') if draft_for(key,draft).is_file())
    if '--pool-workers' not in cfg['args']:
        modes.append('wide')
        if draft.is_file():
            modes.append('wide_mixed')
    results = {name:[] for name in modes}
    path.parent.mkdir(parents=True,exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=path.parent,prefix='measure-'))
    for seed,order in ((42,modes),(73,list(reversed(modes)))):
        for name in order:
            folder=run/f'{seed}-{name}'
            try:
                rows=measure(cfg,tok,name,seed,folder,draft)
            except (RuntimeError,OSError,ValueError,TimeoutError) as exc:
                if name=='baseline':
                    raise
                print(f'Skipped {name}: {exc}',flush=True)
                rows=[]
            results[name].append(rows)
    if not all(len(rows)==3 and all(row['ok'] and not row['reused'] for row in rows) for rows in results['baseline']):
        print('Incomplete reference. Existing selection unchanged.')
        return
    name=save(path,draft,results)
    print(f'Confirmed Flash Next profile: {name}. Measurements: {run}',flush=True)
