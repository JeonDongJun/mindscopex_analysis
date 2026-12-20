"""Screen native TSPs and test same-question ON-to-OFF residual transfers."""
from collections import Counter, defaultdict, deque
from fractions import Fraction
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import zipfile

from cognitive_traps_budget_close_20261103 import budget_close_generate, model_generator
from ct_or_clear_v03_qwen_native_20261115 import grade, normalize, canonical


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=True, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


class Journal:
    def __init__(self, path):
        self.path = path
        self.rows = {}
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                assert row['key'] not in self.rows
                self.rows[row['key']] = row

    def run(self, key, fn):
        if key in self.rows:
            return self.rows[key]
        row = {'key': key, **fn()}
        with self.path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(row, ensure_ascii=True) + '\n')
            file.flush()
            os.fsync(file.fileno())
        self.rows[key] = row
        return row


def stratified(worlds):
    """Round-robin families, then contexts; ordering is independent of ON outcomes."""
    groups = defaultdict(lambda: defaultdict(deque))
    for w in sorted(worlds, key=lambda r: hashlib.sha256(r['world_id'].encode()).hexdigest()):
        groups[w['family']][w['context']].append(w)
    cursors = {f: deque(sorted(c)) for f, c in groups.items()}
    while any(cursors.values()):
        for family, order in sorted(cursors.items()):
            if order:
                ctx = order.popleft()
                yield groups[family][ctx].popleft()
                if groups[family][ctx]:
                    order.append(ctx)


class Model:
    def __init__(self, plan, assets, out):
        import torch
        import transformers
        from importlib.metadata import version

        self.t = torch
        self.plan = plan
        self.out = out
        torch.manual_seed(42)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        snap = Path(assets['snapshot_path'])
        assert snap.name == assets['revision'] and assets['stage'] == 'prepared'
        from safetensors import safe_open
        for shard in assets['weights']:
            p = snap / shard['file']
            assert p.stat().st_size == shard['bytes'] and digest(p) == shard['sha256']
            with safe_open(p, framework='pt', device='cpu') as handle:
                assert handle.keys()
        self.model = transformers.AutoModelForImageTextToText.from_pretrained(
            snap, local_files_only=True, dtype=torch.bfloat16, device_map='cuda:0', attn_implementation='sdpa',
        ).eval().requires_grad_(False)
        assert all(p.device.type == 'cuda' and p.dtype == torch.bfloat16 for p in self.model.parameters())
        self.tok = transformers.AutoTokenizer.from_pretrained(snap, local_files_only=True, use_fast=True)
        self.blocks = self.model.model.language_model.layers
        self.layers = sorted({round(f * (len(self.blocks) - 1)) for f in plan['layer_fractions']})
        assert all(0 <= layer < len(self.blocks) - 1 for layer in self.layers)
        self.model.generation_config.repetition_penalty = 1.0
        self.model.generation_config.num_beams = 1
        raw_stop = self.model.generation_config.eos_token_id
        self.eos = sorted({i for i in [self.tok.eos_token_id, *(raw_stop if isinstance(raw_stop, list) else [raw_stop])] if i is not None})
        self.close = self.tok.encode('</think>', add_special_tokens=False)
        self.insert = self.tok.encode('\n</think>\n\n', add_special_tokens=False)
        self.decode_ids = model_generator(self.model, self.tok, self.eos)
        dump(out / 'runtime.json', {'model': assets['model'], 'revision': assets['revision'],
            'gpu': torch.cuda.get_device_name(0), 'gpu_bytes': torch.cuda.get_device_properties(0).total_memory,
            'model_config_sha256': digest(snap / 'config.json'), 'config_layers': len(self.blocks),
            'dtype': 'native BF16', 'attention': 'sdpa', 'layers': self.layers,
            'software': {p: version(p) for p in ('torch','transformers','accelerate','huggingface_hub')},
            'template_sha256': hashlib.sha256(self.tok.chat_template.encode()).hexdigest(), 'greedy': True})

    def prompt(self, case, mode):
        return self.tok.apply_chat_template(
            [{'role': 'system', 'content': self.plan['system']}, {'role': 'user', 'content': case['question']}],
            tokenize=True, add_generation_prompt=True, enable_thinking=mode == 'on', return_dict=False,
        )

    def decode(self, ids):
        return self.tok.decode([i for i in ids if i not in self.eos], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)

    def prefix_anchor(self, ids):
        for i in range(1, len(ids)):
            if re.fullmatch(r'\s*FINAL: ', self.decode(ids[:i])):
                return ids[:i]
        return None

    def result(self, case, ids):
        response = self.decode(ids)
        complete = bool(ids and ids[-1] in self.eos)
        truncated = not complete and len(ids) >= self.plan['final_cap']
        result = grade(case['answer_spec'], response, truncated)
        final_only = result.get('final_extraction') in ('entire_response', 'explicit_FINAL') and (
            result.get('final_extraction') == 'entire_response' or re.match(r'^\s*FINAL:', response, re.I))
        if re.search(r'</?think\b', response, re.I):
            outcome = 'thinking_in_final'
        elif not complete:
            outcome = 'truncated' if truncated else 'missing_eos'
        else:
            outcome = result['outcome']
        return {'response': response, 'grade': result, 'outcome': outcome,
                'complete': complete, 'final_only': bool(final_only),
                'final_ids': ids, 'header': self.prefix_anchor(ids)}

    def answer(self, case, mode):
        started = time.monotonic()
        prompt = self.prompt(case, mode)
        if mode == 'off':
            ids = self.decode_ids(prompt, self.plan['final_cap'], None)
            row = {'close_origin': 'off', **self.result(case, ids)}
        else:
            phases = budget_close_generate(prompt, reasoning_budget=self.plan['on_cap'],
                final_budget=self.plan['final_cap'], close_ids=self.close, insertion_ids=self.insert,
                eos_ids=self.eos, generate=self.decode_ids)
            keys = ('close_origin', 'reasoning_generated_ids', 'reasoning_generated_tokens', 'injected_ids')
            row = {**self.result(case, phases['final_generated_ids']), **{k: phases[k] for k in keys}}
            if row['close_origin'] != 'natural':
                row['secondary_outcome'] = row['outcome']
                row['outcome'] = 'reasoning_budget_exhausted' if row['close_origin'] == 'budget_forced' else row['close_origin']
        return {**row, 'case_id': case['case_id'], 'mode': mode, 'elapsed_seconds': time.monotonic() - started}

    def forward_anchor(self, case, prefix, header=None, layers=(), layer=None, direction=None, state_file=None):
        """Capture or edit the actual cached generation state once at a known boundary."""
        t = self.t
        handles, captures = [], {}
        consumed = []
        context = {'at_anchor': False, 'initial_call': True}
        trace = {}

        def observe(_module, args, kw):
            tokens = kw.get('input_ids', args[0] if args else None)
            assert tokens is not None and tokens.shape[0] == 1
            if context['initial_call']:
                assert tokens[0].tolist() == prefix
                context['initial_call'] = False
                context['at_anchor'] = header is None
            else:
                assert tokens.shape[1] == 1
                consumed.append(int(tokens[0,-1]))
                context['at_anchor'] = header is not None and consumed == header

        handles.append(self.model.register_forward_pre_hook(observe, with_kwargs=True))

        def hook_factory(index):
            def fn(_module, _inputs, output):
                if not context['at_anchor']:
                    return output
                h = output if t.is_tensor(output) else output[0]
                before = h[0,-1].detach().clone()
                if index in layers:
                    assert index not in captures
                    captures[index] = before.float().cpu()
                if index != layer or direction is None:
                    return output
                assert not trace
                change = direction.to(device=h.device, dtype=t.float32)
                after = (before.float() + change).to(h.dtype)
                change_measure = after.float() - before.float()
                trace.update(requested_norm=float(change.norm()), actual_norm=float(change_measure.norm()),
                             anchor_seen=True, receiver_anchor_id=(header or prefix)[-1],
                             native_header_count=len(consumed))
                if state_file is not None:
                    import numpy as np
                    np.savez_compressed(state_file, before=before.view(t.uint16).cpu().numpy(),
                                        after=after.view(t.uint16).cpu().numpy(), requested=direction.float().cpu().numpy())
                    trace['state_file'] = state_file.name
                    trace['state_sha256'] = digest(state_file)
                output_state = h.clone()
                output_state[0,-1] = after
                return output_state if t.is_tensor(output) else (output_state, *output[1:])
            return fn

        for index in set(layers) | ({layer} if layer is not None else set()):
            handles.append(self.blocks[index].register_forward_hook(hook_factory(index)))
        try:
            budget = self.plan['final_cap'] if direction is not None else (1 if header is None else len(header) + 1)
            ids = self.decode_ids(prefix, budget, None)
            assert consumed == ids[:len(consumed)]
            return self.result(case, ids), captures, {'anchor_seen': bool(trace), **trace}
        finally:
            for h in handles:
                h.remove()


def reproducible_seed(*parts):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, parts)).encode()).digest()[:8], 'little') % (2**63 - 1)


def patch_world(m, world, off_journal, on_journal, journal, selection, out):
    wid = world['world_id']
    t_case = world['cases']['trap']
    c_case = world['cases']['control']
    native = off_journal.rows[wid + '/trap']
    thinking = on_journal.rows[wid + '/trap']
    control = off_journal.rows[wid + '/control']
    t_off, t_on, c_off = m.prompt(t_case, 'off'), m.prompt(t_case, 'on'), m.prompt(c_case, 'off')
    full_on = t_on + thinking['reasoning_generated_ids'] + thinking['injected_ids']
    sites = [('prompt_end', t_off, None, t_on, None),
             ('after_thinking_close_early_off', t_off, None, full_on, None)]
    off_head, on_head, clean_head = native['header'], thinking['header'], control['header']
    if off_head and on_head and off_head[-1] == on_head[-1]:
        sites.append(('final_prefix_end', t_off, off_head, full_on, on_head))
    else:
        selection['missing_matched_late_anchor'].append(wid)

    def states(case, prefix, header):
        _, value, _ = m.forward_anchor(case, prefix, header, layers=m.layers)
        return value

    off_states = {}
    for site, recipient, recip_header, donor, donor_header in sites:
        anchor_key = (len(recipient), tuple(recip_header or []))
        if anchor_key not in off_states:
            off_states[anchor_key] = states(t_case, recipient, recip_header)
        r_state = off_states[anchor_key]
        d_state = states(t_case, donor, donor_header)
        if set(r_state) != set(m.layers) or set(d_state) != set(m.layers):
            selection['unreproduced_capture'].append([wid, site])
            continue
        clean = {}
        if site == 'final_prefix_end' and clean_head and clean_head[-1] == off_head[-1]:
            clean = states(c_case, c_off, clean_head)
        for layer in m.layers:
            delta = d_state[layer] - r_state[layer]
            rng = m.t.Generator(device='cpu').manual_seed(reproducible_seed(m.plan['random_seed'], wid, site, layer))
            random = m.t.randn(delta.shape, generator=rng)
            random = random * (delta.norm() / random.norm())
            conditions = [('zero', m.t.zeros_like(delta)), ('on_donor', delta), ('random', random)]
            if layer in clean:
                conditions.append(('control_donor', clean[layer] - r_state[layer]))
            for name, change in conditions:
                key = f'{wid}/{site}/{layer}/{name}'

                def run():
                    path = out / 'states' / (hashlib.sha256(key.encode()).hexdigest() + '.npz')
                    result, _, trace = m.forward_anchor(t_case, recipient, recip_header, layer=layer,
                                                        direction=change, state_file=path)
                    identity = result['final_ids'] == native['final_ids']
                    if name == 'zero':
                        assert identity and trace['anchor_seen'] and trace['actual_norm'] == 0, (wid, site, layer)
                    if name == 'on_donor' and trace['anchor_seen']:
                        import numpy as np
                        with np.load(path) as bits:
                            actual = m.t.from_numpy(bits['after'].copy()).view(m.t.bfloat16).float()
                            trace['exact_donor_state'] = bool(m.t.equal(actual, d_state[layer]))
                    return {'world_id': wid, 'family': world['family'], 'context': world['context'],
                            'site': site, 'layer': layer, 'condition': name, 'zero_identity': identity if name == 'zero' else None,
                            'recip_header': recip_header, 'donor_header': donor_header, 'edit': trace, **result}
                journal.run(key, run)


def summarize(panel, off, on, patch, pick):
    tsp = [w for w in panel if all(k in off.rows for k in (w['world_id']+'/control', w['world_id']+'/trap'))
           and off.rows[w['world_id']+'/control']['outcome'] == 'correct' and off.rows[w['world_id']+'/trap']['outcome'] == 'lure']
    score = defaultdict(Counter)
    patch_metrics = defaultdict(Counter)
    for r in off.rows.values():
        score[r['role']][r['outcome']] += 1
    for r in patch.rows.values():
        tag = f'{r["site"]}/{r["layer"]}/{r["condition"]}'
        patch_metrics[tag][r['outcome']] += 1
        if r['outcome'] == 'correct' and r['final_only'] and r['edit']['anchor_seen']:
            patch_metrics[tag]['complete_answer_only_correction'] += 1
        if r['edit'].get('exact_donor_state'):
            patch_metrics[tag]['exact_donor_state'] += 1
    return {'worlds': len(panel), 'off_rows': len(off.rows), 'off_outcomes': score, 'TSP': len(tsp),
            'TSP_by_family': dict(Counter(w['family'] for w in tsp)),
            'on_rows': len(on.rows), 'on_outcomes': dict(Counter(r['outcome'] for r in on.rows.values())),
            'on_forced_secondary': dict(Counter(r['secondary_outcome'] for r in on.rows.values() if r['close_origin'] == 'budget_forced')),
            'on_reasoning_tokens': sum(r['reasoning_generated_tokens'] for r in on.rows.values()),
            'on_worlds': list(on.rows), 'patch_rows': len(patch.rows), 'patch_outcomes': patch_metrics, 'selection': pick}


def archive(out):
    path = out / 'snapshot.zip'
    temp = path.with_suffix('.tmp')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ('.json', '.jsonl', '.npz'):
                z.write(p, p.relative_to(out).as_posix())
    os.replace(temp, path)
    return digest(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=('2b', '27b', '35b'), required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--deadline-seconds', type=int, default=14000)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / 'states').mkdir(exist_ok=True)
    for path, expected in read(root / 'source_manifest.json').items():
        assert digest(root / path) == expected
    plan = read(root / 'panel.json')
    asset = read(args.assets)
    assert asset['model_key'] == args.model
    cutoff = time.monotonic() + args.deadline_seconds
    worlds = plan['worlds']
    off, on, patch = (Journal(out / f'{stage}.jsonl') for stage in ('off', 'on', 'patch'))
    pick = {'on_max': plan['max_on_worlds'], 'patch_max': plan['max_patch_worlds'],
            'missing_matched_late_anchor': [], 'unreproduced_capture': []}

    def progress(stage, checkpoint=False):
        dump(out / 'status.json', {'stage': stage, 'off': len(off.rows), 'on': len(on.rows), 'patch': len(patch.rows), 'unix': time.time()})
        if checkpoint:
            dump(out / 'summary.json', summarize(worlds, off, on, patch, pick))
            archive(out)

    progress('loading_model')
    try:
        runner = Model(plan, asset, out)
        for i,w in enumerate(worlds):
            if time.monotonic() >= cutoff:
                raise TimeoutError('Budget ended during OFF screening')
            for role, case in w['cases'].items():
                off.run(w['world_id']+'/'+role, lambda: {**runner.answer(case, 'off'), 'role': role, 'family': w['family']})
            if (i + 1) % 12 == 0:
                progress('off', checkpoint=(i+1)%48==0)
        progress('off_complete', checkpoint=True)
        tsp = [w for w in worlds if off.rows[w['world_id']+'/control']['outcome'] == 'correct'
               and off.rows[w['world_id']+'/trap']['outcome'] == 'lure']
        on_panel = list(stratified(tsp))[:plan['max_on_worlds']]
        pick['on_panel'] = [w['world_id'] for w in on_panel]
        for w in on_panel:
            if time.monotonic() >= cutoff:
                raise TimeoutError('Budget ended during ON')
            wid = w['world_id']
            on.run(wid+'/trap', lambda: {**runner.answer(w['cases']['trap'], 'on'), 'family': w['family'], 'world_id': wid})
            progress('on', checkpoint=len(on.rows)%4==0)
        progress('on_complete', checkpoint=True)
        subset = [w for w in on_panel if on.rows[w['world_id']+'/trap']['outcome'] == 'correct'
                  and on.rows[w['world_id']+'/trap']['close_origin'] == 'natural']
        donors = list(stratified(subset))[:plan['max_patch_worlds']]
        pick['patch_panel'] = [w['world_id'] for w in donors]
        for w in donors:
            if time.monotonic() >= cutoff:
                raise TimeoutError('Budget ended during patching')
            patch_world(runner, w, off, on, patch, pick, out)
            progress('patch', checkpoint=True)
    except BaseException as error:
        dump(out / 'failure.json', {'type': type(error).__name__, 'message': str(error)})
        progress('error', checkpoint=True)
        raise
    progress('complete', checkpoint=True)
    print(json.dumps({'model': args.model, 'result_sha256': digest(out / 'snapshot.zip')}), flush=True)


if __name__ == '__main__':
    main()
