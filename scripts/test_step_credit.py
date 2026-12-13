"""Offline, paired GRPO experiment. No inference-time checker or test-set access."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import time

import torch

from scripts import run_grounded_continuation as control
from scripts.run_grounded_continuation import run

CONTROL = Path('artifacts/grounded_continuation_20261209_174634')
FINAL = 4


def plans(expression):
    a, b, c = map(int, control.PAIR.fullmatch(expression).groups())
    for factor, split in ((a, b), (b, a)):
        steps = control.expected_plan(factor, split, c)
        yield list(zip((0, 3) if len(steps) == 2 else range(4), steps))
        if len(steps) == 2:
            prod = factor * split
            yield list(enumerate([steps[0], (factor, '*', 0, 0), (prod, '+', 0, prod), steps[-1]]))


def agrees(line, expected):
    m = control.EQUATION.fullmatch(line)
    if not m:
        return False
    a, op, b, result = expected
    x, sign, y, z = m.groups()
    values = int(x), int(y)
    return sign == op and int(z) == result and (values == (a, b) or (op != '-' and values == (b, a)))


def events(text, row):
    """(semantic step, outcome, character span); credit stops at the first bad equation."""
    lines = []
    offset = 0
    for raw in text.splitlines(keepends=True):
        stripped = raw.strip()
        if stripped:
            left = offset + len(raw) - len(raw.lstrip())
            lines.append((stripped, left, left + len(stripped)))
        offset += len(raw)
    last = lines[-1] if lines else ('', len(text), len(text))
    has_final = last[0].startswith('FINAL:')
    work = lines[:-1] if has_final else lines
    options = []
    for plan in plans(row['expression']):
        progress, spans = 0, []
        for i, (slot, expected) in enumerate(plan):
            # Penalize a premature FINAL or EOS at the point a step was skipped.
            line, start, end = work[i] if i < len(work) else (last if has_final else ('', len(text), len(text)))
            ok = i < len(work) and agrees(line, expected)
            spans.append((slot, int(ok), start, end))
            if not ok:
                break
            progress += 1
        if progress == len(plan) and len(work) > len(plan):
            # Penalize the extra action, not the preceding correct subtraction.
            _, start, end = work[len(plan)]
            spans[-1] = (3, 0, start, end)
        options.append((progress, spans))
    _, chosen = max(options, key=lambda opt: opt[0])
    ans = run.parse_final_answer(text)
    left, end = last[1:] if has_final else (len(text), len(text))
    return chosen + [(FINAL, int(ans == int(row['answer'])), left, end)]


def token_credit(rows, records, comp, tokenizer):
    # Map the actually sampled IDs, not a re-tokenization of the decoded text.
    @lru_cache(maxsize=1024)
    def piece(token):
        return tokenizer.decode([token], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    ids = comp.tolist()
    adv = torch.zeros(comp.shape, dtype=torch.float32)
    nonzero_by_slot = Counter()
    for group, row in enumerate(rows):
        indices = range(group * run.GROUP_SIZE, (group + 1) * run.GROUP_SIZE)
        samples = [events(records[i]['completion'], row) for i in indices]
        totals, counts = Counter(), Counter()
        for spans in samples:
            for slot, ok, _, _ in spans:
                totals[slot] += ok
                counts[slot] += 1
        for i, spans in zip(indices, samples, strict=True):
            rec = records[i]
            end = rec['gen_tokens']
            visible = ids[i][:end if rec['truncated'] else end-1]
            text = rec['completion']
            chunks = [piece(t) for t in visible]
            if ''.join(chunks) != text:
                # A Unicode character can span multiple byte-level tokens. Derive
                # stable character boundaries directly from decoded prefixes.
                bounds = [0]
                for k in range(1, len(visible)+1):
                    prefix = tokenizer.decode(visible[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    prefix = prefix if text.startswith(prefix) else prefix.rstrip('\ufffd')
                    if not text.startswith(prefix):
                        raise ValueError('Could not align sampled tokens to their decoded trace')
                    bounds.append(len(prefix))
            else:
                bounds = [0]
                for chunk in chunks:
                    bounds.append(bounds[-1]+len(chunk))
            assert bounds[-1] == len(text) and all(a<=b for a,b in zip(bounds,bounds[1:]))
            for slot, ok, left, right in spans:
                value = .5 * (ok - totals[slot]/counts[slot])
                if not value:
                    continue
                indices_hit = [k for k,(a,b) in enumerate(zip(bounds,bounds[1:])) if a < right and b > left]
                if left == right == len(text) and not rec['truncated']:
                    indices_hit = [len(visible)]
                if indices_hit:
                    adv[i, indices_hit] += value
                    nonzero_by_slot[slot] += len(indices_hit)
    return adv.to(comp.device), dict(step_credit_tokens=dict(nonzero_by_slot))


def main(out, control_dir=CONTROL):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    config = json.loads((control_dir/'config.json').read_text())
    for path, digest in config['data_sha256'].items():
        assert run.sha256_file(path) == digest
    train = {r['id']:r for r in run.load_csv('data/train.csv')}
    val = run.load_csv('data/validation.csv')
    by_id = {**train, **{r['id']:r for r in val}}
    panels = {k:[by_id[i] for i in ids] for k,ids in config['panel_ids'].items()}
    log = [json.loads(s) for s in (control_dir/'updates.jsonl').read_text().splitlines()]
    assert len(log) == 8 and all(r['applied'] and set(r['ids']) <= set(config['train_weights']) for r in log)
    model,tok,device,n = run.load_model_and_tokenizer(adapter_path=config['parent'])
    assert n == 540672 and device == config['device'] and device != 'cpu'
    assert config['panel_seed_bases'] == control.PANEL_SEEDS and config['lr'] == run.LR and config['temperature'] == run.TEMPERATURE
    run.write_json(out/'protocol.json',dict(control=str(control_dir),parent=config['parent'],rows=[r['ids'] for r in log],
                   train_seed=config['train_seed'],seed_bases=control.PANEL_SEEDS,holdout_min_gain=control.MIN_HOLDOUT_GAIN,
                   design='center outcomes within each attempted semantic step, .5 weight per step and final, KL unchanged',
                   early_stop='skip full sampled validation if an earlier gate fails'))
    prompts = run.render_rows(tok,[r for rs in panels.values() for r in rs])
    params = [p for name,p in model.named_parameters() if '.lora_A.' in name or '.lora_B.' in name]
    for p in params:
        p.requires_grad_(True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==n
    optimizer = torch.optim.AdamW(params,lr=run.LR,weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min((step+1)/2,1.0))
    scaler = torch.amp.GradScaler(enabled=False)
    run.set_seed(config['train_seed']); applied = signal = 0
    if device=='mps': torch.mps.empty_cache()
    with (out/'updates.jsonl').open('x',buffering=1) as fh:
        for index,old in enumerate(log):
            rows=[train[i] for i in old['ids']]
            result=run.grpo_step(model,tok,device,rows,prompts,optimizer,scheduler,scaler,params,
                                 score=control.score_completion,token_credit=token_credit)
            if index==0 and result['rewards']!=old['rewards']:
                raise ValueError('First on-policy rollout rewards differ from the matched control')
            fh.write(json.dumps(result)+'\n'); applied+=result['applied']
            signal+=sum(v for k,v in result['step_credit_tokens'].items() if k!=FINAL)
            print(f'Update {index+1}/8 applied={result["applied"]}, nonzero step-token credits={result["step_credit_tokens"]}',flush=True)
    if device=='mps': torch.mps.empty_cache()
    parent={'greedy':json.loads((control_dir/'parent/greedy.json').read_text())}; candidate={}
    for k in panels:
        parent[k]=json.loads((control_dir/'parent'/f'{k}.json').read_text())['summary']
    candidate['greedy']=run.evaluate_rows(model,tok,val,run.PROMPT,max_new_tokens=128,batch_size=64)['predictions']
    run.write_json(out/'greedy.json',candidate['greedy'])
    print('Greedy:',sum(r['correct'] for r in candidate['greedy']),'/ 300',flush=True)
    for k in ('continuation_holdout','continuation_train'):
        candidate[k]=control.sample_panel(model,tok,device,k,panels[k],prompts,out)
    failures,new,cut=control.acceptance(parent,candidate,panel_names=('continuation_holdout','continuation_train'))
    if not failures and applied==8 and signal:
        candidate['validation']=control.sample_panel(model,tok,device,'validation',panels['validation'],prompts,out)
        failures,new,cut=control.acceptance(parent,candidate)
    if applied!=8 or not signal:
        failures.append('incomplete_or_no_step_signal')
    checkpoint=config['parent']
    if not failures:
        checkpoint=str(out/'adapter'); model.save_pretrained(checkpoint); tok.save_pretrained(checkpoint)
    result=dict(accepted=not failures,retained=checkpoint,failures=failures,new_misses=new,new_truncations=cut,
                greedy_correct=sum(r['correct'] for r in candidate['greedy']),applied=applied,step_token_signals=signal,
                panels={k:{'candidate':candidate.get(k),'parent':parent[k]} for k in panels},seconds=round(time.monotonic()-start,1))
    run.write_json(out/'result.json',result); print('Verdict:',json.dumps(result),flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--control', type=Path, default=CONTROL, help='Grounded continuation output directory')
    args = ap.parse_args()
    main(args.out, args.control)
