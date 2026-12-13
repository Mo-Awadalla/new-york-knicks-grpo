"""Offline arithmetic diagnostics only. Never train, generate test predictions, or submit."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import operator
from pathlib import Path
import re
import time

from scripts import run_adaptive_grpo as run

ROOT = Path("artifacts/adaptive_grpo_20261209_132510")
BINARY = re.compile(r"(-?\d+)\s*([+*\-])\s*(-?\d+)\s*=\s*(-?\d+)\s*=?")
ADD = re.compile(r"^\s*(-?\d+)\s*\+\s*(-?\d+)\s*=\s*(-?\d+)", re.M)
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def column_chain(a, op, b):
    if min(a, b) < 0 or (op == "-" and a < b):
        return []
    columns = []
    incoming = 0
    for place in range(max(len(str(a)), len(str(b)))):
        x, y = a % 10, b % 10
        if op == "+":
            incoming = int(x + y + incoming >= 10)
        else:
            incoming = int(x < y + incoming)
        if incoming:
            columns.append(place)
        a, b = a // 10, b // 10
    return columns


def first_arithmetic_error(completion):
    for line in completion.splitlines():
        if line.strip().startswith("FINAL:"):
            break
        parts = line.split("=")
        if len(parts) < 2:
            continue
        for left, right in zip(parts, parts[1:]):
            try:
                expected = run.integer_expression(left.strip())
                actual = run.integer_expression(right.strip())
            except (SyntaxError, ValueError):
                continue
            if actual == expected:
                continue
            error = dict(line=line.strip(), expected=expected, actual=actual, delta=actual - expected)
            simple = BINARY.fullmatch(f"{left.strip()} = {right.strip()}")
            if simple is None:
                return dict(error, kind="compound_equation")
            a, op, b, _ = simple.groups()
            a, b = int(a), int(b)
            magnitude = abs(actual - expected)
            place = len(str(magnitude)) - 1
            error["place"] = place if 10**place == magnitude else None
            if op == "*":
                kind = "one_digit_factor_product" if min(abs(a), abs(b)) < 10 else "other_product"
            else:
                kind = "addition" if op == "+" else "subtraction"
                error["carry_or_borrow_out_of"] = column_chain(a, op, b)
            return dict(error, kind=kind, operands=[a, b], op=op)
    return None


def row(identifier, expression, label):
    return dict(id=identifier, expression=expression, answer=str(label))


def order_rows(excluded):
    # Both orders of 1..9, plus one-digit-by-two-digit neighbors of the observed miss.
    pairs = [(a, b) for a in range(1, 10) for b in range(a + 1, 10)]
    pairs += [(a, b) for a in range(50, 60) for b in range(3, 10)]
    items = []
    for a, b in pairs:
        expressions = (f"{a} * {b}", f"{b} * {a}")
        if not any(e in excluded for e in expressions):
            items.extend(row(e, e, a * b) for e in expressions)
    return items


def prefill_case(completion, true_parts, written_parts):
    m = ADD.search(completion)
    answer = run.parse_final_answer(completion)
    true_sum, written_sum = sum(true_parts), sum(written_parts)
    if m is None:
        next_sum = "unobserved"
        operands = None
    else:
        a, b, total = map(int, m.groups())
        next_sum = ("both" if total == true_sum == written_sum else "written" if total == written_sum
                    else "true" if total == true_sum else "other")
        operands = ("both" if sorted((a, b)) == sorted(true_parts) == sorted(written_parts)
                    else "written" if sorted((a, b)) == sorted(written_parts)
                    else "true" if sorted((a, b)) == sorted(true_parts) else "other")
    return dict(sum=next_sum, sum_operands=operands, answer=answer)


def install_sampler(model, tokenizer, device, *, count, temperature):
    run.GROUP_SIZE = count
    run.TEMPERATURE = temperature

    def sample(rows, prompts, seed, cap):
        run.set_seed(seed)
        records = run.generate_group(model, tokenizer, device, rows, prompts, cap)[0]
        assert len(records) == len(rows) * count and all(r["gen_tokens"] <= cap for r in records)
        return records

    return sample


def sweep(model, tokenizer, device, train, dest, batch):
    folder = dest / "sweep_batches"
    folder.mkdir(exist_ok=True)
    sampler = install_sampler(model, tokenizer, device, count=8, temperature=0.8)
    ordered = sorted(train, key=lambda r: (run.template_of(r['expression']), r['id']))
    prompts = run.render_rows(tokenizer, ordered)
    rows_per_batch = batch // 8
    kinds, places, product_rows, product_errors, visible, scores = Counter(), Counter(), {}, Counter(), set(), Counter()
    arithmetic_columns = Counter()
    by_family = {}
    target_errors, subtraction_deltas = Counter(), Counter()
    total = Counter()
    limits = {r["id"]: r for r in train}
    start = time.monotonic()
    for index, offset in enumerate(range(0, len(ordered), rows_per_batch)):
        chunk = ordered[offset:offset + rows_per_batch]
        path = folder / f"{index:04d}.json"
        expected = [r["id"] for r in chunk for _ in range(8)]
        if path.exists():
            records = json.loads(path.read_text())
        else:
            records = sampler(chunk, prompts, 8300 + index, 96)
            run.write_json(path, records)
        assert [r["id"] for r in records] == expected
        for r in records:
            total["n"] += 1
            scores[r["id"]] += r["correct"]
            total["correct"] += r["correct"]
            total["truncated"] += r["truncated"]
            total["correct_inconsistent"] += r["correct"] and not r["consistent"]
            expression = limits[r["id"]]["expression"]
            family = run.template_of(expression)
            if family not in by_family:
                by_family[family] = Counter(n=0, correct=0, correct_inconsistent=0)
            counts = by_family[family]
            counts["n"] += 1
            counts["correct"] += r["correct"]
            counts["correct_inconsistent"] += r["correct"] and not r["consistent"]
            if r["correct"] and r["consistent"]:
                continue
            error = first_arithmetic_error(r["completion"])
            kind = error["kind"] if error else "no_false_equation_detected"
            kinds[("correct_inconsistent" if r["correct"] else "wrong_final", kind)] += 1
            if family == run.TARGET and not r["correct"]:
                target_errors[kind] += 1
                if kind == "subtraction":
                    a, b, c = map(int, re.findall(r"\d+", expression))
                    subtraction_deltas[str(abs(error["delta"]))] += 1
                    subtraction_deltas["no_borrow"] += not error["carry_or_borrow_out_of"]
                    subtraction_deltas["correct_operands"] += error["operands"] == [a * b, c]
            if error is None:
                continue
            if error.get("place") is not None:
                places[f"{kind}:{error['place']}"] += 1
            if "carry_or_borrow_out_of" in error:
                chain = ",".join(map(str, error["carry_or_borrow_out_of"])) or "none"
                arithmetic_columns[f"{kind}:carry_or_borrow_out_of={chain}"] += 1
            if error.get("op") == "*" and not r["correct"]:
                a, b = error["operands"]
                key = f"{a} * {b}"
                if limits[r["id"]]["expression"] != key:
                    product_errors[key] += 1
                    product_rows.setdefault(key, set()).add(r["id"])
            visible.add(r["id"])
        if index % 8 == 0 or offset + len(chunk) == len(ordered):
            print(f"Sweep: {offset + len(chunk)}/{len(ordered)} rows in {time.monotonic()-start:.0f}s", flush=True)
    assert len(scores) == 1800 and total['n'] == 14400
    result = dict(totals=dict(total), distribution=dict(Counter(scores.values())),
                  by_family=by_family, multiply_subtract_errors=target_errors,
                  multiply_subtract_subtractions=subtraction_deltas,
                  failure_classes={f"{outcome}:{kind}": n for (outcome, kind), n in kinds.items()},
                  place_value_shifts=dict(places), arithmetic_columns=dict(arithmetic_columns), affected_trace_rows=len(visible),
                  worst_rows=[dict(id=i, expression=limits[i]["expression"], correct=k) for i, k in sorted(scores.items(), key=lambda item: item[1]) if k < 8],
                  context_products=[dict(expression=e, bad_completions=n, train_ids=sorted(product_rows[e])) for e, n in product_errors.most_common()])
    run.write_json(dest / "sweep.json", result)
    return result


def score_orders(model, tokenizer, device, items, batch):
    sample = install_sampler(model, tokenizer, device, count=8, temperature=0.7)
    prompts = run.render_rows(tokenizer, items)
    result = {}
    per_batch = batch // 8
    for start in range(0, len(items), per_batch):
        chunk = items[start:start + per_batch]
        records = sample(chunk, prompts, 8910 + start, 96)
        result.update({r['id']: run.summarize(records[i*8:(i+1)*8]) for i, r in enumerate(chunk)})
        if (start // per_batch) % 4 == 0 or start + len(chunk) == len(items):
            print(f'Order progress: {start + len(chunk)}/{len(items)} expressions', flush=True)
    return result


def prefill(model, tokenizer, device, excluded, dest):
    anchors = [(57, 79, 22), (56, 73, 41), (48, 64, 67), (52, 59, 93)]
    sample = install_sampler(model, tokenizer, device, count=16, temperature=0.7)
    results = []
    for a, b, sub in anchors:
        expression = f"{a} * {b} - {sub}"
        assert expression not in excluded
        tens, units = divmod(b, 10)
        true = a * tens * 10, a * units
        items = [row(str(delta), expression, sum(true) - sub) for delta in (0, -100, 100)]
        base = run.render_rows(tokenizer, items)
        prompts = {r['id']: base[r['id']] + f"{a} * {tens * 10} = {true[0]+int(r['id'])}\n{a} * {units} = {true[1]}\n" for r in items}
        sampled = sample(items, prompts, 9122, 96)
        for r in items:
            delta = int(r['id'])
            written = true[0] + delta, true[1]
            cases = [dict(completion=x['completion'], **prefill_case(x['completion'], true, written)) for x in sampled if x['id'] == r['id']]
            results.append(dict(expression=expression, delta=delta, true_sum=sum(true), written_sum=sum(written),
                                sum_counts=dict(Counter(c['sum'] for c in cases)), true_final=sum(c['answer']==sum(true)-sub for c in cases),
                                written_final=sum(c['answer']==sum(written)-sub for c in cases), samples=cases))
    run.write_json(dest / 'prefill.json', results)
    print('Prefill complete: 12 conditions × 16 samples', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch', type=int, default=64, choices=(32, 64))
    source = ap.add_mutually_exclusive_group()
    source.add_argument('--run', type=Path, default=ROOT, help='Adaptive run directory holding result.json')
    source.add_argument('--adapter', type=Path, help='Use a packaged LoRA checkpoint directly')
    ap.add_argument('--phase', choices=('all', 'prefill', 'orders', 'sweep'), default='all')
    args = ap.parse_args()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    retained = str(args.adapter) if args.adapter else json.loads((args.run/'result.json').read_text())['retained_adapter']
    train = run.load_csv('data/train.csv')
    validation = run.load_csv('data/validation.csv')
    test_expressions = {r['expression'] for r in run.load_csv('data/test.csv')}
    supplied = {r['expression'] for r in train + validation} | test_expressions
    items = order_rows(supplied)
    config = dict(adapter=retained, batch=args.batch, train_sha=run.sha256_file('data/train.csv'), order_expressions=[r['expression'] for r in items])
    cfg = dest/'config.json'
    if cfg.exists():
        assert json.loads(cfg.read_text()) == config
    else:
        run.write_json(cfg, config)
    model, tok, device, params = run.load_model_and_tokenizer(adapter_path=retained)
    assert params == 540672 and device != 'cpu'
    if args.phase == 'prefill':
        if not (dest/'prefill.json').exists():
            prefill(model, tok, device, test_expressions, dest)
        return
    orders = dest / 'orders.json'
    if args.phase in ('all', 'orders') and not orders.exists():
        adapted = score_orders(model, tok, device, items, args.batch)
        with model.disable_adapter():
            frozen = score_orders(model, tok, device, items, args.batch)
        pairs = [dict(expressions=[r['expression'] for r in items[i:i+2]],
                      retained=[adapted[r['id']]['correct'] for r in items[i:i+2]], frozen=[frozen[r['id']]['correct'] for r in items[i:i+2]])
                 for i in range(0, len(items), 2)]
        run.write_json(orders, dict(samples_per_order=8, pairs=pairs))
        print(f'Order diagnostics complete: {len(pairs)} pairs', flush=True)
    if args.phase == 'orders':
        return
    scan = dest / 'sweep.json'
    scan_result = json.loads(scan.read_text()) if scan.exists() else sweep(model, tok, device, train, dest, args.batch)
    context = dest / 'context.json'
    if not context.exists():
        probes = [p for p in scan_result['context_products'] if p['expression'] not in test_expressions][:16]
        if probes:
            rows = [row(p['expression'], p['expression'], run.integer_expression(p['expression'])) for p in probes]
            standalone = score_orders(model, tok, device, rows, args.batch)
            run.write_json(context, [dict(**p, standalone=standalone[p['expression']]) for p in probes])
        else:
            run.write_json(context, [])
    if args.phase == 'all' and not (dest/'prefill.json').exists():
        prefill(model, tok, device, test_expressions, dest)


if __name__ == '__main__':
    main()
