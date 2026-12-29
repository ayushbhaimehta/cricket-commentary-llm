"""Aggregate predictions, fact checks, judge scores, latency and cost into one results table.

    python -m commentary.eval.report

Reads:  data/processed/events_test.jsonl, reports/preds/*.jsonl, reports/bench/*.json,
        reports/gpu/results/{preds,bench}_*.{jsonl,json} (from the Kaggle notebook),
        data/processed/teacher_raw_test.jsonl, reports/judge/*.jsonl
Writes: reports/results.json, reports/eval_report.md, and the RESULTS block in README.md.
Only measured numbers are printed; anything not measured is shown as "n/a" with a reason.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from ..distill.run_distill import teacher_rows
from ..prompt import postprocess, render_event
from .factcheck import check

DATA = Path("data/processed")
REPORTS = Path("reports")

# Reference on-demand prices (USD/h, us-east-1, Linux), cross-checked on third-party trackers Dec 2026:
#   g4dn.xlarge (1x NVIDIA T4, 4 vCPU, 16 GiB): $0.526  - https://calculator.holori.com/aws/ec2/g4dn.xlarge/us-east-1
#   c7a.2xlarge (8 AMD EPYC cores, 16 GiB):      $0.4106 - https://calculator.holori.com/aws/ec2/c7a.2xlarge
GPU_USD_PER_HOUR = 0.526
CPU_USD_PER_HOUR = 0.4106


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()] if p.exists() else []


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def mean_ci(xs: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return (statistics.mean(xs) if xs else float("nan"), float("nan"))
    m = statistics.mean(xs)
    return m, 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))


def collect_systems() -> dict[str, dict]:
    """label -> {"preds": {id: text}, "bench": {...} | None, "kind": ...}"""
    systems: dict[str, dict] = {}
    for p in sorted((REPORTS / "preds").glob("*.jsonl")):
        label = p.stem
        bench_p = REPORTS / "bench" / f"{label}.json"
        systems[label] = {
            "preds": {r["id"]: r["text"] for r in load_jsonl(p)},
            "rows": load_jsonl(p),
            "bench": json.loads(bench_p.read_text()) if bench_p.exists() else None,
            "kind": "cpu",
        }
    gpu = REPORTS / "gpu" / "results"
    for p in sorted(gpu.glob("preds_*.jsonl")):
        label = p.stem.removeprefix("preds_")
        bench_p = gpu / f"bench_{label}.json"
        rows = load_jsonl(p)
        systems[label] = {
            "preds": {r["id"]: postprocess(r["text"]) for r in rows},
            "rows": rows,
            "bench": json.loads(bench_p.read_text()) if bench_p.exists() else None,
            "kind": "gpu",
        }
    # Preferred teacher row: `generate --prompt teacher --label teacher-q4-cpu` (same harness, greedy, sequential).
    # Fallback: the teacher's first attempts from the distillation run (sampled at T=0.55, 2 parallel slots).
    first_attempts = [r for r in teacher_rows(DATA / "teacher_raw_test.jsonl") if r["attempt"] == 0]
    if first_attempts and "teacher-q4-cpu" not in systems:
        lat = [r["latency_ms"] for r in first_attempts if r["latency_ms"]]
        model = first_attempts[0]["teacher"]["model"]
        systems["teacher"] = {
            "preds": {r["id"]: postprocess(r["raw"]) for r in first_attempts},
            "rows": first_attempts,
            "bench": {
                "label": "teacher",
                "engine": f"{model} via local llama.cpp",
                "n": len(lat),
                "sequential": {
                    "latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
                    "latency_ms_p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1) if lat else None,
                    "tokens_per_s_mean": round(statistics.mean(r["output_tokens"] / (r["latency_ms"] / 1000) for r in first_attempts if r["latency_ms"]), 1) if lat else None,
                    "avg_input_tokens": round(statistics.mean(r["input_tokens"] for r in first_attempts), 1),
                    "avg_output_tokens": round(statistics.mean(r["output_tokens"] for r in first_attempts), 1),
                },
            },
            "kind": "cpu",
            "model": model,
        }
    return systems


def cost_per_1k(sys: dict) -> tuple[float | None, str]:
    b = sys.get("bench") or {}
    seq = b.get("sequential") or {}
    rate = GPU_USD_PER_HOUR if sys["kind"] == "gpu" else CPU_USD_PER_HOUR
    inst = "g4dn.xlarge (T4)" if sys["kind"] == "gpu" else "c7a.2xlarge (8 cores)"
    conc = b.get("concurrent")
    if conc and conc.get("requests_per_s"):
        rps, how = conc["requests_per_s"], f"{conc['concurrency']} concurrent clients"
    elif seq.get("latency_ms_mean"):
        rps, how = 1000 / seq["latency_ms_mean"], "sequential"
    else:
        return None, "no throughput measured"
    usd = rate * 1000 / (rps * 3600)
    return usd, f"{inst} at ${rate}/h on-demand / measured {rps:.2f} req/s ({how})"


def evaluate(systems: dict[str, dict], events: dict[str, dict], judge_rows: list[dict]) -> dict[str, dict]:
    judged: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in judge_rows:
        if "accuracy" in r:
            judged[r["system"]][r["id"]] = r
    results = {}
    for label, sys in systems.items():
        ids = [i for i in events if i in sys["preds"]]
        missing = len(events) - len(ids)
        checks = {i: check(events[i], sys["preds"][i]) for i in ids}
        # items with no output at all count as errors (empty output)
        n = len(events)
        fact_err = sum(not c.fact_ok for c in checks.values()) + missing
        detail_err = sum(not c.detail_ok for c in checks.values())
        cats = Counter()
        by_outcome: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for i, c in checks.items():
            for e in set(x.split(":")[0] for x in c.errors):
                cats[e] += 1
            o = events[i]["delivery"]["outcome"]
            by_outcome[o][0] += int(not c.fact_ok)
            by_outcome[o][1] += 1
        j = judged.get(label, {})
        acc = [r["accuracy"] for r in j.values()]
        sty = [r["style"] for r in j.values()]
        cost, cost_note = cost_per_1k(sys)
        seq = (sys.get("bench") or {}).get("sequential") or {}
        words = [len(t.split()) for t in sys["preds"].values()]
        results[label] = {
            "n": n,
            "missing_outputs": missing,
            "fact_error_rate": fact_err / n,
            "fact_error_ci95": wilson(fact_err, n),
            "fact_errors_by_category": {k: cats[k] / n for k in ("runs", "boundary", "wicket")},
            "detail_error_rate": detail_err / n,
            "fact_error_rate_by_outcome": {o: v[0] / v[1] for o, v in sorted(by_outcome.items())},
            "judge_n": len(acc),
            "judge_accuracy": mean_ci(acc) if acc else None,
            "judge_style": mean_ci(sty) if sty else None,
            "latency_ms_p50": seq.get("latency_ms_p50"),
            "latency_ms_p95": seq.get("latency_ms_p95"),
            "tokens_per_s": seq.get("decode_tokens_per_s_mean") or seq.get("tokens_per_s_mean"),
            "tokens_per_s_kind": "decode" if seq.get("decode_tokens_per_s_mean") else "end-to-end",
            "avg_words": round(statistics.mean(words), 1) if words else None,
            "distinct_line_ratio": round(len(set(sys["preds"].values())) / max(1, len(sys["preds"])), 3),
            "cost_per_1k_usd": cost,
            "cost_note": cost_note,
            "engine": (sys.get("bench") or {}).get("engine"),
            "hardware": (sys.get("bench") or {}).get("hardware") or (sys.get("bench") or {}).get("gpu"),
            "concurrent": (sys.get("bench") or {}).get("concurrent"),
        }
    return results


ORDER = ["base-q4-cpu", "base-q4-cpu-teacherprompt", "ft-q4-cpu", "ft-v2-q4-cpu", "base-fp16-vllm-t4", "ft-fp16-vllm-t4", "ft-v2-fp16-vllm-t4", "teacher-q4-cpu", "teacher"]
NAMES = {
    "teacher-q4-cpu": "Teacher Gemma 4 E4B (Q4_0, CPU, full style-guide prompt)",
    "base-q4-cpu-teacherprompt": "Base Qwen3-4B + full style-guide prompt (Q4_K_M, CPU)",
    "base-q4-cpu": "Base Qwen3-4B (Q4_K_M, CPU)",
    "ft-q4-cpu": "**Fine-tuned Qwen3-4B (Q4_K_M, CPU)**",
    "base-fp16-vllm-t4": "Base Qwen3-4B (fp16, vLLM, T4)",
    "ft-fp16-vllm-t4": "Fine-tuned Qwen3-4B (fp16, vLLM, T4)",
    "ft-v2-q4-cpu": "**Fine-tuned v2 Qwen3-4B (Q4_K_M, CPU)**",
    "ft-v2-fp16-vllm-t4": "Fine-tuned v2 Qwen3-4B (fp16, vLLM, T4)",
}


def fmt(x, spec: str, na: str = "n/a") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return na
    return format(x, spec)


def has_judge(results: dict[str, dict]) -> bool:
    return any(r["judge_accuracy"] or r["judge_style"] for r in results.values())


def table(results: dict[str, dict], teacher_model: str | None) -> str:
    judged = has_judge(results)  # judge columns only when a judge run exists, never a column of "n/a"
    cols = ["System", "Fact-error rate (runs/boundary/wicket)"] + (["Judge accuracy (1-5)", "Judge style (1-5)"] if judged else [])
    cols += ["p50 / p95 latency", "Tokens/s", "Cost per 1K requests"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    lines = []
    for label in sorted(results, key=lambda k: ORDER.index(k) if k in ORDER else 99):
        r = results[label]
        name = NAMES.get(label, f"Teacher ({teacher_model}, CPU)" if label == "teacher" else label)
        lo, hi = r["fact_error_ci95"]
        cells = [name, f"{100 * r['fact_error_rate']:.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f})"]
        if judged:
            cells.append(f"{r['judge_accuracy'][0]:.2f} ± {r['judge_accuracy'][1]:.2f}" if r["judge_accuracy"] else "n/a")
            cells.append(f"{r['judge_style'][0]:.2f} ± {r['judge_style'][1]:.2f}" if r["judge_style"] else "n/a")
        cells.append(f"{fmt(r['latency_ms_p50'], '.0f')} / {fmt(r['latency_ms_p95'], '.0f')} ms")
        cells.append(fmt(r["tokens_per_s"], ".1f"))
        cells.append(f"${r['cost_per_1k_usd']:.3f}" if r["cost_per_1k_usd"] is not None else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def write_report(results: dict[str, dict], systems: dict[str, dict], events: dict[str, dict], extras: dict) -> str:
    teacher_model = systems.get("teacher", {}).get("model")
    md = [f"# Evaluation report\n\n_Generated {date.today().isoformat()} by `python -m commentary.eval.report`. Every number below is computed from files in `reports/` and `data/processed/`._\n"]
    md.append(f"Held-out test set: **{len(events)} deliveries** from matches never seen in training (split by match). Outcomes are stratified (see `data/processed/events_stats.json`).\n")
    md.append("## Results\n\n" + table(results, teacher_model))
    md.append(
        "\n**How to read this.** Fact-error rate = share of lines whose runs / boundary / wicket claims disagree with the event, per the rule-based checker "
        "(`src/commentary/eval/factcheck.py`); missing outputs count as errors. "
        + ("Judge = blind pointwise LLM grading (`src/commentary/eval/judge.py`), mean ± 95% CI. " if has_judge(results) else "The LLM judge (`src/commentary/eval/judge.py`) was not run for this report. ")
        + "Latency is end-to-end per request over HTTP, measured sequentially. Tokens/s is llama.cpp decode speed for CPU rows and output tokens / request time elsewhere. "
        "Cost per 1K requests: API rows use measured tokens x list price; self-hosted rows use the hourly price of a comparable cloud instance divided by measured throughput "
        "(on your own PC the marginal cost is electricity only).\n"
    )
    md.append("\n## Cost model details\n")
    for label, r in results.items():
        md.append(f"- `{label}`: {r['cost_note']}")
    md.append("\n\n## Error breakdown\n\n| System | runs | boundary | wicket | invented detail (e.g. speed) | distinct lines | avg words |\n|---|---|---|---|---|---|---|")
    for label, r in results.items():
        c = r["fact_errors_by_category"]
        md.append(f"| {label} | {100 * c['runs']:.1f}% | {100 * c['boundary']:.1f}% | {100 * c['wicket']:.1f}% | {100 * r['detail_error_rate']:.1f}% | {r['distinct_line_ratio']:.3f} | {r['avg_words']} |")
    outcomes = sorted({o for r in results.values() for o in r["fact_error_rate_by_outcome"]})
    md.append("\n\n## Fact-error rate by outcome\n\n| System | " + " | ".join(outcomes) + " |\n|---|" + "---|" * len(outcomes))
    for label, r in results.items():
        md.append(f"| {label} | " + " | ".join(f"{100 * r['fact_error_rate_by_outcome'].get(o, float('nan')):.0f}%" for o in outcomes) + " |")
    if extras.get("checker_precision"):
        cp = extras["checker_precision"]
        md.append(f"\n\n## Fact-checker validation\n\nOn {cp['n']} hand-labelled lines the checker agreed with the human label {100 * cp['agreement']:.1f}% of the time (precision on flagged errors {100 * cp['precision']:.1f}%, recall {100 * cp['recall']:.1f}%).")
    md.append("\n\n## Side-by-side examples (first test item per outcome)\n")
    seen = set()
    for i, ev in events.items():
        o = ev["delivery"]["outcome"]
        if o in seen:
            continue
        seen.add(o)
        md.append(f"\n**{o}**\n```\n{render_event(ev)}\n```")
        for label in sorted(systems, key=lambda k: ORDER.index(k) if k in ORDER else 99):
            t = systems[label]["preds"].get(i, "(missing)")
            ok = "OK " if check(ev, t).fact_ok else "ERR"
            md.append(f"- {ok} `{label}`: {t}")
    md.append(
        "\n\n## Methodology and caveats\n"
        "- Speed / line / length / shot are synthetic (Cricsheet does not record them); see README \"Data\". Results measure faithfulness to the event, not to real footage.\n"
        "- The teacher row is the teacher's first attempt with its full style-guide prompt (~700 tokens); students use a ~60-token prompt.\n"
        "- Blind spot: the event (contract v1) does not say who was dismissed or whether a 4/6 was all run / overthrows, so the checker cannot "
        "catch a line that names the striker when the non-striker was run out. 6 of the 600 test events are such run-outs. "
        "Measured consequence and fix: `docs/ITERATION2.md`.\n"
        "- If the judge model is from the same family as the teacher, it may favour the teacher's style (self-preference bias); this makes 'fine-tuned ≈ teacher' a conservative claim.\n"
        "- CPU cost uses a cloud instance as a stand-in for the local machine; the local machine's measured throughput is used as a proxy.\n"
    )
    return "\n".join(md) + "\n"


def update_readme(table_md: str) -> None:
    p = Path("README.md")
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    new = re.sub(r"(<!-- RESULTS:START -->\n).*?(\n<!-- RESULTS:END -->)", lambda m: m.group(1) + table_md.strip() + m.group(2), text, flags=re.S)
    p.write_text(new, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-readme", action="store_true")
    args = ap.parse_args()
    events = {r["id"]: r["event"] for r in load_jsonl(DATA / "events_test.jsonl")}
    systems = collect_systems()
    judge_rows = [r for p in sorted((REPORTS / "judge").glob("*.jsonl")) for r in load_jsonl(p)]
    extras = {}
    cp = REPORTS / "checker_validation.json"
    if cp.exists():
        extras["checker_precision"] = json.loads(cp.read_text())
    results = evaluate(systems, events, judge_rows)
    (REPORTS / "results.json").write_text(json.dumps(results, indent=2, default=str))
    report = write_report(results, systems, events, extras)
    (REPORTS / "eval_report.md").write_text(report, encoding="utf-8")
    if not args.no_readme:
        update_readme(table(results, systems.get("teacher", {}).get("model")))
    print(table(results, systems.get("teacher", {}).get("model")))


if __name__ == "__main__":
    main()
