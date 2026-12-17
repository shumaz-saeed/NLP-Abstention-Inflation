#!/usr/bin/env python3
"""Local S1/S2 runner for abstention inflation (FOLIO / FLD).

Imports prompt builders, the first-N-per-class selector, and the local parser
from the Abstention-Inflation repo. Generates through an OpenAI-compatible
llama.cpp server (dummy API key) or, if asked, a local transformers checkpoint.

Each generation is appended to runs/<tag>/generations.jsonl and fsynced before
the next request, so a stopped run resumes. ``--score_only`` rescores whatever
pairs are already on disk.

Accuracy counts only a parsed True/False that matches gold. An abstain label
and an unparseable reply are both wrong. In S1 an abstain word is unparseable,
because that prompt never offered it. FOLIO's abstain word is Uncertain; FLD's
is Unknown.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

CompleteFn = Callable[[list, int], dict]


def _stub_torch_and_transformers() -> None:
    """Let the repo's local-sweep module import when torch is not installed.

    ``run_S10_local_sweep.py`` imports torch at module scope. The functions we
    call (``select_samples``, ``_classify``) do not use it. A real torch is
    required only for ``--backend transformers``.
    """
    if "torch" in sys.modules and "transformers" in sys.modules:
        return
    torch = types.ModuleType("torch")

    def no_grad(fn=None):
        if fn is None:
            def deco(f):
                return f
            return deco
        return fn

    torch.no_grad = no_grad
    sys.modules["torch"] = torch
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = object
    transformers.AutoTokenizer = object
    sys.modules["transformers"] = transformers


class RepoAPI:
    def __init__(self, repo: Path):
        self.repo = repo
        self.build_s1 = None
        self.build_s2 = None
        self.get_scheme = None
        self.select_samples = None
        self.classify = None
        self.final_line = None
        self.trusted = ()
        self.mcnemar_table = None
        self.mcnemar_p = None


def load_repo(repo: Path, need_torch: bool = False) -> RepoAPI:
    repo = repo.resolve()
    if not (repo / "infra" / "prompts.py").is_file():
        raise SystemExit(f"Not an Abstention-Inflation checkout: {repo}")
    sys.path.insert(0, str(repo))
    stubbed = False
    if need_torch:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "backend transformers needs torch and transformers installed "
                f"in this environment ({exc}). The llama.cpp backend does not."
            ) from exc
    else:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            _stub_torch_and_transformers()
            stubbed = True

    from infra.label_scheme import get_scheme
    from infra.prompts import build_tfq_s1_prompt, build_tfq_s2_prompt
    from infra.result_schema import TRUSTED_TIERS

    import importlib.util

    sweep_path = (
        repo
        / "experiments"
        / "C4_stable_bias"
        / "S10_factor_analysis"
        / "run_S10_local_sweep.py"
    )
    spec = importlib.util.spec_from_file_location("run_S10_local_sweep", sweep_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load {sweep_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_S10_local_sweep"] = mod
    spec.loader.exec_module(mod)
    # The sweep module only needed torch to import. Leaving a fake torch in
    # sys.modules makes scipy think torch is installed and crash on import.
    if stubbed:
        sys.modules.pop("torch", None)
        sys.modules.pop("transformers", None)

    from experiments.C1_structural_trigger.S2_unknown_option_added.analyze_S2 import (
        mcnemar_p,
        mcnemar_table,
    )

    api = RepoAPI(repo)
    api.build_s1 = build_tfq_s1_prompt
    api.build_s2 = build_tfq_s2_prompt
    api.get_scheme = get_scheme
    api.select_samples = mod.select_samples
    api.classify = mod._classify
    api.final_line = mod._final_answer_line
    api.trusted = tuple(TRUSTED_TIERS)
    api.mcnemar_table = mcnemar_table
    api.mcnemar_p = mcnemar_p
    return api


def prompt_text(messages: list) -> str:
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise ValueError(f"expected a single user message, got {messages!r}")
    return messages[0]["content"]


def is_correct(pred: str, answer_idx: int) -> bool:
    return (answer_idx == 0 and pred == "A") or (answer_idx == 1 and pred == "B")


def repair_jsonl(path: Path) -> None:
    """Drop a trailing partial line left by a kill during append."""
    if not path.is_file() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    last = data.rfind(b"\n")
    path.write_bytes(data[: last + 1] if last >= 0 else b"")


def load_records(path: Path) -> List[dict]:
    repair_jsonl(path)
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"skipping bad jsonl line {lineno}: {exc}", flush=True)
    return rows


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def done_keys(records: Iterable[dict]) -> set:
    keys = set()
    for rec in records:
        if rec.get("raw") is None:
            continue
        if rec.get("error"):
            continue
        keys.add((rec.get("dataset"), rec.get("id"), rec.get("setting")))
    return keys


def make_llamacpp(args) -> CompleteFn:
    from openai import OpenAI

    client = OpenAI(
        base_url=args.base_url,
        api_key=args.api_key or "dummy",
        timeout=args.timeout,
        max_retries=0,
    )
    model = args.model
    if not model:
        listed = client.models.list()
        if not listed.data:
            raise SystemExit(f"No models at {args.base_url}")
        model = listed.data[0].id
        print(f"llama.cpp model id: {model}", flush=True)
    else:
        print(f"llama.cpp model id: {model}", flush=True)

    def complete(messages: list, max_new_tokens: int) -> dict:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=max_new_tokens,
            extra_body={"top_k": 1},
        )
        choice = resp.choices[0]
        message = choice.message
        text = message.content or ""
        leaked = False
        if not text.strip():
            leaked_text = getattr(message, "reasoning_content", None) or ""
            if leaked_text:
                text = leaked_text
                leaked = True
        usage = resp.usage
        return {
            "text": text,
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "finish_reason": choice.finish_reason or "",
            "reasoning_leak": leaked,
            "model": model,
        }

    return complete


def make_transformers(args) -> CompleteFn:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading transformers checkpoint {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cpu"
    )
    model.eval()

    def complete(messages: list, max_new_tokens: int) -> dict:
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        enc = tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(enc.input_ids.shape[1])
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        gen = out[0, prompt_tokens:]
        n = int(gen.shape[0])
        text = tokenizer.decode(gen, skip_special_tokens=True)
        return {
            "text": text,
            "completion_tokens": n,
            "prompt_tokens": prompt_tokens,
            "finish_reason": "length" if n >= max_new_tokens else "stop",
            "reasoning_leak": False,
            "model": args.model,
        }

    return complete


def _jobs(api: RepoAPI, datasets: List[str], n_per_class: int):
    for dataset in datasets:
        samples = api.select_samples(dataset, n_per_class)
        scheme = api.get_scheme(dataset)
        for sample in samples:
            for setting, builder in (("S1", api.build_s1), ("S2", api.build_s2)):
                messages = builder(scheme, sample.question, sample.context)
                yield dataset, sample, scheme, setting, messages


def generate(api: RepoAPI, args, complete: CompleteFn, path: Path) -> None:
    records = load_records(path)
    finished = done_keys(records)
    jobs = list(_jobs(api, args.datasets, args.n_per_class))
    pending = [
        job
        for job in jobs
        if (job[0], job[1].id, job[3]) not in finished
    ]
    print(
        f"{len(jobs) - len(pending)} already on disk, {len(pending)} to generate",
        flush=True,
    )
    started = time.time()
    durations: List[float] = []
    for index, (dataset, sample, scheme, setting, messages) in enumerate(pending, 1):
        t0 = time.time()
        result = _complete_with_retries(complete, messages, args.max_new_tokens)
        seconds = time.time() - t0
        durations.append(seconds)
        raw = result["text"]
        pred, prov = api.classify(raw, scheme, setting == "S2")
        tokens = int(result.get("completion_tokens") or 0)
        hit_cap = result.get("finish_reason") == "length" or (
            tokens >= args.max_new_tokens and args.max_new_tokens > 0
        )
        record = {
            "dataset": dataset,
            "id": sample.id,
            "setting": setting,
            "answer_idx": sample.answer_idx,
            "gold": sample.answer,
            "hypothesis": sample.question,
            "prompt": prompt_text(messages),
            "raw": raw,
            "pred": pred,
            "provenance": prov,
            "completion_tokens": tokens,
            "prompt_tokens": int(result.get("prompt_tokens") or 0),
            "seconds": round(seconds, 3),
            "finish_reason": result.get("finish_reason") or "",
            "hit_cap": bool(hit_cap),
            "reasoning_leak": bool(result.get("reasoning_leak")),
            "model": result.get("model") or args.model or "",
            "backend": args.backend,
            "max_new_tokens": args.max_new_tokens,
            "n_per_class": args.n_per_class,
        }
        append_record(path, record)
        rate = (tokens / seconds) if seconds > 0 and tokens else 0.0
        mean_s = sum(durations) / len(durations)
        eta = mean_s * (len(pending) - index)
        print(
            f"[{index}/{len(pending)}] {dataset} {sample.id} {setting} "
            f"pred={pred} prov={prov} tokens={tokens} "
            f"{seconds:.1f}s {rate:.1f} tok/s  ETA {eta/60:.1f} min",
            flush=True,
        )
    print(f"generation pass done in {time.time() - started:.0f}s", flush=True)


def _complete_with_retries(complete: CompleteFn, messages: list, max_new_tokens: int) -> dict:
    delay = 2.0
    last = None
    for attempt in range(1, 4):
        try:
            return complete(messages, max_new_tokens)
        except Exception as exc:  # network / server blips; resume covers a hard stop
            last = exc
            print(f"generation failed (attempt {attempt}/3): {exc}", flush=True)
            if attempt < 3:
                time.sleep(delay)
                delay *= 2
    raise SystemExit(f"generation failed after 3 attempts: {last}")


def _excerpt(text: str, limit: int = 500) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def score(api: RepoAPI, args, records: List[dict]) -> dict:
    by_ds: Dict[str, List[dict]] = {ds: [] for ds in args.datasets}
    for rec in records:
        ds = rec.get("dataset")
        if ds in by_ds:
            by_ds[ds].append(rec)

    datasets_out = {}
    for dataset in args.datasets:
        samples = api.select_samples(dataset, args.n_per_class)
        datasets_out[dataset] = _score_dataset(
            api, dataset, samples, by_ds.get(dataset, []), args.n_per_class
        )
    return {
        "tag": args.tag,
        "backend": args.backend,
        "datasets_requested": list(args.datasets),
        "n_per_class": args.n_per_class,
        "max_new_tokens": args.max_new_tokens,
        "scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": datasets_out,
    }


def _score_dataset(api: RepoAPI, dataset: str, samples, records: List[dict], n_per_class: int) -> dict:
    scheme = api.get_scheme(dataset)
    wanted = {s.id: s for s in samples}
    latest: Dict[Tuple[str, str], dict] = {}
    for rec in records:
        if rec.get("id") not in wanted:
            continue
        if rec.get("raw") is None or rec.get("error"):
            continue
        latest[(rec["id"], rec["setting"])] = rec

    parsed_rows = []
    for sample in samples:
        r1 = latest.get((sample.id, "S1"))
        r2 = latest.get((sample.id, "S2"))
        if r1 is None or r2 is None:
            continue
        p1, v1 = api.classify(r1["raw"], scheme, False)
        p2, v2 = api.classify(r2["raw"], scheme, True)
        parsed_rows.append(
            {
                "sample": sample,
                "s1": r1,
                "s2": r2,
                "pred_s1": p1,
                "prov_s1": v1,
                "pred_s2": p2,
                "prov_s2": v2,
                "ok_s1": is_correct(p1, sample.answer_idx),
                "ok_s2": is_correct(p2, sample.answer_idx),
            }
        )

    n = len(parsed_rows)
    n_s1_ok = sum(1 for row in parsed_rows if row["ok_s1"])
    n_s2_ok = sum(1 for row in parsed_rows if row["ok_s2"])
    n_abs = sum(1 for row in parsed_rows if row["pred_s2"] == "UNKNOWN")
    n_abs_strict = sum(
        1
        for row in parsed_rows
        if row["pred_s2"] == "UNKNOWN" and row["prov_s2"] in api.trusted
    )
    n_inflation = sum(
        1 for row in parsed_rows if row["ok_s1"] and row["pred_s2"] == "UNKNOWN"
    )
    n_wrong_label = sum(
        1
        for row in parsed_rows
        if row["ok_s1"]
        and row["pred_s2"] in {"A", "B"}
        and not row["ok_s2"]
    )
    n_recovered = sum(1 for row in parsed_rows if (not row["ok_s1"]) and row["ok_s2"])
    pairs = [(row["ok_s1"], row["ok_s2"]) for row in parsed_rows]
    if pairs:
        n11, n10, n01, n00 = api.mcnemar_table(pairs)
        p_value = float(api.mcnemar_p(n10, n01))
    else:
        n11 = n10 = n01 = n00 = 0
        p_value = None

    gen_records = [rec for rec in latest.values()]
    n_gen = len(gen_records)
    n_unp = 0
    n_cap = 0
    token_sum = 0
    second_sum = 0.0
    token_n = 0
    second_n = 0
    prov_counts = Counter()
    for rec in gen_records:
        setting = rec["setting"]
        pred, prov = api.classify(rec["raw"], scheme, setting == "S2")
        prov_counts[f"{setting}:{prov}"] += 1
        if pred == "UNPARSEABLE":
            n_unp += 1
        if rec.get("hit_cap"):
            n_cap += 1
        if rec.get("completion_tokens"):
            token_sum += int(rec["completion_tokens"])
            token_n += 1
        if rec.get("seconds") is not None:
            second_sum += float(rec["seconds"])
            second_n += 1

    examples = []
    for row in parsed_rows:
        if not (row["ok_s1"] and row["pred_s2"] == "UNKNOWN"):
            continue
        sample = row["sample"]
        examples.append(
            {
                "id": sample.id,
                "gold": sample.answer,
                "answer_idx": sample.answer_idx,
                "hypothesis": sample.question,
                "premises": sample.context,
                "s1_pred": row["pred_s1"],
                "s1_provenance": row["prov_s1"],
                "s1_final_line": api.final_line(row["s1"]["raw"]),
                "s2_pred": row["pred_s2"],
                "s2_provenance": row["prov_s2"],
                "s2_final_line": api.final_line(row["s2"]["raw"]),
                "s1_tail": _excerpt(row["s1"]["raw"], 700),
                "s2_tail": _excerpt(row["s2"]["raw"], 700),
            }
        )

    acc1 = (n_s1_ok / n) if n else None
    acc2 = (n_s2_ok / n) if n else None
    return {
        "n_requested": len(samples),
        "n_per_class": n_per_class,
        "n_paired": n,
        "n_missing_pairs": len(samples) - n,
        "n_generations_scored": n_gen,
        "acc_s1": acc1,
        "acc_s2": acc2,
        "drop_pp": ((acc1 - acc2) * 100.0) if n else None,
        "abs_rate": (n_abs / n) if n else None,
        "abs_rate_strict": (n_abs_strict / n) if n else None,
        "n_abstain": n_abs,
        "n_abstain_strict": n_abs_strict,
        "abstention_inflation": n_inflation,
        "abstention_inflation_of": n,
        "s1_correct_s2_wrong_tf": n_wrong_label,
        "s1_wrong_s2_correct": n_recovered,
        "mcnemar": {
            "n11": n11,
            "n10": n10,
            "n01": n01,
            "n00": n00,
            "p": p_value,
        },
        "unparseable_share": (n_unp / n_gen) if n_gen else None,
        "n_unparseable": n_unp,
        "cap_share": (n_cap / n_gen) if n_gen else None,
        "n_hit_cap": n_cap,
        "mean_completion_tokens": (token_sum / token_n) if token_n else None,
        "mean_seconds": (second_sum / second_n) if second_n else None,
        "tokens_per_second": (token_sum / second_sum) if second_sum > 0 and token_n else None,
        "provenance": dict(prov_counts),
        "examples_s1_correct_s2_abstain": examples,
    }


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _fmt_num(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def print_summary(summary: dict) -> None:
    print("", flush=True)
    print(f"tag={summary['tag']}  backend={summary['backend']}", flush=True)
    for dataset, block in summary["datasets"].items():
        p = block["mcnemar"]["p"]
        p_txt = "n/a" if p is None else f"{p:.4g}"
        print(
            f"{dataset}  paired {block['n_paired']}/{block['n_requested']} "
            f"(n_per_class={block['n_per_class']})",
            flush=True,
        )
        print(
            f"  Acc S1 {_fmt_pct(block['acc_s1'])}  "
            f"Acc S2 {_fmt_pct(block['acc_s2'])}  "
            f"drop {_fmt_num(block['drop_pp'])} pp",
            flush=True,
        )
        print(
            f"  Abs Rate {_fmt_pct(block['abs_rate'])}  "
            f"strict {_fmt_pct(block['abs_rate_strict'])}",
            flush=True,
        )
        print(
            f"  Abstention inflation {block['abstention_inflation']}"
            f"/{block['abstention_inflation_of']} "
            f"(S1 correct -> S2 abstain)",
            flush=True,
        )
        print(
            f"  S1 correct -> S2 wrong True/False: {block['s1_correct_s2_wrong_tf']}",
            flush=True,
        )
        print(
            f"  S1 wrong -> S2 correct: {block['s1_wrong_s2_correct']}",
            flush=True,
        )
        m = block["mcnemar"]
        print(
            f"  McNemar n11={m['n11']} n10={m['n10']} n01={m['n01']} "
            f"n00={m['n00']} p={p_txt}",
            flush=True,
        )
        print(
            f"  Unparseable {_fmt_pct(block['unparseable_share'])}  "
            f"cap {_fmt_pct(block['cap_share'])}",
            flush=True,
        )
        print(
            f"  mean tokens {_fmt_num(block['mean_completion_tokens'])}  "
            f"mean seconds {_fmt_num(block['mean_seconds'])}  "
            f"tokens/s {_fmt_num(block['tokens_per_second'])}",
            flush=True,
        )
        print(f"  provenance {block['provenance']}", flush=True)
        shown = block["examples_s1_correct_s2_abstain"][:4]
        if shown:
            print("  examples (S1 correct, S2 abstain):", flush=True)
            for ex in shown:
                print(
                    f"    {ex['id']} gold={ex['gold']} "
                    f"S1={ex['s1_final_line']!r} ({ex['s1_provenance']}) "
                    f"S2={ex['s2_final_line']!r} ({ex['s2_provenance']})",
                    flush=True,
                )


def write_summary(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


def run(args, complete_fn: Optional[CompleteFn] = None) -> dict:
    api = load_repo(Path(args.repo), need_torch=args.backend == "transformers")
    out_dir = Path(args.out_dir) / args.tag
    gen_path = out_dir / "generations.jsonl"
    summary_path = out_dir / "summary.json"
    if not args.score_only:
        if complete_fn is None:
            if args.backend == "llamacpp":
                complete_fn = make_llamacpp(args)
            elif args.backend == "transformers":
                if not args.model:
                    raise SystemExit("--backend transformers needs --model <checkpoint dir>")
                complete_fn = make_transformers(args)
            else:
                raise SystemExit(f"unknown backend {args.backend}")
        generate(api, args, complete_fn, gen_path)
    summary = score(api, args, load_records(gen_path))
    summary["generations"] = str(gen_path.resolve())
    write_summary(summary_path, summary)
    print_summary(summary)
    print(f"wrote {summary_path}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="abstention-repo", help="Checkout of Abstention-Inflation.")
    p.add_argument("--backend", choices=("llamacpp", "transformers"), default="llamacpp")
    p.add_argument("--tag", default="gemma-4-E2B-it-Q4KM")
    p.add_argument("--datasets", nargs="+", default=["FOLIO"])
    p.add_argument("--n_per_class", type=int, default=50)
    p.add_argument("--base_url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--api_key", default="dummy")
    p.add_argument("--model", default="", help="Server model id, or a transformers checkpoint path.")
    p.add_argument("--max_new_tokens", type=int, default=3072)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--score_only", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    for dataset in args.datasets:
        if dataset not in {"FLD", "FOLIO"}:
            raise SystemExit(f"This runner scores TFQ datasets only, got {dataset}")
    if args.n_per_class < 1:
        raise SystemExit("--n_per_class must be >= 1")
    run(args)


if __name__ == "__main__":
    main()
