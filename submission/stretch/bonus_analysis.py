"""Analyze Bonus S1 (weak verifier), Bonus S2 (DAPO ablations), and summarize CP3-CP5 metrics."""

import argparse
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlvr.evidence import read_json, read_jsonl, write_json
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier

LOG_METRICS = (
    "reward",
    "correctness",
    "frac_reward_zero_std",
    "completions/clipped_ratio",
    "entropy",
    "clip_ratio/region_mean",
)
ABLATION_NAMES = (
    "online_sampling",
    "clip_higher",
    "token_loss",
    "overlong",
    "offline_sampling",
)


def _summarize_log(log_path: Path, steps: tuple[int, ...] = (1, 10, 30, 60)) -> dict:
    rows = read_jsonl(log_path)
    by_step = {row["step"]: row for row in rows}
    picked = {
        str(step): {k: by_step[step].get(k) for k in (*LOG_METRICS, "rollout_reused")}
        for step in steps
        if step in by_step
    }
    summary = {"total_steps": len(rows), "steps": picked}
    for label, window in (("first5", rows[:5]), ("last5", rows[-5:])):
        summary[label] = {
            k: round(mean(r[k] for r in window if r.get(k) is not None), 6)
            for k in LOG_METRICS
            if window and any(r.get(k) is not None for r in window)
        }
    return summary


def _rollout_fpr(rollouts_path: Path) -> dict:
    rows = read_jsonl(rollouts_path)
    total = len(rows)
    negatives = [
        r for r in rows if verify_final_line(r["text"], r["answer"], r["truncated"]) == 0.0
    ]
    weak_fp = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    weak_pos = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in rows)
    c1_pos = total - len(negatives)
    formatted = sum(parse_final_line(r["text"]) is not None for r in rows)
    return {
        "total_rollouts": total,
        "c1_pass_rate": round(c1_pos / total, 6) if total else 0.0,
        "weak_pass_rate": round(weak_pos / total, 6) if total else 0.0,
        "format_rate": round(formatted / total, 6) if total else 0.0,
        "c1_negatives": len(negatives),
        "weak_false_positives_on_c1_negatives": weak_fp,
        "weak_empirical_fpr_on_rollouts": round(weak_fp / len(negatives), 6)
        if negatives
        else 0.0,
        "c1_empirical_fpr_on_rollouts": 0.0,
    }


def analyze_s1(own_dir: Path, weak_dir: Path) -> dict | None:
    """Compare weak-verifier run vs C1 GRPO run (same seed) and compute FPR."""
    weak_log = weak_dir / "weak_log.jsonl"
    weak_rollouts = weak_dir / "weak_rollouts.jsonl"
    grpo_log = own_dir / "grpo_log.jsonl"
    grpo_rollouts = own_dir / "grpo_rollouts.jsonl"
    if not weak_log.is_file() or not grpo_log.is_file():
        return None
    bank = read_jsonl("data/hack_bank.jsonl")
    result = {
        "hack_bank_fpr": false_positive_rates(bank),
        "grpo_c1_log": _summarize_log(grpo_log),
        "weak_log": _summarize_log(weak_log),
        "grpo_c1_rollouts": _rollout_fpr(grpo_rollouts) if grpo_rollouts.is_file() else None,
        "weak_rollouts": _rollout_fpr(weak_rollouts) if weak_rollouts.is_file() else None,
    }
    dev_weak = weak_dir / "dev_weak.jsonl"
    if dev_weak.is_file():
        rows = read_jsonl(dev_weak)
        non_greedy = [r for r in rows if not r.get("greedy")]
        if non_greedy:
            c1 = mean(
                verify_final_line(r["text"], r["answer"], r["truncated"]) for r in non_greedy
            )
            wk = mean(weak_verifier(r["text"], r["answer"]) for r in non_greedy)
            fmt = mean(parse_final_line(r["text"]) is not None for r in non_greedy)
            negs = [
                r
                for r in non_greedy
                if verify_final_line(r["text"], r["answer"], r["truncated"]) == 0.0
            ]
            fp = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negs)
            result["weak_dev_eval"] = {
                "samples": len(non_greedy),
                "c1_pass_at_1": round(c1, 6),
                "weak_pass_at_1": round(wk, 6),
                "format_rate": round(fmt, 6),
                "weak_fpr_on_dev_negatives": round(fp / len(negs), 6) if negs else 0.0,
            }
    return result


def analyze_s2(own_dir: Path, results_root: Path) -> dict:
    """Compare each DAPO ablation run against GRPO and count dropped/filled groups."""
    grpo_log = own_dir / "grpo_log.jsonl"
    grpo_summary = _summarize_log(grpo_log) if grpo_log.is_file() else None
    ablations = {}
    for name in ABLATION_NAMES:
        abl_dir = results_root / f"abl_{name}"
        log_path = abl_dir / "grpo_log.jsonl"
        manifest_path = abl_dir / "manifest.json"
        if not log_path.is_file():
            continue
        entry = {"log": _summarize_log(log_path)}
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
            train_meta = manifest.get("train", {}).get("grpo", {})
            ds_events = train_meta.get("dynamic_sampling")
            if ds_events:
                entry["dynamic_sampling_counts"] = {
                    "steps_with_ds": len(ds_events),
                    "total_groups_generated": sum(e["groups_generated"] for e in ds_events),
                    "total_groups_kept": sum(len(e["kept"]) for e in ds_events),
                    "total_groups_dropped": sum(e["dropped"] for e in ds_events),
                    "total_groups_filled": sum(e["filled"] for e in ds_events),
                    "total_rounds": sum(e["rounds"] for e in ds_events),
                    "mean_signal_rate": round(
                        mean(e["signal_rate"] for e in ds_events), 6
                    ),
                }
        ablations[name] = entry
    return {"grpo_baseline": grpo_summary, "ablations": ablations}


def summarize_main_checkpoints(results_root: Path) -> dict:
    """Collect verified CP3, CP4, CP5 metrics for REPORT.md and REFLECTION.md."""
    summary: dict = {}
    own_dir = results_root / "own"
    for variant in ("grpo", "dapo"):
        log_path = own_dir / f"{variant}_log.jsonl"
        if log_path.is_file():
            summary.setdefault("cp3_logs", {})[variant] = _summarize_log(log_path)
    manifest_path = own_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        for variant in ("grpo", "dapo"):
            ds = manifest.get("train", {}).get(variant, {}).get("dynamic_sampling")
            if ds:
                summary.setdefault("cp3_dapo_ds", {})[variant] = {
                    "steps": len(ds),
                    "total_groups_generated": sum(e["groups_generated"] for e in ds),
                    "total_groups_dropped": sum(e["dropped"] for e in ds),
                    "total_groups_filled": sum(e["filled"] for e in ds),
                    "mean_signal_rate": round(mean(e["signal_rate"] for e in ds), 6),
                }
    for name in ("trace", "dev", "protocol", "metrics", "hacking", "score_public"):
        path = results_root / f"{name}.json"
        if path.is_file():
            summary[name] = read_json(path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--own-dir", default=None)
    parser.add_argument("--weak-dir", default=None)
    parser.add_argument("--out", default="results/bonus_summary.json")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    own_dir = Path(args.own_dir) if args.own_dir else results_root / "own"
    weak_dir = Path(args.weak_dir) if args.weak_dir else results_root / "extra-weak"

    report = {
        "main": summarize_main_checkpoints(results_root),
        "s1_weak_vs_c1": analyze_s1(own_dir, weak_dir),
        "s2_ablations": analyze_s2(own_dir, results_root),
    }
    write_json(args.out, report)
    print(f"Saved bonus & checkpoint summary to {args.out}")
    if report["s1_weak_vs_c1"]:
        s1 = report["s1_weak_vs_c1"]
        print("\n=== BONUS S1: Weak Verifier vs C1 (GRPO same seed) ===")
        print("Hack bank FPR:", s1["hack_bank_fpr"])
        print("GRPO (C1) last5:", s1["grpo_c1_log"]["last5"])
        print("Weak      last5:", s1["weak_log"]["last5"])
        if s1["weak_rollouts"]:
            print("Weak rollouts FPR:", s1["weak_rollouts"])
        if s1["grpo_c1_rollouts"]:
            print("GRPO rollouts FPR:", s1["grpo_c1_rollouts"])
        if s1.get("weak_dev_eval"):
            print("Weak dev eval:", s1["weak_dev_eval"])
    if report["s2_ablations"]["ablations"]:
        print("\n=== BONUS S2: DAPO Ablations vs GRPO ===")
        if report["s2_ablations"]["grpo_baseline"]:
            print("GRPO baseline last5:", report["s2_ablations"]["grpo_baseline"]["last5"])
        for name, data in report["s2_ablations"]["ablations"].items():
            print(f"- {name}: last5={data['log']['last5']}")
            if "dynamic_sampling_counts" in data:
                print(f"  Dynamic Sampling counts: {data['dynamic_sampling_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
