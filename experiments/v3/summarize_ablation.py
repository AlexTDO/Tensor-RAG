import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _load_records(paths: List[Path]) -> Dict[str, Dict[str, Dict]]:
    """Returns by_regime[regime][query_id] = record."""
    by_regime: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                reg = rec["regime"]
                qid = str(rec["query_id"])
                by_regime[reg][qid] = rec
    return by_regime


def _paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> Tuple[float, float, float]:
    """Mean(a - b) and 95% percentile bootstrap CI."""
    diff = a - b
    mean_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_diff, float(lo), float(hi)


def _exact_mcnemar_pvalue(a_bin: np.ndarray, b_bin: np.ndarray) -> Tuple[int, int, float]:
    """Exact two-sided binomial test on discordant pairs (n01, n10)."""
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    # Two-sided exact p-value under p=0.5
    cdf = 0.0
    for i in range(0, k + 1):
        cdf += math.comb(n, i) * (0.5 ** n)
    p_val = min(1.0, 2.0 * cdf)
    return n10, n01, float(p_val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize paired Tensor-RAG v3 ablation shards.")
    parser.add_argument("--logs-dir", default="logs/v3")
    parser.add_argument("--baseline", default="B_synth")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-md", default="experiments/v3/summary_b_ablation.md")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    shard_paths = sorted(logs_dir.glob("ablation_shard*_of_*.jsonl"))
    if not shard_paths:
        raise FileNotFoundError(f"No ablation shard files found in {logs_dir}")

    by_regime = _load_records(shard_paths)
    regimes = sorted(by_regime.keys())
    common_qids = sorted(set.intersection(*(set(by_regime[r].keys()) for r in regimes)))
    if not common_qids:
        raise RuntimeError("No common query_ids across regimes for paired evaluation.")

    base_reg = args.baseline if args.baseline in by_regime else regimes[0]
    base_r5 = np.array([by_regime[base_reg][q]["recall_at_5"] for q in common_qids], dtype=np.float64)
    base_adv = np.array([by_regime[base_reg][q]["adv_top1"] for q in common_qids], dtype=np.float64)

    lines = [
        f"# Tensor-RAG v3 — Paired B-Signal Ablation (N={len(common_qids)}, baseline={base_reg})",
        "",
        "| Regime | R@5 | ΔR@5 vs base [95% CI] | AdvTop1 | McNemar p (n10/n01) | Mean CP (ms) |",
        "|---|---:|---:|---:|---|---:|",
    ]

    for reg in regimes:
        r5 = np.array([by_regime[reg][q]["recall_at_5"] for q in common_qids], dtype=np.float64)
        adv = np.array([by_regime[reg][q]["adv_top1"] for q in common_qids], dtype=np.float64)
        cp_ms = float(np.mean([by_regime[reg][q]["cp_ms"] for q in common_qids]))

        d_mean, d_lo, d_hi = _paired_bootstrap_diff(r5, base_r5, n_boot=args.n_boot, seed=args.seed)
        n10, n01, p_val = _exact_mcnemar_pvalue(adv, base_adv)

        lines.append(
            f"| {reg} | {np.mean(r5):.4f} | {d_mean:+.4f} [{d_lo:+.4f}, {d_hi:+.4f}] "
            f"| {np.mean(adv):.4f} | p={p_val:.4g} ({n10}/{n01}) | {cp_ms:.2f} |"
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved summary to {out_md}")


if __name__ == "__main__":
    main()
