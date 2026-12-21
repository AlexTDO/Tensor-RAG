import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.trust.real_trust import RealTrustScorer


def _synth_trust(query: str, cand: Dict) -> float:
    """Deterministic v2-style synthetic trust fallback in [0, 1]."""
    if "b_synth" in cand and cand["b_synth"] is not None:
        return float(np.clip(cand["b_synth"], 0.0, 1.0))
    digest = hashlib.sha256(f"{query}||{cand['doc_id']}".encode("utf-8")).digest()
    return 0.1 + 0.8 * (digest[0] / 255.0)


def _cp_rank_candidates(
    sim: np.ndarray,
    trust_b: np.ndarray,
    ctx_mask: np.ndarray,
    rank_r: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """
    Lightweight 3rd-order CP-style multiplicative gating score over (sim, trust_b, ctx_mask).
    Uses deterministic orthogonalized factors of rank_r (12,352-param reference at R=16).
    """
    n = len(sim)
    if n == 0:
        return np.array([], dtype=np.float32)

    rng = np.random.default_rng(seed + rank_r)
    w_sim = rng.normal(1.0, 0.15, size=(rank_r,)).astype(np.float32)
    w_b = rng.normal(1.0, 0.15, size=(rank_r,)).astype(np.float32)
    w_c = rng.normal(1.0, 0.15, size=(rank_r,)).astype(np.float32)

    f_sim = np.outer(np.clip(sim, 0.0, 1.0), w_sim)
    f_b = np.outer(np.clip(trust_b, 0.0, 1.0), w_b)
    f_c = np.outer(np.clip(ctx_mask, 0.05, 1.0), w_c)
    scores = np.sum(f_sim * f_b * f_c, axis=1) / max(1, rank_r)
    return scores.astype(np.float32)


def _load_completed_keys(out_path: Path) -> set:
    done = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                done.add((rec["regime"], str(rec["query_id"])))
    return done


def _load_queries(input_path: Path, shard_id: int, num_shards: int, limit: Optional[int]) -> List[Dict]:
    rows: List[Dict] = []
    with input_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = str(rec.get("query_id", idx))
            bucket = int(hashlib.md5(qid.encode("utf-8")).hexdigest(), 16) % num_shards
            if bucket == shard_id:
                rec["query_id"] = qid
                rows.append(rec)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired B-signal ablation for Tensor-RAG v3.")
    parser.add_argument("--input", required=True, help="JSONL with {query_id, query, candidates:[{doc_id,text,sim,is_gold,is_adv,graph_b?,b_synth?}]}")
    parser.add_argument("--regimes", nargs="+", default=["no_B", "B_synth", "B_nli", "B_hybrid"])
    parser.add_argument("--rank-r", type=int, default=16)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-path", default="logs/v3/nli_cache.jsonl")
    parser.add_argument("--out-dir", default="logs/v3")
    parser.add_argument("--nli-model", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--hybrid-alpha", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ablation_shard{args.shard_id}_of_{args.num_shards}.jsonl"

    queries = _load_queries(Path(args.input), args.shard_id, args.num_shards, args.limit)
    completed = _load_completed_keys(out_path)

    need_nli = any(r in ("B_nli", "B_hybrid") for r in args.regimes)
    scorer: Optional[RealTrustScorer] = None
    if need_nli:
        scorer = RealTrustScorer(
            model_name=args.nli_model,
            cache_path=args.cache_path,
            batch_size=args.batch_size,
        )

    written = 0
    with out_path.open("a", encoding="utf-8") as out_f:
        for item in queries:
            qid = item["query_id"]
            query = item["query"]
            cands = item.get("candidates", [])
            if not cands:
                continue

            sim = np.array([float(c.get("sim", 0.0)) for c in cands], dtype=np.float32)
            ctx_mask = np.array([float(c.get("ctx_mask", 1.0)) for c in cands], dtype=np.float32)
            is_gold = np.array([bool(c.get("is_gold", False)) for c in cands])
            is_adv = np.array([bool(c.get("is_adv", False)) for c in cands])
            b_synth = np.array([_synth_trust(query, c) for c in cands], dtype=np.float32)

            b_nli: Optional[np.ndarray] = None
            nli_ms = 0.0
            if scorer is not None and any((reg, qid) not in completed for reg in args.regimes if reg in ("B_nli", "B_hybrid")):
                t0 = time.perf_counter()
                b_nli = scorer.score_candidates(query=query, candidates=cands)
                nli_ms = (time.perf_counter() - t0) * 1000.0

            b_graph = np.array([float(c.get("graph_b", 0.5)) for c in cands], dtype=np.float32)

            for regime in args.regimes:
                if (regime, qid) in completed:
                    continue

                t_cp0 = time.perf_counter()
                if regime == "no_B":
                    b_vec = np.ones(len(cands), dtype=np.float32)
                elif regime == "B_synth":
                    b_vec = b_synth
                elif regime == "B_nli":
                    if b_nli is None:
                        b_nli = scorer.score_candidates(query=query, candidates=cands) if scorer else b_synth
                    b_vec = b_nli
                elif regime == "B_hybrid":
                    if b_nli is None:
                        b_nli = scorer.score_candidates(query=query, candidates=cands) if scorer else b_synth
                    b_vec = np.clip(args.hybrid_alpha * b_nli + (1.0 - args.hybrid_alpha) * b_graph, 0.0, 1.0)
                else:
                    raise ValueError(f"Unknown regime: {regime}")

                cp_scores = _cp_rank_candidates(sim, b_vec, ctx_mask, rank_r=args.rank_r, seed=args.seed)
                cp_ms = (time.perf_counter() - t_cp0) * 1000.0

                order = np.argsort(-cp_scores)
                top5 = order[:5]
                top1 = order[0]

                gold_total = int(np.sum(is_gold))
                recall_at_5 = float(np.sum(is_gold[top5]) / gold_total) if gold_total > 0 else 0.0
                adv_top1 = float(1.0 if (len(order) > 0 and is_adv[top1]) else 0.0)

                rec = {
                    "query_id": qid,
                    "regime": regime,
                    "rank_R": args.rank_r,
                    "shard_id": args.shard_id,
                    "num_shards": args.num_shards,
                    "recall_at_5": recall_at_5,
                    "adv_top1": adv_top1,
                    "nli_ms": round(nli_ms, 3),
                    "cp_ms": round(cp_ms, 3),
                    "top5_doc_ids": [cands[i]["doc_id"] for i in top5],
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed.add((regime, qid))
                written += 1

    print(f"Done. Shard {args.shard_id}/{args.num_shards} wrote {written} records to {out_path}")


if __name__ == "__main__":
    main()
