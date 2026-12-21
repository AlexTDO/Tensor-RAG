import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class RealTrustScorer:
    """Computes provenance/entailment trust B in [0, 1] with disk caching."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        cache_path: str = "logs/v3/nli_cache.jsonl",
        device: Optional[str] = None,
        batch_size: int = 16,
    ):
        self.model_name = model_name
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # label2id mapping for entailment / contradiction
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.entail_idx = next((i for i, l in id2label.items() if "entail" in l), 0)
        self.contra_idx = next((i for i, l in id2label.items() if "contra" in l), None)

        self.cache: Dict[str, float] = self._load_cache()

    @staticmethod
    def _key(query: str, doc_id: str, passage: str) -> str:
        payload = f"{query}||{doc_id}||{passage[:2000]}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _load_cache(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if not self.cache_path.exists():
            return out
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[rec["key"]] = float(rec["b_nli"])
        return out

    def _append_cache(self, records: List[Dict]) -> None:
        with self.cache_path.open("a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def score_candidates(
        self,
        query: str,
        candidates: List[Dict],
        contradiction_penalty: float = 0.5,
        post_selection_quantile: Optional[float] = None,
    ) -> np.ndarray:
        """
        candidates: list of dicts with keys 'doc_id' and 'text'.
        Returns array B_real in [0, 1].
        """
        keys = [self._key(query, c["doc_id"], c["text"]) for c in candidates]
        scores = np.zeros(len(candidates), dtype=np.float32)

        missing_indices = [i for i, k in enumerate(keys) if k not in self.cache]
        for i, k in enumerate(keys):
            if k in self.cache:
                scores[i] = self.cache[k]

        new_records = []
        for start in range(0, len(missing_indices), self.batch_size):
            batch_idx = missing_indices[start : start + self.batch_size]
            premises = [candidates[i]["text"][:2000] for i in batch_idx]
            hypotheses = [query for _ in batch_idx]

            enc = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()

            for local_pos, idx in enumerate(batch_idx):
                p_ent = float(probs[local_pos, self.entail_idx])
                p_con = float(probs[local_pos, self.contra_idx]) if self.contra_idx is not None else 0.0
                b_val = float(np.clip(p_ent * (1.0 - contradiction_penalty * p_con), 0.0, 1.0))
                scores[idx] = b_val
                new_records.append({"key": keys[idx], "doc_id": candidates[idx]["doc_id"], "b_nli": b_val})

        if new_records:
            self._append_cache(new_records)
            for rec in new_records:
                self.cache[rec["key"]] = rec["b_nli"]

        # Optional post-selection normalization within shortlisted pool
        if post_selection_quantile is not None and len(scores) > 1:
            q_val = float(np.quantile(scores, post_selection_quantile))
            denom = max(1e-6, 1.0 - q_val)
            scores = np.clip((scores - q_val) / denom, 0.0, 1.0)

        return scores
