"""Analyze token lengths, duplicates and field quality of the raw Dolly snapshot."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from src.config_utils import PROJECT_ROOT, load_yaml_config, resolve_project_path

LENGTH_THRESHOLDS = (512, 768, 1024, 1536, 2048)
NEAR_DUPLICATE_JACCARD = 0.8
SHINGLE_SIZE = 4
MAX_SHINGLE_DF = 100
MIN_SHINGLE_OVERLAP = 2


def normalize_text(text) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


def token_lengths(tokenizer, texts: list[str], batch_size: int = 1000) -> list[int]:
    lengths: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size],
            add_special_tokens=False,
            return_length=True,
        )["length"]
        lengths.extend(int(n) for n in batch)
    return lengths


def build_user_messages(
    instructions: list[str],
    contexts: list[str],
    cfg: dict,
) -> list[str]:
    separator = cfg["formatting"]["context_separator"]
    label = cfg["formatting"]["context_label"]
    has_context = [bool(str(c).strip()) for c in contexts]
    return [
        f"{inst}{separator}{label}\n{ctx}" if has_ctx else inst
        for inst, ctx, has_ctx in zip(instructions, contexts, has_context)
    ]


def conversation_lengths(
    tokenizer,
    user_messages: list[str],
    responses: list[str],
    enable_thinking: bool,
) -> tuple[list[int], list[int]]:
    prompt_lengths: list[int] = []
    full_lengths: list[int] = []
    for user, response in zip(user_messages, responses):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )["input_ids"]
        full = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": response},
            ],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )["input_ids"]
        prompt_lengths.append(len(prompt))
        full_lengths.append(len(full))
    return prompt_lengths, full_lengths


def length_stats(lengths: list[int], bins: int = 30) -> dict:
    arr = np.asarray(lengths, dtype=np.int64)
    counts, edges = np.histogram(arr, bins=bins)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": int(arr.max()),
        "total_tokens": int(arr.sum()),
        "over_threshold": {str(t): int((arr > t).sum()) for t in LENGTH_THRESHOLDS},
        "histogram": {
            "counts": [int(c) for c in counts],
            "edges": [round(float(e), 2) for e in edges],
        },
    }


def _shingles(text: str, n: int = SHINGLE_SIZE) -> set[str]:
    words = text.split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def near_duplicate_pairs(texts: list[str], threshold: float = NEAR_DUPLICATE_JACCARD):
    shingle_sets = [_shingles(normalize_text(t)) for t in texts]
    inverted: dict[str, list[int]] = defaultdict(list)
    for idx, shingles in enumerate(shingle_sets):
        for shingle in shingles:
            inverted[shingle].append(idx)

    overlap_counts: dict[int, Counter] = defaultdict(Counter)
    for ids in inverted.values():
        if len(ids) > MAX_SHINGLE_DF:
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                overlap_counts[ids[a]][ids[b]] += 1
                overlap_counts[ids[b]][ids[a]] += 1

    pairs: set[tuple[int, int]] = set()
    for i, candidates in overlap_counts.items():
        for j, overlap in candidates.items():
            if i >= j or overlap < MIN_SHINGLE_OVERLAP:
                continue
            union = len(shingle_sets[i] | shingle_sets[j])
            if union and (overlap / union) >= threshold:
                pairs.add((i, j))
    return sorted(pairs)


def _cluster_sizes(num_rows: int, edges: list[tuple[int, int]]) -> tuple[int, int]:
    parent = list(range(num_rows))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    group_sizes = Counter(find(i) for i in range(num_rows))
    clusters = sum(1 for size in group_sizes.values() if size > 1)
    redundant_rows = sum(size - 1 for size in group_sizes.values() if size > 1)
    return clusters, redundant_rows


def duplicate_analysis(df: pd.DataFrame) -> dict:
    inst = df["instruction"].fillna("").astype(str)
    ctx = df["context"].fillna("").astype(str)
    resp = df["response"].fillna("").astype(str)
    norm_inst = inst.map(normalize_text)
    norm_resp = resp.map(normalize_text)
    norm_ctx = ctx.map(normalize_text)

    exact_triple = inst + "\x00" + ctx + "\x00" + resp
    norm_triple = norm_inst + "\x00" + norm_ctx + "\x00" + norm_resp
    exact_pair = inst + "\x00" + resp
    norm_pair = norm_inst + "\x00" + norm_resp

    exact = {
        "duplicate_instructions": int(inst.duplicated().sum()),
        "duplicate_responses": int(resp.duplicated().sum()),
        "duplicate_instruction_response_pairs": int(exact_pair.duplicated().sum()),
        "duplicate_full_records": int(exact_triple.duplicated().sum()),
        "normalized_duplicate_instructions": int(norm_inst.duplicated().sum()),
        "normalized_duplicate_responses": int(norm_resp.duplicated().sum()),
        "normalized_duplicate_instruction_response_pairs": int(norm_pair.duplicated().sum()),
        "normalized_duplicate_full_records": int(norm_triple.duplicated().sum()),
        "unique_instructions": int(inst.nunique()),
        "unique_responses": int(resp.nunique()),
        "unique_full_records": int(exact_triple.nunique()),
    }

    ir_texts = (inst + " " + resp).tolist()
    near_pairs = near_duplicate_pairs(ir_texts)
    instruction_near_pairs = near_duplicate_pairs(inst.tolist())

    exact_dup_edges = [
        (int(g.index[0]), int(idx))
        for _, g in df.groupby(norm_pair, sort=False)
        if len(g) > 1
        for idx in g.index[1:]
    ]
    all_edges = exact_dup_edges + near_pairs
    clusters, redundant_rows = _cluster_sizes(len(df), all_edges)

    examples = []
    for i, j in near_pairs[:10]:
        examples.append(
            {
                "jaccard": round(
                    len(_shingles(normalize_text(ir_texts[i]))
                        & _shingles(normalize_text(ir_texts[j])))
                    / len(_shingles(normalize_text(ir_texts[i]))
                          | _shingles(normalize_text(ir_texts[j]))),
                    3,
                ),
                "row_a": i,
                "row_b": j,
                "category_a": str(df["category"].iloc[i]),
                "category_b": str(df["category"].iloc[j]),
                "instruction_a": str(df["instruction"].iloc[i])[:160],
                "instruction_b": str(df["instruction"].iloc[j])[:160],
                "response_a": str(df["response"].iloc[i])[:160],
                "response_b": str(df["response"].iloc[j])[:160],
            }
        )

    return {
        "exact": exact,
        "near_duplicates": {
            "method": f"word-{SHINGLE_SIZE}-gram shingle Jaccard >= {NEAR_DUPLICATE_JACCARD} on normalized instruction + response",
            "jaccard_threshold": NEAR_DUPLICATE_JACCARD,
            "instruction_response_pairs": len(near_pairs),
            "rows_involved": len({idx for pair in near_pairs for idx in pair}),
            "instruction_only_pairs": len(instruction_near_pairs),
            "instruction_only_rows_involved": len(
                {idx for pair in instruction_near_pairs for idx in pair}
            ),
            "clusters_from_exact_and_near": clusters,
            "redundant_rows_in_clusters": redundant_rows,
            "sample_pairs": examples,
        },
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_yaml_config("configs/data.yaml")
    manifest = json.loads(
        resolve_project_path(cfg["paths"]["manifest_path"]).read_text(encoding="utf-8")
    )
    raw_path = PROJECT_ROOT / manifest["raw_file"]
    df = pd.read_json(raw_path, lines=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer_name"])
    instructions = df["instruction"].fillna("").astype(str).tolist()
    contexts = df["context"].fillna("").astype(str).tolist()
    responses = df["response"].fillna("").astype(str).tolist()
    user_messages = build_user_messages(instructions, contexts, cfg)

    token_stats = {
        "instruction": length_stats(token_lengths(tokenizer, instructions)),
        "context": length_stats(token_lengths(tokenizer, contexts)),
        "response": length_stats(token_lengths(tokenizer, responses)),
        "prompt": {},
        "conversation": {},
    }
    prompt_lengths, full_lengths = conversation_lengths(
        tokenizer,
        user_messages,
        responses,
        enable_thinking=bool(cfg["formatting"]["enable_thinking"]),
    )
    token_stats["prompt"] = length_stats(prompt_lengths)
    token_stats["conversation"] = length_stats(full_lengths)

    stats = {
        "dataset_name": manifest["dataset_name"],
        "resolved_revision": manifest["resolved_revision"],
        "raw_file": manifest["raw_file"],
        "tokenizer_name": cfg["tokenizer_name"],
        "num_examples": len(df),
        "columns": list(df.columns),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "token_lengths": token_stats,
        "duplicates": duplicate_analysis(df),
    }

    stats_path = resolve_project_path(cfg["paths"]["stats_path"])
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Tokenizer: {cfg['tokenizer_name']}")
    for field in ("instruction", "context", "response", "prompt", "conversation"):
        s = token_stats[field]
        print(
            f"{field:12s} mean={s['mean']:7.2f} median={s['median']:6.1f} "
            f"p95={s['p95']:6.1f} p99={s['p99']:7.1f} max={s['max']:5d} "
            f">1024={s['over_threshold']['1024']}"
        )
    dup = stats["duplicates"]
    print(
        f"Exact duplicates: instructions={dup['exact']['duplicate_instructions']}, "
        f"responses={dup['exact']['duplicate_responses']}, "
        f"full records={dup['exact']['duplicate_full_records']}"
    )
    print(
        f"Near-duplicate instruction+response pairs: {dup['near_duplicates']['instruction_response_pairs']}, "
        f"estimated redundant rows: {dup['near_duplicates']['redundant_rows_in_clusters']}"
    )
    print(f"Stats saved to: {stats_path}")


if __name__ == "__main__":
    main()
