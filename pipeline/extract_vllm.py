#!/usr/bin/env python3
"""GPU inference and forced-prefix logit extraction via vLLM for Conformal Reasoning LLMs.

Supports Qwen3, Qwen3.5 (hybrid Gated DeltaNet + attention, --language-model-only),
and Metric-AI/Ayb-0.5 (non-thinking B=0).

Implements Gates 2, 3, and 4:
  - Non-thinking (B = 0, deterministic M = 1) and thinking (B in {256..4096}, M rollouts)
  - Explicit enable_thinking=True/False chat template rendering with logged raw samples
  - Budget-capping & soft-closing protocol preserving exact exchangeability
  - Exact raw next-token logprobs (float64) for all K option letters via vLLM logprob_token_ids
  - Free-form post-think answer extraction for >95% agreement verification
  - Degenerate repetition-loop detection (last 200 tokens unique 4-gram ratio < 20%)
  - Full run_config.json provenance sidecar (HF commit SHA, library versions, manifest hash)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
import vllm
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from prompts import (
    LETTERS,
    SOFT_CLOSE_CUE_EN,
    SOFT_CLOSE_CUE_HY,
    build_chat_prompt,
    parse_free_form_answer,
    resolve_option_token_ids,
    resolve_think_token_ids,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def resolve_hf_commit_sha(model_id: str) -> str:
    """Resolve exact HF commit SHA from local cache or HF Hub API (best-effort)."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    ref_main = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
    if ref_main.is_file():
        return ref_main.read_text(encoding="utf-8").strip()
    try:
        info = HfApi().model_info(model_id)
        return str(info.sha or "unknown")
    except Exception:
        return "unknown"


def detect_repetition_loop(
    token_ids: list[int],
    window: int = 200,
    n: int = 4,
    threshold: float = 0.20,
) -> tuple[bool, float]:
    """Flag degenerate repetition loops when last `window` tokens have < threshold unique n-grams."""
    if len(token_ids) < window:
        return False, 1.0
    tail = token_ids[-window:]
    total = len(tail) - n + 1
    if total <= 0:
        return False, 1.0
    ngrams = {tuple(tail[j : j + n]) for j in range(total)}
    ratio = len(ngrams) / float(total)
    return bool(ratio < threshold), float(ratio)


def extract_option_logprobs_from_output(
    gen_output: Any,
    spaced_ids: list[int],
    bare_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Extract exact float64 logprobs for spaced (' A'..' J') and bare ('A'..'J') option tokens."""
    comp = gen_output.outputs[0]
    top1_id = int(comp.token_ids[0]) if comp.token_ids else -1
    lp_dict = comp.logprobs[0] if comp.logprobs else {}

    def get_lp(tid: int) -> float:
        entry = lp_dict.get(tid)
        if entry is None:
            return -1e9
        return float(entry.logprob)

    lp_spaced = np.array([get_lp(tid) for tid in spaced_ids], dtype=np.float64)
    lp_bare = np.array([get_lp(tid) for tid in bare_ids], dtype=np.float64)
    top1_lp = get_lp(top1_id) if top1_id in lp_dict else float("nan")
    return lp_spaced, lp_bare, top1_id, top1_lp


def softmax_valid_1d(lp: np.ndarray, k: int) -> np.ndarray:
    v = lp[:k].astype(np.float64)
    m = np.max(v)
    e = np.exp(v - m)
    return e / np.sum(e)


def deterministic_rollout_seed(base_seed: int, question_id: int, rollout_idx: int) -> int:
    """Order-invariant, shard-invariant 31-bit seed derived from (base_seed, question_id, m)."""
    h = hashlib.sha256(f"{int(base_seed)}:{int(question_id)}:{int(rollout_idx)}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def run_logit_scoring_dedup(
    llm: LLM,
    prefix_list: list[list[int]],
    spaced_ids: list[int],
    bare_ids: list[int],
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score next-token option logprobs for a list of token-ID prefixes with exact deduplication.

    Explicitly zeroes out repetition/presence/frequency penalties so option letters already
    mentioned in the prompt or CoT trace are never artificially penalized.
    """
    all_target_ids = spaced_ids + bare_ids
    score_params = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        logprobs=len(all_target_ids),
        logprob_token_ids=all_target_ids,
        detokenize=False,
    )
    assert score_params.repetition_penalty == 1.0, "Scoring pass must have repetition_penalty=1.0"
    assert score_params.presence_penalty == 0.0, "Scoring pass must have presence_penalty=0.0"
    assert score_params.frequency_penalty == 0.0, "Scoring pass must have frequency_penalty=0.0"

    unique_keys: list[tuple[int, ...]] = []
    key_to_uid: dict[tuple[int, ...], int] = {}
    orig_to_uid: list[int] = []
    for ids in prefix_list:
        key = tuple(ids)
        uid = key_to_uid.get(key)
        if uid is None:
            uid = len(unique_keys)
            key_to_uid[key] = uid
            unique_keys.append(key)
        orig_to_uid.append(uid)

    n_uniq = len(unique_keys)
    print(f"  Scoring {len(prefix_list)} prefixes ({n_uniq} unique) via batched vLLM prefill...")
    u_spaced = np.empty((n_uniq, 10), dtype=np.float64)
    u_bare = np.empty((n_uniq, 10), dtype=np.float64)
    u_top1_id = np.empty((n_uniq,), dtype=np.int32)
    u_top1_lp = np.empty((n_uniq,), dtype=np.float64)

    for start in range(0, n_uniq, batch_size):
        end = min(start + batch_size, n_uniq)
        prompts = [TokensPrompt(prompt_token_ids=list(k)) for k in unique_keys[start:end]]
        outs = llm.generate(prompts, score_params, use_tqdm=True)
        for offset, out in enumerate(outs):
            lps, lpb, t1, t1lp = extract_option_logprobs_from_output(out, spaced_ids, bare_ids)
            u_spaced[start + offset] = lps
            u_bare[start + offset] = lpb
            u_top1_id[start + offset] = t1
            u_top1_lp[start + offset] = t1lp

    idx = np.asarray(orig_to_uid, dtype=np.int64)
    return u_spaced[idx], u_bare[idx], u_top1_id[idx], u_top1_lp[idx]


def build_closing_suffix_ids(
    tokenizer: Any,
    think_end_id: int | None,
    answer_cue: str,
    soft_close_cue: str | None = None,
) -> list[int]:
    """Build exact token-ID suffix closing the think block and appending the answer cue."""
    if think_end_id is not None:
        ids: list[int] = []
        if soft_close_cue:
            ids.extend(tokenizer.encode("\n\n" + soft_close_cue + "\n", add_special_tokens=False))
        ids.append(think_end_id)
        ids.extend(tokenizer.encode("\n\n" + answer_cue, add_special_tokens=False))
        return ids
    prefix = (
        f"\n\n{soft_close_cue}\n</think>\n\n{answer_cue}"
        if soft_close_cue
        else f"</think>\n\n{answer_cue}"
    )
    return tokenizer.encode(prefix, add_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits-manifest", type=Path, default=None)
    parser.add_argument("--budgets", type=str, default="0,256,512,1024,2048,4096")
    parser.add_argument("--num-rollouts", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--answer-cue", type=str, default="Answer:")
    parser.add_argument("--soft-close-lang", type=str, choices=["en", "match"], default="en")
    parser.add_argument("--free-form-max-tokens", type=int, default=64)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-free-form", action="store_true")
    parser.add_argument("--dev-prefix-ablation", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    budgets = sorted(int(b.strip()) for b in args.budgets.split(",") if b.strip())
    has_b0 = 0 in budgets
    pos_budgets = [b for b in budgets if b > 0]
    b_max = max(pos_budgets) if pos_budgets else 0

    items = load_jsonl(args.dataset, limit=args.limit)
    if args.num_shards > 1:
        assert 0 <= args.shard_index < args.num_shards, f"Bad shard {args.shard_index}/{args.num_shards}"
        items.sort(key=lambda r: int(r["question_id"]))
        n_all = len(items)
        start = (n_all * args.shard_index) // args.num_shards
        end = (n_all * (args.shard_index + 1)) // args.num_shards
        items = items[start:end]
        print(f"Shard {args.shard_index}/{args.num_shards}: selected rows [{start}:{end}) -> {len(items)} / {n_all} items")
    n_items = len(items)
    print(f"Loaded {n_items} items from {args.dataset} | budgets={budgets} | M={args.num_rollouts}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    opt_ids = resolve_option_token_ids(tokenizer)
    spaced_ids = opt_ids["spaced"]
    bare_ids = opt_ids["bare"]
    think_start_id, think_end_id = resolve_think_token_ids(tokenizer)
    print(f"Option token IDs spaced={spaced_ids} bare={bare_ids}")
    print(f"Think token IDs start={think_start_id} end={think_end_id}")

    primary_variant = "bare" if args.answer_cue.endswith((" ", "\n", "\t")) else "spaced"
    print(f"Answer cue={args.answer_cue!r} -> primary option token variant={primary_variant}")

    # Render prompt samples upfront for Gate 2 verification
    sample_b0_prompts = [build_chat_prompt(tokenizer, it, enable_thinking=False) for it in items[:2]]
    sample_think_prompts = [build_chat_prompt(tokenizer, it, enable_thinking=True) for it in items[:2]]
    print("Sample NOTHINK tail:", repr(sample_b0_prompts[0][-120:]) if sample_b0_prompts else "none")
    print("Sample THINK   tail:", repr(sample_think_prompts[0][-120:]) if sample_think_prompts else "none")

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "dtype": "bfloat16",
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_prefix_caching": not args.disable_prefix_caching,
        "trust_remote_code": True,
    }
    if args.language_model_only:
        llm_kwargs["language_model_only"] = True
    if args.max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs

    llm = LLM(**llm_kwargs)

    answer_indices = np.array([int(it["answer_index"]) for it in items], dtype=np.int32)
    num_options = np.array([int(it["num_options"]) for it in items], dtype=np.int32)

    # ------------------------------------------------------------------
    # Phase 1: Non-thinking mode (B = 0, deterministic M = 1)
    # ------------------------------------------------------------------
    b0_spaced = np.zeros((n_items, 10), dtype=np.float64)
    b0_bare = np.zeros((n_items, 10), dtype=np.float64)
    b0_top1_id = np.zeros((n_items,), dtype=np.int32)
    b0_top1_lp = np.zeros((n_items,), dtype=np.float64)
    b0_free_texts: list[str] = [""] * n_items
    b0_free_parsed: list[str | None] = [None] * n_items

    if has_b0:
        print("\n=== Phase 1: Non-thinking mode (B = 0) ===")
        b0_prompt_strs = [build_chat_prompt(tokenizer, it, enable_thinking=False) for it in items]
        b0_prompt_ids = [tokenizer.encode(p, add_special_tokens=False) for p in b0_prompt_strs]
        cue_ids = tokenizer.encode(args.answer_cue, add_special_tokens=False)
        b0_score_prefixes = [pids + cue_ids for pids in b0_prompt_ids]
        b0_spaced, b0_bare, b0_top1_id, b0_top1_lp = run_logit_scoring_dedup(
            llm, b0_score_prefixes, spaced_ids, bare_ids
        )

        if not args.skip_free_form:
            ff_params = SamplingParams(
                max_tokens=args.free_form_max_tokens,
                temperature=0.0,
                seed=args.seed,
            )
            ff_prompts = [TokensPrompt(prompt_token_ids=pids) for pids in b0_prompt_ids]
            ff_outs = llm.generate(ff_prompts, ff_params, use_tqdm=True)
            for i, out in enumerate(ff_outs):
                txt = out.outputs[0].text
                b0_free_texts[i] = txt
                b0_free_parsed[i] = parse_free_form_answer(txt, int(num_options[i]))

    # ------------------------------------------------------------------
    # Phase 2: Thinking rollouts up to B_max
    # ------------------------------------------------------------------
    n_pos = len(pos_budgets)
    m_roll = args.num_rollouts if pos_budgets else 0
    think_spaced = np.zeros((n_items, n_pos, max(m_roll, 1), 10), dtype=np.float64) if pos_budgets else np.zeros((n_items, 0, 0, 10), dtype=np.float64)
    think_bare = np.zeros((n_items, n_pos, max(m_roll, 1), 10), dtype=np.float64) if pos_budgets else np.zeros((n_items, 0, 0, 10), dtype=np.float64)
    think_top1_id = np.zeros((n_items, n_pos, max(m_roll, 1)), dtype=np.int32) if pos_budgets else np.zeros((n_items, 0, 0), dtype=np.int32)
    think_top1_lp = np.zeros((n_items, n_pos, max(m_roll, 1)), dtype=np.float64) if pos_budgets else np.zeros((n_items, 0, 0), dtype=np.float64)
    realized_tokens = np.zeros((n_items, n_pos, max(m_roll, 1)), dtype=np.int32) if pos_budgets else np.zeros((n_items, 0, 0), dtype=np.int32)
    truncated_flags = np.zeros((n_items, n_pos, max(m_roll, 1)), dtype=bool) if pos_budgets else np.zeros((n_items, 0, 0), dtype=bool)
    loop_flags = np.zeros((n_items, max(m_roll, 1)), dtype=bool) if pos_budgets else np.zeros((n_items, 0), dtype=bool)
    unique_4gram_ratios = np.ones((n_items, max(m_roll, 1)), dtype=np.float32) if pos_budgets else np.ones((n_items, 0), dtype=np.float32)

    rollout_records: list[dict[str, Any]] = []
    ablation_report: dict[str, Any] = {}

    if pos_budgets:
        print(f"\n=== Phase 2: Generating M={m_roll} thinking rollouts up to B_max={b_max} ===")
        think_prompt_strs = [build_chat_prompt(tokenizer, it, enable_thinking=True) for it in items]
        think_prompt_ids = [tokenizer.encode(p, add_special_tokens=False) for p in think_prompt_strs]

        stop_ids = [think_end_id] if think_end_id is not None else []
        gen_prompts: list[TokensPrompt] = []
        gen_params_list: list[SamplingParams] = []
        for i, it in enumerate(items):
            qid = int(it["question_id"])
            for m in range(m_roll):
                gen_prompts.append(TokensPrompt(prompt_token_ids=think_prompt_ids[i]))
                gen_params_list.append(
                    SamplingParams(
                        n=1,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        presence_penalty=args.presence_penalty,
                        repetition_penalty=args.repetition_penalty,
                        max_tokens=b_max,
                        stop_token_ids=stop_ids,
                        include_stop_str_in_output=False,
                        seed=deterministic_rollout_seed(args.seed, qid, m),
                    )
                )
        gen_outs = llm.generate(gen_prompts, gen_params_list, use_tqdm=True)

        all_think_token_ids: list[list[list[int]]] = []
        all_naturally_ended: list[list[bool]] = []
        all_finish_reasons: list[list[str]] = []
        all_think_texts: list[list[str]] = []

        flat_idx = 0
        for i in range(n_items):
            item_tids: list[list[int]] = []
            item_nat: list[bool] = []
            item_fr: list[str] = []
            item_txt: list[str] = []
            for m in range(m_roll):
                comp = gen_outs[flat_idx].outputs[0]
                flat_idx += 1
                tids = list(comp.token_ids)
                ended_naturally = False
                if think_end_id is not None and comp.stop_reason == think_end_id:
                    ended_naturally = True
                if think_end_id is not None and tids and tids[-1] == think_end_id:
                    tids = tids[:-1]
                    ended_naturally = True
                if "</think>" in comp.text and not ended_naturally:
                    ended_naturally = True
                lf, u4 = detect_repetition_loop(tids)
                loop_flags[i, m] = lf
                unique_4gram_ratios[i, m] = u4
                item_tids.append(tids)
                item_nat.append(ended_naturally)
                item_fr.append(f"{comp.finish_reason}:{comp.stop_reason}")
                item_txt.append(comp.text)
            all_think_token_ids.append(item_tids)
            all_naturally_ended.append(item_nat)
            all_finish_reasons.append(item_fr)
            all_think_texts.append(item_txt)

        # Free-form post-think generation at B_max
        think_free_texts: list[list[str]] = [[""] * m_roll for _ in range(n_items)]
        think_free_parsed: list[list[str | None]] = [[None] * m_roll for _ in range(n_items)]
        if not args.skip_free_form:
            print(f"\n=== Phase 2b: Generating free-form post-think answers at B_max={b_max} ===")
            ff_prefixes: list[TokensPrompt] = []
            for i, it in enumerate(items):
                cue_txt = SOFT_CLOSE_CUE_HY if (args.soft_close_lang == "match" and it.get("language") == "hy") else SOFT_CLOSE_CUE_EN
                close_nat = build_closing_suffix_ids(tokenizer, think_end_id, "", soft_close_cue=None)
                close_trunc = build_closing_suffix_ids(tokenizer, think_end_id, "", soft_close_cue=cue_txt)
                for m in range(m_roll):
                    tids = all_think_token_ids[i][m]
                    if all_naturally_ended[i][m]:
                        p_ids = think_prompt_ids[i] + tids + close_nat
                    else:
                        p_ids = think_prompt_ids[i] + tids[:b_max] + close_trunc
                    ff_prefixes.append(TokensPrompt(prompt_token_ids=p_ids))
            ff_params = SamplingParams(
                max_tokens=args.free_form_max_tokens,
                temperature=0.0,
                seed=args.seed,
            )
            ff_outs = llm.generate(ff_prefixes, ff_params, use_tqdm=True)
            idx_flat = 0
            for i in range(n_items):
                for m in range(m_roll):
                    txt = ff_outs[idx_flat].outputs[0].text
                    think_free_texts[i][m] = txt
                    think_free_parsed[i][m] = parse_free_form_answer(txt, int(num_options[i]))
                    idx_flat += 1

        # Phase 3: Sliced Forced-Prefix Logit Extraction across all positive budgets
        print(f"\n=== Phase 3: Sliced forced-prefix logit extraction for budgets {pos_budgets} ===")
        score_prefixes: list[list[int]] = []
        for i, it in enumerate(items):
            cue_txt = SOFT_CLOSE_CUE_HY if (args.soft_close_lang == "match" and it.get("language") == "hy") else SOFT_CLOSE_CUE_EN
            close_nat = build_closing_suffix_ids(tokenizer, think_end_id, args.answer_cue, soft_close_cue=None)
            close_trunc = build_closing_suffix_ids(tokenizer, think_end_id, args.answer_cue, soft_close_cue=cue_txt)
            for bi, b in enumerate(pos_budgets):
                for m in range(m_roll):
                    tids = all_think_token_ids[i][m]
                    l_i = len(tids)
                    nat = all_naturally_ended[i][m]
                    if nat and l_i <= b:
                        p_ids = think_prompt_ids[i] + tids + close_nat
                        realized_tokens[i, bi, m] = l_i
                        truncated_flags[i, bi, m] = False
                    else:
                        p_ids = think_prompt_ids[i] + tids[:b] + close_trunc
                        realized_tokens[i, bi, m] = min(l_i, b)
                        truncated_flags[i, bi, m] = True
                    score_prefixes.append(p_ids)

        flat_sp, flat_ba, flat_t1, flat_t1lp = run_logit_scoring_dedup(
            llm, score_prefixes, spaced_ids, bare_ids
        )
        think_spaced = flat_sp.reshape(n_items, n_pos, m_roll, 10)
        think_bare = flat_ba.reshape(n_items, n_pos, m_roll, 10)
        think_top1_id = flat_t1.reshape(n_items, n_pos, m_roll)
        think_top1_lp = flat_t1lp.reshape(n_items, n_pos, m_roll)

        if args.dev_prefix_ablation:
            alt_cue = "Answer: " if args.answer_cue == "Answer:" else "Answer:"
            print(f"\n=== Dev Prefix Ablation: also scoring alt cue {alt_cue!r} ===")
            alt_prefixes: list[list[int]] = []
            b_idx_max = n_pos - 1
            for i, it in enumerate(items):
                cue_txt = SOFT_CLOSE_CUE_HY if (args.soft_close_lang == "match" and it.get("language") == "hy") else SOFT_CLOSE_CUE_EN
                close_nat = build_closing_suffix_ids(tokenizer, think_end_id, alt_cue, soft_close_cue=None)
                close_trunc = build_closing_suffix_ids(tokenizer, think_end_id, alt_cue, soft_close_cue=cue_txt)
                for m in range(m_roll):
                    tids = all_think_token_ids[i][m]
                    if all_naturally_ended[i][m] and len(tids) <= b_max:
                        alt_prefixes.append(think_prompt_ids[i] + tids + close_nat)
                    else:
                        alt_prefixes.append(think_prompt_ids[i] + tids[:b_max] + close_trunc)
            alt_sp, alt_ba, _, _ = run_logit_scoring_dedup(llm, alt_prefixes, spaced_ids, bare_ids)
            alt_sp = alt_sp.reshape(n_items, m_roll, 10)
            alt_ba = alt_ba.reshape(n_items, m_roll, 10)

            for name, arr in [
                (f"cue={args.answer_cue!r}_spaced", think_spaced[:, b_idx_max]),
                (f"cue={args.answer_cue!r}_bare", think_bare[:, b_idx_max]),
                (f"cue={alt_cue!r}_spaced", alt_sp),
                (f"cue={alt_cue!r}_bare", alt_ba),
            ]:
                agrees, total_parsed, correct, masses = 0, 0, 0, []
                for i in range(n_items):
                    k = int(num_options[i])
                    for m in range(m_roll):
                        lps = arr[i, m, :k]
                        pred = int(np.argmax(lps))
                        masses.append(float(np.sum(np.exp(lps))))
                        if pred == int(answer_indices[i]):
                            correct += 1
                        ff = think_free_parsed[i][m]
                        if ff is not None:
                            total_parsed += 1
                            if LETTERS[pred] == ff:
                                agrees += 1
                ablation_report[name] = {
                    "accuracy": correct / (n_items * m_roll),
                    "mean_option_mass": float(np.mean(masses)),
                    "median_option_mass": float(np.median(masses)),
                    "free_form_parsed_rate": total_parsed / (n_items * m_roll),
                    "free_form_agreement": agrees / max(total_parsed, 1),
                }
            print("DEV PREFIX ABLATION:", json.dumps(ablation_report, indent=2))

        for i, it in enumerate(items):
            rollout_records.append({
                "item_id": it["item_id"],
                "question_id": it["question_id"],
                "category": it["category"],
                "language": it["language"],
                "num_options": int(it["num_options"]),
                "answer_index": int(it["answer_index"]),
                "answer_letter": it["answer_letter"],
                "b0_free_form_text": b0_free_texts[i],
                "b0_free_form_parsed": b0_free_parsed[i],
                "rollouts": [
                    {
                        "rollout_idx": m,
                        "think_len": len(all_think_token_ids[i][m]),
                        "naturally_ended": all_naturally_ended[i][m],
                        "finish_reason": all_finish_reasons[i][m],
                        "loop_flag": bool(loop_flags[i, m]),
                        "unique_4gram_ratio_last200": float(unique_4gram_ratios[i, m]),
                        "free_form_text": think_free_texts[i][m],
                        "free_form_parsed": think_free_parsed[i][m],
                        "think_text": all_think_texts[i][m],
                    }
                    for m in range(m_roll)
                ],
            })
    else:
        for i, it in enumerate(items):
            rollout_records.append({
                "item_id": it["item_id"],
                "question_id": it["question_id"],
                "category": it["category"],
                "language": it["language"],
                "num_options": int(it["num_options"]),
                "answer_index": int(it["answer_index"]),
                "answer_letter": it["answer_letter"],
                "b0_free_form_text": b0_free_texts[i],
                "b0_free_form_parsed": b0_free_parsed[i],
                "rollouts": [],
            })

    # ------------------------------------------------------------------
    # Save outputs + Gate 4 run_config.json provenance sidecar
    # ------------------------------------------------------------------
    elapsed_sec = round(time.time() - t0, 2)
    np.savez_compressed(
        out_dir / "logits.npz",
        budgets=np.array(budgets, dtype=np.int32),
        pos_budgets=np.array(pos_budgets, dtype=np.int32),
        answer_index=answer_indices,
        num_options=num_options,
        b0_logprobs_spaced=b0_spaced,
        b0_logprobs_bare=b0_bare,
        b0_top1_id=b0_top1_id,
        b0_top1_logprob=b0_top1_lp,
        think_logprobs_spaced=think_spaced,
        think_logprobs_bare=think_bare,
        think_top1_id=think_top1_id,
        think_top1_logprob=think_top1_lp,
        realized_tokens=realized_tokens,
        truncated=truncated_flags,
        loop_flags=loop_flags,
        unique_4gram_ratios=unique_4gram_ratios,
    )

    with (out_dir / "rollouts.jsonl").open("w", encoding="utf-8") as f:
        for rec in rollout_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    splits_sha = sha256_file(args.splits_manifest) if (args.splits_manifest and args.splits_manifest.is_file()) else None
    run_config = {
        "model_id": args.model,
        "hf_commit_sha": resolve_hf_commit_sha(args.model),
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "transformers_version": getattr(transformers, "__version__", "unknown"),
        "torch_version": getattr(torch, "__version__", "unknown"),
        "language_model_only": args.language_model_only,
        "enable_prefix_caching": not args.disable_prefix_caching,
        "tp": args.tp,
        "max_model_len": args.max_model_len,
        "sampling_params": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "scoring_repetition_penalty": 1.0,
            "scoring_presence_penalty": 0.0,
            "scoring_frequency_penalty": 0.0,
            "seed_policy": "sha256(base_seed:question_id:rollout_idx) & 0x7fffffff",
            "seed": args.seed,
        },
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "budgets": budgets,
        "num_rollouts": m_roll,
        "answer_cue": args.answer_cue,
        "primary_variant": primary_variant,
        "option_token_ids": opt_ids,
        "think_token_ids": {"start": think_start_id, "end": think_end_id},
        "soft_close_cue_en": SOFT_CLOSE_CUE_EN,
        "soft_close_lang": args.soft_close_lang,
        "dataset_path": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "splits_manifest_path": str(args.splits_manifest) if args.splits_manifest else None,
        "splits_manifest_sha256": splits_sha,
        "n_items": n_items,
        "elapsed_seconds": elapsed_sec,
        "rendered_prompt_samples": {
            "enable_thinking_false": sample_b0_prompts,
            "enable_thinking_true": sample_think_prompts,
        },
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    primary_b0 = b0_bare if primary_variant == "bare" else b0_spaced
    primary_think = think_bare if primary_variant == "bare" else think_spaced

    summary: dict[str, Any] = {
        "model": args.model,
        "hf_commit_sha": run_config["hf_commit_sha"],
        "dataset": str(args.dataset),
        "dataset_sha256": run_config["dataset_sha256"],
        "n_items": n_items,
        "budgets": budgets,
        "num_rollouts": m_roll,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
        "answer_cue": args.answer_cue,
        "primary_variant": primary_variant,
        "elapsed_seconds": elapsed_sec,
        "dev_prefix_ablation": ablation_report,
        "per_budget": {},
    }

    if has_b0:
        acc_b0, agree_b0, parsed_b0, masses_b0 = 0, 0, 0, []
        for i in range(n_items):
            k = int(num_options[i])
            lps = primary_b0[i, :k]
            pred = int(np.argmax(lps))
            masses_b0.append(float(np.sum(np.exp(lps))))
            if pred == int(answer_indices[i]):
                acc_b0 += 1
            if b0_free_parsed[i] is not None:
                parsed_b0 += 1
                if LETTERS[pred] == b0_free_parsed[i]:
                    agree_b0 += 1
        summary["per_budget"]["0"] = {
            "accuracy": acc_b0 / n_items,
            "mean_option_mass": float(np.mean(masses_b0)),
            "free_form_parsed_rate": parsed_b0 / n_items,
            "free_form_agreement": agree_b0 / max(parsed_b0, 1),
            "truncation_rate": 0.0,
            "mean_realized_tokens": 0.0,
        }

    for bi, b in enumerate(pos_budgets):
        acc_r0, acc_all, acc_vote, acc_marg = 0, 0, 0, 0
        masses = []
        for i in range(n_items):
            k = int(num_options[i])
            y = int(answer_indices[i])
            probs_m = np.stack([softmax_valid_1d(primary_think[i, bi, m], k) for m in range(m_roll)])
            preds_m = np.argmax(probs_m, axis=-1)
            if preds_m[0] == y:
                acc_r0 += 1
            acc_all += int(np.sum(preds_m == y))
            vote_pred = int(np.argmax(np.bincount(preds_m, minlength=k)))
            if vote_pred == y:
                acc_vote += 1
            marg_pred = int(np.argmax(np.mean(probs_m, axis=0)))
            if marg_pred == y:
                acc_marg += 1
            for m in range(m_roll):
                masses.append(float(np.sum(np.exp(primary_think[i, bi, m, :k]))))

        entry: dict[str, Any] = {
            "accuracy_single_pass_r0": acc_r0 / n_items,
            "accuracy_mean_rollouts": acc_all / (n_items * m_roll),
            "accuracy_hard_vote": acc_vote / n_items,
            "accuracy_marg_softmax": acc_marg / n_items,
            "mean_option_mass": float(np.mean(masses)),
            "truncation_rate": float(np.mean(truncated_flags[:, bi, :])),
            "mean_realized_tokens": float(np.mean(realized_tokens[:, bi, :])),
        }
        if b == b_max:
            hit_cap = truncated_flags[:, bi, :]
            entry["loop_rate_overall"] = float(np.mean(loop_flags))
            entry["loop_rate_among_hit_cap"] = float(np.mean(loop_flags[hit_cap])) if np.any(hit_cap) else 0.0
            entry["hit_cap_due_to_loop_rate"] = float(np.mean(hit_cap & loop_flags))
            if not args.skip_free_form:
                agrees, parsed = 0, 0
                for i in range(n_items):
                    k = int(num_options[i])
                    for m in range(m_roll):
                        ff = rollout_records[i]["rollouts"][m]["free_form_parsed"]
                        if ff is not None:
                            parsed += 1
                            pred = int(np.argmax(primary_think[i, bi, m, :k]))
                            if LETTERS[pred] == ff:
                                agrees += 1
                entry["free_form_parsed_rate"] = parsed / (n_items * m_roll)
                entry["free_form_agreement"] = agrees / max(parsed, 1)

            by_cat: dict[str, list[bool]] = collections.defaultdict(list)
            for i, it in enumerate(items):
                by_cat[it["category"]].extend(bool(x) for x in truncated_flags[i, bi, :])
            entry["truncation_by_category"] = {
                cat: round(float(np.mean(vals)), 4) for cat, vals in sorted(by_cat.items())
            }
        summary["per_budget"][str(b)] = entry

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== EXTRACTION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
