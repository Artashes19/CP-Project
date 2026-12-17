"""Prompt templates, soft-closing cues, forced-prefix tokenization, and answer parsing."""

from __future__ import annotations

import re
from typing import Any

LETTERS = "ABCDEFGHIJ"

# Exact soft-closing cue from Section 1 of the Experimental Plan
SOFT_CLOSE_CUE_EN = (
    "Time is up. Based on my reasoning so far, I will give the best answer now."
)
SOFT_CLOSE_CUE_HY = (
    "Ժամանակը սպառվեց։ Հիմնվելով իմ մինչ այժմ արված դատողությունների վրա՝ հիմա կտամ լավագույն պատասխանը։"
)


def format_mcqa_user_prompt(item: dict[str, Any]) -> str:
    """Format a multiple-choice item cleanly in English or Armenian."""
    options = item["options"]
    k = len(options)
    last_letter = LETTERS[k - 1]
    opt_block = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options))

    if item.get("language") == "hy":
        return (
            f"Պատասխանեք հետևյալ բազմակի ընտրությամբ հարցին։ Ընտրեք միակ ճիշտ տարբերակը "
            f"(A–{last_letter})։ Վերջնական պատասխանում գրեք ՄԻԱՅՆ «Answer: X» (առանց "
            f"լրացուցիչ բացատրության կամ markdown ձևավորման), որտեղ X-ը տարբերակի տառն է։\n\n"
            f"Հարց․ {item['question']}\n\n"
            f"Տարբերակներ․\n{opt_block}"
        )

    return (
        f"Answer the following multiple-choice question. Choose the single best option "
        f"(A–{last_letter}). In your final response, output ONLY \"Answer: X\" with no "
        f"markdown formatting and no extra explanation, where X is the option letter.\n\n"
        f"Question: {item['question']}\n\n"
        f"Options:\n{opt_block}"
    )


def build_chat_prompt(
    tokenizer: Any,
    item: dict[str, Any],
    enable_thinking: bool,
) -> str:
    """Apply the model's native chat template with thinking toggled cleanly."""
    messages = [{"role": "user", "content": format_mcqa_user_prompt(item)}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        # Fallback if a tokenizer's chat template does not accept enable_thinking
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def resolve_option_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Return single-token IDs for bare ('A'..'J') and space-prefixed (' A'..' J') letters."""
    bare: list[int] = []
    spaced: list[int] = []
    for ch in LETTERS:
        b_ids = tokenizer.encode(ch, add_special_tokens=False)
        s_ids = tokenizer.encode(" " + ch, add_special_tokens=False)
        if len(b_ids) != 1:
            raise ValueError(f"Bare option letter {ch!r} tokenized to {b_ids} (expected 1 token)")
        if len(s_ids) != 1:
            raise ValueError(f"Spaced option letter {' ' + ch!r} tokenized to {s_ids} (expected 1 token)")
        bare.append(b_ids[0])
        spaced.append(s_ids[0])
    return {"bare": bare, "spaced": spaced}


def resolve_think_token_ids(tokenizer: Any) -> tuple[int | None, int | None]:
    """Return (think_start_id, think_end_id) for Qwen3 / Qwen3.5 / Ayb-0.5."""
    start_ids = tokenizer.encode("<think>", add_special_tokens=False)
    end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    start_id = start_ids[0] if len(start_ids) == 1 else None
    end_id = end_ids[0] if len(end_ids) == 1 else None
    return start_id, end_id


def parse_free_form_answer(text: str, num_options: int) -> str | None:
    """Parse a free-form post-think answer into an option letter A..LETTERS[num_options-1]."""
    if not text:
        return None
    valid = set(LETTERS[:num_options])
    cleaned = text.strip()

    # Strip any residual <think>...</think> if present
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()

    # Pattern 1: Explicit "Answer: X", "Answer is X", "\boxed{X}", "Պատասխան․ X"
    patterns = [
        r"(?:final\s+)?answer\s*(?:is|:|\u0589)\s*\(?([A-J])\)?(?:\b|[\.\)\s\*]|$)",
        r"\\boxed\{\s*\(?([A-J])\)?\s*\}",
        r"(?:պատասխան(?:ը|ն)?)\s*(?:է|:|\u0589)\s*\(?([A-J])\)?(?:\b|[\.\)\s\*]|$)",
        r"(?:the\s+correct\s+(?:answer|option|choice)\s+is)\s*\(?([A-J])\)?(?:\b|[\.\)\s\*]|$)",
        r"\*\*([A-J])\*\*",
        r"^\s*\(?([A-J])\)?(?:[\.\)\s:]|$)",
    ]
    for pat in patterns:
        matches = re.findall(pat, cleaned, flags=re.IGNORECASE)
        if matches:
            cand = matches[-1].upper()
            if cand in valid:
                return cand

    # Fallback: last standalone capital option letter in the final line
    last_line = cleaned.splitlines()[-1] if cleaned.splitlines() else cleaned
    standalone = re.findall(r"\b([A-J])\b", last_line)
    if standalone:
        cand = standalone[-1].upper()
        if cand in valid:
            return cand
    return None
