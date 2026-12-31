"""Shared user-message construction, Qwen chat templating and assistant-only loss masking.

Used by dataset preparation, preprocessing verification and (in Phase 6) training so that
verification inspects the exact same code path that training consumes.

Loss-masking contract (Qwen/Qwen3-0.6B, enable_thinking=False):
- Prompt conversation:  [{"role": "user", "content": user_message}]
  rendered with apply_chat_template(..., add_generation_prompt=True, enable_thinking=False).
- Full conversation:    prompt messages + [{"role": "assistant", "content": response}]
  rendered with apply_chat_template(..., add_generation_prompt=False, enable_thinking=False).
- Token IDs of the prompt conversation are an exact prefix of the full conversation token IDs.
  We assert this prefix property on every example and then set:
      labels[:len(prompt_ids)] = -100
      labels[len(prompt_ids):] = input_ids[len(prompt_ids):]
  Supervised tokens are therefore ONLY the assistant response plus the template's closing
  tokens (eos_token <|im_end|> and the trailing newline that closes the assistant turn).
- We never build special-token strings manually; all special tokens come from the tokenizer
  via tokenizer.apply_chat_template / tokenizer.eos_token.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from huggingface_hub import try_to_load_from_cache
from transformers import DataCollatorForSeq2Seq

LABEL_IGNORE_INDEX = -100
MASK_COLUMNS = ("input_ids", "attention_mask", "labels")


def build_user_message(
    instruction: str,
    context: str | None = None,
    context_label: str = "Additional context:",
    context_separator: str = "\n\n",
) -> str:
    """Combine instruction and optional context into the single user message.

    With non-empty context:   "{instruction}\n\nAdditional context:\n{context}"
    With empty/blank context: "{instruction}"
    """
    inst = (instruction or "").strip()
    ctx = (context or "").strip()
    if ctx:
        return f"{inst}{context_separator}{context_label}\n{ctx}"
    return inst


def build_messages(user_message: str, response: str | None = None) -> list[dict[str, str]]:
    """Build role/content chat messages for apply_chat_template."""
    messages = [{"role": "user", "content": user_message}]
    if response is not None:
        messages.append({"role": "assistant", "content": response})
    return messages


def render_chat_text(
    tokenizer: Any,
    user_message: str,
    response: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Render text via the official chat template (prompt-only with generation prompt if no response)."""
    add_generation_prompt = response is None
    return tokenizer.apply_chat_template(
        build_messages(user_message, response),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )


def encode_chat(
    tokenizer: Any,
    user_message: str,
    response: str | None = None,
    enable_thinking: bool = False,
) -> dict[str, list[int]]:
    """Tokenize a conversation via tokenizer.apply_chat_template(tokenize=True)."""
    add_generation_prompt = response is None
    enc = tokenizer.apply_chat_template(
        build_messages(user_message, response),
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        return_dict=True,
    )
    return {
        "input_ids": [int(t) for t in enc["input_ids"]],
        "attention_mask": [int(m) for m in enc["attention_mask"]],
    }


def encode_sft_example(
    tokenizer: Any,
    user_message: str,
    response: str,
    enable_thinking: bool = False,
    max_seq_length: int | None = None,
    on_overlength: str = "raise",
) -> dict[str, Any] | None:
    """Tokenize one SFT example with verified assistant-only labels.

    max_seq_length / on_overlength behavior (only active when sequence exceeds max_seq_length):
    - "raise" (default): raise ValueError instead of silently truncating supervision.
    - "return_none": return None so callers can filter over-length examples out.
    - "truncate_prompt_left": drop leading prompt tokens only, keeping all supervised tail
      tokens intact; if the supervised response alone already exceeds max_seq_length,
      raise ValueError rather than cutting assistant tokens.
    """
    if not isinstance(response, str) or not response:
        raise ValueError("response must be a non-empty string for SFT encoding")

    prompt_enc = encode_chat(tokenizer, user_message, None, enable_thinking)
    full_enc = encode_chat(tokenizer, user_message, response, enable_thinking)
    prompt_ids = prompt_enc["input_ids"]
    input_ids = full_enc["input_ids"]
    attention_mask = full_enc["attention_mask"]

    prompt_len = len(prompt_ids)
    if input_ids[:prompt_len] != prompt_ids:
        raise ValueError(
            "Prompt token IDs are not an exact prefix of full conversation token IDs; "
            "refusing to guess loss-mask boundary."
        )
    if len(attention_mask) != len(input_ids):
        raise ValueError("attention_mask length does not match input_ids length")

    labels = [LABEL_IGNORE_INDEX] * prompt_len + list(input_ids[prompt_len:])
    if len(input_ids) == prompt_len:
        raise ValueError("Assistant response produced zero supervised tokens after prompt.")

    if max_seq_length is not None and len(input_ids) > max_seq_length:
        if on_overlength == "raise":
            raise ValueError(
                f"Sequence length {len(input_ids)} exceeds max_seq_length={max_seq_length} "
                "(on_overlength='raise'). Filter over-length rows before training."
            )
        if on_overlength == "return_none":
            return None
        if on_overlength == "truncate_prompt_left":
            tail_ids = input_ids[prompt_len:]
            if len(tail_ids) > max_seq_length:
                raise ValueError(
                    f"Supervised response alone ({len(tail_ids)} tokens) exceeds "
                    f"max_seq_length={max_seq_length}; prompt-only left truncation cannot preserve "
                    "the full response. Filter out the example instead of truncating its response."
                )
            keep_prompt = max_seq_length - len(tail_ids)
            kept_prompt_ids = input_ids[prompt_len - keep_prompt : prompt_len]
            input_ids = kept_prompt_ids + tail_ids
            attention_mask = [1] * len(input_ids)
            labels = [LABEL_IGNORE_INDEX] * len(kept_prompt_ids) + list(tail_ids)
            prompt_len = len(kept_prompt_ids)
        else:
            raise ValueError(f"Unknown on_overlength policy: {on_overlength!r}")

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_token_count": prompt_len,
        "sequence_token_count": len(input_ids),
        "supervised_token_count": sum(1 for lab in labels if lab != LABEL_IGNORE_INDEX),
    }


class SFTDataCollator(DataCollatorForSeq2Seq):
    """DataCollatorForSeq2Seq that pads input_ids/attention_mask/labels and ignores metadata keys.

    Dynamic per-batch padding:
    - input_ids padded with tokenizer.pad_token_id, attention_mask with 0
    - labels padded with label_pad_token_id (-100) so pad positions are never supervised
    """

    def __init__(self, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("label_pad_token_id", LABEL_IGNORE_INDEX)
        self._ignore_index = kwargs["label_pad_token_id"]
        super().__init__(tokenizer, *args, **kwargs)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        model_features = [
            {key: feature[key] for key in MASK_COLUMNS if key in feature}
            for feature in features
        ]
        for feature in model_features:
            if "input_ids" not in feature or "labels" not in feature:
                raise ValueError("Each SFT feature must contain input_ids and labels.")
        batch = super().__call__(model_features)
        if not bool((batch["labels"] != self._ignore_index).any()):
            raise ValueError("Collated batch contains zero supervised tokens.")
        return batch


def make_data_collator(tokenizer: Any, pad_to_multiple_of: int | None = None) -> SFTDataCollator:
    """Factory for the shared SFT collator used in verification and training."""
    return SFTDataCollator(
        tokenizer=tokenizer,
        label_pad_token_id=LABEL_IGNORE_INDEX,
        pad_to_multiple_of=pad_to_multiple_of,
    )


def resolve_tokenizer_revision(tokenizer_name: str) -> str | None:
    """Resolve the cached snapshot commit SHA for a tokenizer without requiring network access."""
    cached = try_to_load_from_cache(tokenizer_name, "tokenizer_config.json")
    if isinstance(cached, str):
        parts = Path(cached).parts
        if "snapshots" in parts:
            idx = parts.index("snapshots")
            if idx + 1 < len(parts):
                return parts[idx + 1]
    return None
