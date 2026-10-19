"""Lesson 33: shared pieces for DPO and GRPO (runs in the bi-ft image from lesson 29).

The *reference model* never needs a second copy in memory: with LoRA the base weights are frozen, so the
reference is simply the same model with the adapter switched off (`with model.disable_adapter():`).
"""
from __future__ import annotations

import json
import pathlib
import re

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "models" / "rl_data"
GSM8K_TEST = ROOT / "models" / "eval_cache" / "data" / "gsm8k_test.json"   # lesson 19
RES = pathlib.Path(__file__).resolve().parent / "results"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GSM_SUFFIX = "\n\nSolve it step by step. On the last line write the final answer as '#### <number>'."
dev = "cuda"


def load(model_id: str, r: int = 16):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"                       # generation appends on the right
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=TARGETS))
    return tok, model


def chat(tok, user: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def encode(tok, prompt: str, response: str, max_len: int):
    p = tok(chat(tok, prompt), add_special_tokens=False)["input_ids"]
    a = tok(response + "<|im_end|>", add_special_tokens=False)["input_ids"]
    a = a[: max(1, max_len - len(p))]
    return p, a


def response_logprobs(model, seqs: list[tuple[list[int], list[int]]]) -> list[torch.Tensor]:
    """For each (prompt ids, response ids): log p(response token | everything before), one value per token.
    One sequence at a time keeps the [T, 152k] logits small; gradients flow if called outside no_grad."""
    out = []
    for p, a in seqs:
        ids = torch.tensor([p + a], device=dev)
        logits = model(input_ids=ids).logits[0, len(p) - 1:-1].float()      # positions that predict a
        tgt = ids[0, len(p):]
        out.append(logits.gather(-1, tgt[:, None])[:, 0] - torch.logsumexp(logits, -1))
    return out


def sequence_kl(lp_policy: list[torch.Tensor], lp_ref: list[torch.Tensor]) -> float:
    """KL(policy || ref) per sequence, estimated on the policy's own samples: E[Σ_t log π - log π_ref]."""
    return float(sum((a - b).sum().item() for a, b in zip(lp_policy, lp_ref)) / len(lp_policy))


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new: int, temperature: float = 0.0, n: int = 1, batch: int = 32):
    """Chat-formatted prompts -> list of (prompt ids, response ids); n samples per prompt (adjacent)."""
    model.eval()
    out = []
    flat = [p for p in prompts for _ in range(n)]
    for i in range(0, len(flat), batch):
        enc = tok([chat(tok, p) for p in flat[i:i + batch]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature > 0 else dict(do_sample=False)
        g = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
        for row, prow in zip(g, enc["input_ids"]):
            p = [t for t in prow.tolist() if t != tok.pad_token_id]
            a = row[enc["input_ids"].shape[1]:].tolist()
            if tok.pad_token_id in a:                          # cut padding after the end of the answer
                a = a[: a.index(tok.pad_token_id)]
            out.append((p, a))
    model.train()
    return out


def gsm_gold(answer: str) -> float:
    return float(answer.split("####")[-1].strip().replace(",", ""))


def gsm_strict(text: str):
    """The answer must be written as '#### <number>' (what the prompt asks for)."""
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    try:
        return float(m.group(1).replace(",", "")) if m else None
    except ValueError:
        return None


def gsm_lenient(text: str):
    """Lesson 19's extractor: '####' if present, else the LAST number anywhere in the text."""
    v = gsm_strict(text)
    if v is not None:
        return v
    nums = re.findall(r"-?[\d,]*\.?\d+", text)
    try:
        return float(nums[-1].replace(",", "")) if nums else None
    except ValueError:
        return None


def load_json(name: str):
    return json.loads((DATA / name).read_text())
