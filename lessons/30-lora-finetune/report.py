"""Lesson 30 · Step 5: one table for the trade-off: what the fine-tune gained on its task, what it cost elsewhere.
    uv run -q lessons/30-lora-finetune/report.py
"""
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE.parents[1]))
from common.bench import save_table  # noqa: E402


def ci(p, n):
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)


def main():
    task = json.loads((RES / "task_eval.json").read_text())
    log = json.loads((RES / "train_log.json").read_text())
    raw = RES / "harness" / "raw"
    b, m = (json.loads((raw / f"{n}.json").read_text()) for n in ("bf16", "banking77-merged"))
    rows = [{"metric": "BANKING77 accuracy (3,076 test msgs)",
             "base": f"{100 * task['base']['accuracy']:.1f} ± {100 * ci(task['base']['accuracy'], task['base']['n']):.1f}",
             "after LoRA": f"{100 * task['lora']['accuracy']:.1f} ± {100 * ci(task['lora']['accuracy'], task['lora']['n']):.1f}"},
            {"metric": "answer is a valid intent name", "base": f"{100 * task['base']['valid label']:.1f}%",
             "after LoRA": f"{100 * task['lora']['valid label']:.1f}%"},
            {"metric": "KL vs base on wikitext (nats)", "base": "0 (ref)", "after LoRA": f"{m['kl']['kl_mean']:.4f}"},
            {"metric": "top-1 agreement with base on wikitext", "base": "100%", "after LoRA": f"{100 * m['kl']['top1_agree']:.1f}%"},
            {"metric": "perplexity, wikitext", "base": f"{b['perplexity']:.3f}", "after LoRA": f"{m['perplexity']:.3f}"}]
    for t in ("gsm8k", "mmlu"):
        pk = m.get(t + "_paired", {})
        rows.append({"metric": f"{t.upper()} accuracy", "base": f"{100 * b[t]['accuracy']:.1f}",
                     "after LoRA": f"{100 * m[t]['accuracy']:.1f} (paired {100 * pk.get('diff', 0):+.1f} ± {100 * pk.get('ci95', 0):.1f})"})
    rows.append({"metric": "training", "base": "-",
                 "after LoRA": f"{log['train_n']} msgs, {log['train_minutes']:.0f} min, {log['tokens_per_s']:.0f} tok/s, "
                               f"peak {log['peak_GB']:.1f} GB, {log['trainable_M']:.0f} M trainable"})
    save_table(rows, RES / "summary", "Qwen3-8B + LoRA on BANKING77: task gain vs general cost")


if __name__ == "__main__":
    main()
