"""Lesson 34 · (a) Embeddings: turn text into a vector, then search by cosine similarity.

    python3 lessons/34-beyond-llms/embeddings.py            # inside bi-beyond (run.sh), ~3 min
    python3 lessons/34-beyond-llms/embeddings.py --smoke    # 200 docs, nothing kept

Two open embedding models on SciFact (5,183 abstracts, 300 test claims):
  Qwen3-Embedding-0.6B : a Qwen3 decoder, vector = hidden state of the LAST token; queries get an instruction
  BAAI/bge-m3          : an XLM-RoBERTa encoder (568 M), vector = hidden state of the FIRST ([CLS]) token
An embedding is one prefill (lesson 26) with no decode: compute-bound, like training, not like chat.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.bench import save_table  # noqa: E402

RES = pathlib.Path(__file__).resolve().parent / "results"
DATA = ROOT / "models" / "beyond" / "scifact.json"
TASK = "Given a scientific claim, retrieve documents that support or refute the claim"
MODELS = {
    "Qwen3-Embedding-0.6B": dict(id="Qwen/Qwen3-Embedding-0.6B", pool="last", pad="left",
                                 query=lambda q: f"Instruct: {TASK}\nQuery:{q}"),
    "bge-m3": dict(id="BAAI/bge-m3", pool="cls", pad="right", query=lambda q: q),
}
dev = "cuda"


@torch.no_grad()
def embed(model, tok, texts, pool, batch, max_len=512):
    """Sort by length (less padding), embed in batches, return [N, d] unit vectors in the original order."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out, n_tok = [None] * len(texts), 0
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        n_tok += int(enc["attention_mask"].sum())
        h = model(**enc).last_hidden_state
        v = h[:, -1] if pool == "last" else h[:, 0]          # left padding puts every last token at -1
        for j, row in zip(idx, F.normalize(v.float(), dim=-1)):
            out[j] = row
    return torch.stack(out), n_tok


def ndcg_at_10(ranked: list[str], rel: dict[str, int]) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(rel.values(), reverse=True)[:10]))
    return dcg / ideal if ideal else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    d = json.loads(DATA.read_text())
    rels: dict[str, dict[str, int]] = {}
    for r in d["qrels"]:
        rels.setdefault(r["query"], {})[r["doc"]] = r["score"]
    docs = d["corpus"]
    qids = sorted(rels)
    if a.smoke:   # keep the relevant docs of 20 queries + filler, so the metric still means something
        qids = qids[:20]
        need = {doc for q in qids for doc in rels[q]}
        docs = [x for x in docs if x["id"] in need] + [x for x in docs if x["id"] not in need][:200]
    doc_ids = [x["id"] for x in docs]
    rows = []
    for name, m in MODELS.items():
        tok = AutoTokenizer.from_pretrained(m["id"], padding_side=m["pad"])
        model = AutoModel.from_pretrained(m["id"], dtype=torch.bfloat16).to(dev).eval()
        params = sum(p.numel() for p in model.parameters())
        compute = params - model.get_input_embeddings().weight.numel()   # a lookup table costs no FLOPs
        embed(model, tok, [x["text"] for x in docs[:64]], m["pool"], 64)   # warm-up
        torch.cuda.synchronize()
        t0 = time.time()
        D, n_tok = embed(model, tok, [x["text"] for x in docs], m["pool"], 64)
        torch.cuda.synchronize()
        t_docs = time.time() - t0
        Q, _ = embed(model, tok, [m["query"](d["queries"][q]) for q in qids], m["pool"], 64)
        lat = []
        for q in qids[:20]:   # one query at a time: what a search box feels
            torch.cuda.synchronize(); t = time.time()
            embed(model, tok, [m["query"](d["queries"][q])], m["pool"], 1)
            torch.cuda.synchronize(); lat.append(time.time() - t)
        top = (Q @ D.T).topk(100, dim=-1).indices.tolist()
        ranked = [[doc_ids[j] for j in row] for row in top]
        nd = sum(ndcg_at_10(r, rels[q]) for r, q in zip(ranked, qids)) / len(qids)
        rec = sum(len(set(r) & set(rels[q])) / len(rels[q]) for r, q in zip(ranked, qids)) / len(qids)
        rows.append({"model": name, "params (M)": params / 1e6, "dim": D.shape[1],
                     "docs/s (batch 64)": len(docs) / t_docs, "tokens/s": n_tok / t_docs,
                     "≈TFLOPS (2·non-embedding params·tokens)": 2 * compute * n_tok / t_docs / 1e12,
                     "query latency ms (batch 1)": 1e3 * sorted(lat)[len(lat) // 2],
                     "nDCG@10": nd, "recall@100": rec})
        print(rows[-1], flush=True)
        del model
        torch.cuda.empty_cache()
    if not a.smoke:
        RES.mkdir(exist_ok=True)
        save_table(rows, RES / "embeddings", f"SciFact: {len(docs)} abstracts, {len(qids)} test claims (GB10, BF16)",
                   floatfmt=".3f")


if __name__ == "__main__":
    main()
