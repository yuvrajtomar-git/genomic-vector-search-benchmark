"""
Does hybrid search (keyword BM25 + dense vectors) beat either alone on biomedical retrieval?

Benchmarks BM25, dense retrieval and two ways of combining them on a public BEIR
dataset (default: SciFact, scientific claims against PubMed abstracts), and reports
nDCG@10, Recall@10, Recall@100 and MRR@10, with a paired bootstrap confidence
interval for the best hybrid against BM25.

Usage:
    python vector_search_benchmark.py --data data/scifact --model sentence-transformers/all-MiniLM-L6-v2
    python vector_search_benchmark.py --data data/scifact --model stub      # quick test, no model download
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

SEED = 42
ALPHAS = [0.25, 0.5, 0.75]     # weight on the dense score in weighted fusion
RRF_K = 60
N_BOOT = 2000


def load_beir(folder: Path):
    corpus, queries = {}, {}
    with open(folder / "corpus.jsonl", encoding="utf8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["_id"]] = (d.get("title", "") + ". " + d.get("text", "")).strip()
    with open(folder / "queries.jsonl", encoding="utf8") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]
    qrels = {}
    with open(folder / "qrels" / "test.tsv", encoding="utf8") as f:
        next(f)
        for line in f:
            q, c, s = line.rstrip("\n").split("\t")
            if int(s) > 0:
                qrels.setdefault(q, {})[c] = int(s)
    queries = {q: t for q, t in queries.items() if q in qrels}
    return corpus, queries, qrels


def tokenise(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def get_embedder(name):
    if name == "stub":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        class Stub:
            def fit_encode(self, docs):
                self.vec = TfidfVectorizer(sublinear_tf=True)
                x = self.vec.fit_transform(docs)
                self.svd = TruncatedSVD(n_components=min(64, x.shape[1] - 1), random_state=SEED)
                z = self.svd.fit_transform(x)
                return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)

            def encode_queries(self, qs):
                z = self.svd.transform(self.vec.transform(qs))
                return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
        return Stub()

    from sentence_transformers import SentenceTransformer

    class ST:
        def __init__(self):
            self.model = SentenceTransformer(name)

        def fit_encode(self, docs):
            return self.model.encode(docs, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

        def encode_queries(self, qs):
            return self.model.encode(qs, batch_size=64, normalize_embeddings=True)
    return ST()


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def ranks_from_scores(scores):
    order = np.argsort(-scores)
    r = np.empty(len(scores), dtype=int)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def per_query_metrics(ranked_ids, rel):
    gains = [rel.get(d, 0) for d in ranked_ids[:10]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    rec = lambda k: len(set(ranked_ids[:k]) & set(rel)) / len(rel)
    mrr = next((1 / (i + 1) for i, d in enumerate(ranked_ids[:10]) if d in rel), 0.0)
    return ndcg, rec(10), rec(100), mrr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", default=Path("results_search"), type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    corpus, queries, qrels = load_beir(args.data)
    doc_ids = list(corpus)
    docs = [corpus[d] for d in doc_ids]
    qids = list(queries)
    qtexts = [queries[q] for q in qids]
    print(f"{len(docs)} documents, {len(qids)} queries with relevance judgements\n")

    bm25 = BM25Okapi([tokenise(d) for d in docs])
    emb = get_embedder(args.model)
    D = emb.fit_encode(docs)
    Q = emb.encode_queries(qtexts)
    dense_all = Q @ D.T

    methods = {"BM25": lambda b, d: b, "Dense": lambda b, d: d}
    for a in ALPHAS:
        methods[f"Hybrid weighted (dense weight {a})"] = lambda b, d, a=a: a * minmax(d) + (1 - a) * minmax(b)
    methods["Hybrid RRF"] = lambda b, d: 1 / (RRF_K + ranks_from_scores(b)) + 1 / (RRF_K + ranks_from_scores(d))

    per_q = {m: [] for m in methods}
    for i, q in enumerate(qtexts):
        b = np.asarray(bm25.get_scores(tokenise(q)))
        d = dense_all[i]
        for m, fn in methods.items():
            s = fn(b, d)
            top = np.argsort(-s)[:100]
            per_q[m].append(per_query_metrics([doc_ids[j] for j in top], qrels[qids[i]]))

    rows = []
    for m, vals in per_q.items():
        v = np.array(vals)
        rows.append({"method": m, "nDCG@10": v[:, 0].mean(), "Recall@10": v[:, 1].mean(),
                     "Recall@100": v[:, 2].mean(), "MRR@10": v[:, 3].mean()})
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "retrieval_results.csv", index=False)
    print(res.round(3).to_string(index=False))

    hybrids = [m for m in methods if m.startswith("Hybrid")]
    best = max(hybrids, key=lambda m: np.mean(np.array(per_q[m])[:, 0]))
    diff = np.array(per_q[best])[:, 0] - np.array(per_q["BM25"])[:, 0]
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\nBest hybrid: {best}")
    print(f"nDCG@10 difference vs BM25: {diff.mean():+.3f} (95% bootstrap CI {lo:+.3f} to {hi:+.3f})")
    pd.DataFrame([{"best_hybrid": best, "ndcg10_diff_vs_bm25": diff.mean(), "ci_low": lo, "ci_high": hi}]).to_csv(
        args.out / "best_hybrid_vs_bm25.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh(res["method"][::-1], res["nDCG@10"][::-1])
    ax.set_xlabel("nDCG@10")
    ax.set_title("Retrieval on " + args.data.name)
    fig.tight_layout()
    fig.savefig(args.out / "ndcg10.png", dpi=200)
    print(f"\nSaved results to {args.out}/")


if __name__ == "__main__":
    main()
