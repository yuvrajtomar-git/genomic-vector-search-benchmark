# Does hybrid search beat keyword and vector search on biomedical text?

My Elastic Blogathon article, [Data Is the New DNA](https://medium.com/@yuvrajtomar.work/data-is-the-new-dna-building-a-vector-powered-genomic-intelligence-system-with-elasticsearch-fe5a16b0d0c3), proposed combining keyword search (BM25) with vector search for biomedical text. The article gave no measurements. This repository tests the idea on a public benchmark.

## Question

On biomedical retrieval, how do keyword search, vector search and two ways of combining them compare?

## Data

SciFact from the BEIR benchmark: 5,183 PubMed abstracts and 300 scientific claims with relevance judgements. Download it from the BEIR project and unzip it to `data/scifact`. Data files are not stored in this repository.

## Methods

- **BM25:** keyword ranking over abstract titles and text (rank-bm25, lowercase word tokens).
- **Dense:** cosine similarity between sentence embeddings from `sentence-transformers/all-MiniLM-L6-v2`.
- **Hybrid weighted:** min-max normalised dense and BM25 scores combined with a dense weight of 0.25, 0.5 or 0.75.
- **Hybrid RRF:** reciprocal rank fusion of the BM25 and dense rankings (k = 60).
- **Metrics:** nDCG@10, Recall@10, Recall@100 and MRR@10 over all 300 queries. A paired bootstrap over queries (2,000 resamples) gives a 95% confidence interval for the best hybrid against BM25.

## How to run

```bash
pip install -r requirements.txt
python vector_search_benchmark.py --data data/scifact --model sentence-transformers/all-MiniLM-L6-v2
```

## Results

| Method | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |
|--------|---------|-----------|------------|--------|
| BM25 | 0.652 | 0.776 | 0.873 | 0.618 |
| Dense | 0.648 | 0.788 | 0.925 | 0.607 |
| Hybrid weighted (dense weight 0.25) | 0.692 | 0.819 | 0.916 | 0.659 |
| Hybrid weighted (dense weight 0.5) | 0.711 | 0.824 | 0.952 | 0.681 |
| Hybrid weighted (dense weight 0.75) | 0.706 | 0.824 | 0.955 | 0.673 |
| Hybrid RRF | 0.688 | 0.813 | 0.958 | 0.654 |

![nDCG@10 by method](ndcg10.png)

The best hybrid (dense weight 0.5) improves nDCG@10 over BM25 by 0.059 (95% bootstrap CI 0.041 to 0.077). Keyword and vector search score about the same on their own, and combining them helps on every metric. The weighted hybrids also raise Recall@100 well above BM25, which matters when a second stage re-ranks the candidates.

## Limitations

- The best weight was chosen on the same queries it is evaluated on, so the gain for the weighted hybrid is somewhat optimistic. The RRF hybrid has no tuned weight and still beats BM25 by 0.036 nDCG@10.
- One dataset (SciFact) and one small general-purpose embedding model. A biomedical embedding model and other datasets may change the picture.
- Text only. Text embedding models are not meant for raw DNA sequences.
- The system is in Python, not Elasticsearch, so latency, indexing and scaling are not tested.

## Licence

MIT
