# Battery retrieval evaluation v1

38 manually authored questions: 32 answerable (12 L1, 14 L2, 6 mixed-language) and 6 boundary cases. `questions.json` is the source definition. `dev.jsonl` and `test.jsonl` contain exact local-source excerpts and PDF physical page numbers; unpaginated Markdown/XML uses `page: null`. The split is fixed before retrieval. No test-based parameter selection.

Evidence is text-checked against local full text, not inferred from titles or abstracts. There is no claim of independent expert adjudication. Several questions share source documents and this is a small project validation set, not an external generalization benchmark. Generic method papers and engineering references are excluded from both domain corpus and positive gold labels.

Run `scripts/prepare_retrieval_evaluation.py` to validate anchors. This checks source availability and page alignment; it does not create answers. The three documented two-column extraction corrections preserve the M0 PDF page count and original archived text. `local_matr_protocol` is the audited local protocol, deliberately distinguished from the paper's original 41/43/40 counts.

`scripts/evaluate_retrieval.py --split dev` and then `--split test` run BM25, dense, native Qdrant RRF, and hybrid rerank. Every mode uses the same corpus, L4 query expansion, metadata constraints, candidate count 30 and final top 10. Actual encoder input is bounded; no query-vector cache shortcuts the timed dense call. Warm-query latency excludes model loading, which is reported separately. Boundary rejections remain in the all-query mean; answerable-only mean is also reported.

Metrics are independently calculated by reading saved `*_predictions.jsonl`; `--recompute-only` repeats this without GPU or retrieval:

- Recall@5: fraction of gold documents in the first five chunks, averaged over answerable questions.
- MRR@10: reciprocal rank of the first gold document among ten chunks. Repeated chunks from one document are not silently deduplicated.
- Page hit@5: at least one matching gold document and physical page among five chunks, over questions with paginated evidence only. Null pages never count as page hits.
- Engineering isolation: fraction of queries whose returned sources all belong to battery L1/L2. Additionally integration tests scan every point in the real collection.
- Boundary abstention and answerable evidence rate: distinguish correct refusal from a system that refuses everything.

Initial evidence thresholds were BM25 > 0, dense > 0.45, RRF > 0 with battery-context check, and reranker logit > 0. The initial dev run wrongly rejected an answerable chemistry question. The final reranker threshold is -3.041259765625, the midpoint between the lowest of 15 positive top scores (-0.49267578125) and the one scored out-of-domain negative (-5.58984375). Two other dev boundaries are excluded by metadata policy before retrieval. The initial dev predictions are preserved. The revised dev run also recognizes EV charging / Dynamic-VAE as battery context. Neither change used test results.

`configs/retrieval.json` stores the threshold and its calibration provenance. RRF is not a confidence probability. This small dev set, with only one scored negative, cannot establish reliable open-domain rejection; the threshold is an engineering starting criterion, not a safety guarantee. Future calibration must use a larger dev set and precede a new held-out evaluation.
