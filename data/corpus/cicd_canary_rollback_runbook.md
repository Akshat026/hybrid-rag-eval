# CI/CD Canary Deployments, Rollbacks & RAG Regression Gates

**Service Scope:** GitHub Actions, Argo Rollouts, RAG Quality CI  
**Document ID:** `cicd-canary-rollback`  
**Owner:** Release Engineering  

## 1. Progressive Canary Rollout & Automated Rollback

All Tier-0 API deployments use **Argo Rollouts** progressive delivery (`5% -> 25% -> 50% -> 100%`) with automated metric analysis at each step:
- **Abort Criteria:** If 5xx error rate exceeds `1.0%`, `p95` latency exceeds `2500 ms` for two consecutive 2-minute intervals, or container restarts occur, Argo Rollouts triggers an automatic rollback to the previous ReplicaSet.
- **Manual Emergency Rollback:**
  ```bash
  kubectl argo rollouts abort <rollout-name> -n prod
  kubectl argo rollouts undo <rollout-name> -n prod
  ```

## 2. Automated RAG Quality Regression Gate in CI

Prompt tweaks, chunk-size changes, embedding upgrades, or reranker swaps can silently degrade retrieval accuracy even when unit tests pass. Every pull request touching `retrieval/`, `ingestion/`, `generation/`, or `config/` triggers a mandatory **RAG Eval CI Gate**:
1. Build/load the deterministic test index from `data/corpus/` and run the 4-way ablation benchmark (`dense_only`, `sparse_only`, `hybrid_rrf`, `hybrid_rrf_rerank`) against `data/eval/golden_dataset.json`.
2. Verify retrieval quality (`Recall@5`, `MRR@5`, `NDCG@5`), generation grounding (`Faithfulness`, `Context Recall`), and latency budgets (`p95 <= threshold`).
3. Confirm the **hybrid + rerank monotonicity check**: `hybrid_rrf_rerank` MRR@5 must meet or exceed `dense_only` MRR@5.
4. Upload the Markdown & JSON ablation report as a PR artifact so reviewers can inspect exact metric deltas before merging.
