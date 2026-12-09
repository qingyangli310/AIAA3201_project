# Verification data and completed result

This directory records the optimized 6×6 path-verification datasets from the
Generate–Verify–Repair Project 6 experiments. The datasets are frozen; do not
resample them when reproducing a comparison.

## Data

- `data/processed/verification_quality_scale/n1000/verification_train.jsonl`:
  1,000 high-quality exploratory training examples. It is a prefix of the
  1,200-row dataset. Labels: 500 valid, 100 goal_not_reached,
  175 obstacle_collision, 175 out_of_bounds, 50 invalid_action_token.
- `data/processed/verification_quality_scale/n1200/verification_train.jsonl`:
  the same first 1,000 rows plus 200 more. Labels: 600 valid,
  120 goal_not_reached, 210 obstacle_collision, 210 out_of_bounds,
  60 invalid_action_token.
- `data/processed/verification_dev50_quality/verification_dev.jsonl`:
  50 development examples from 50 distinct frozen Dev environments. The first
  10 preserve the earlier Dev10 in the same order; 40 are new. Labels:
  25 valid, 7 goal_not_reached, 6 each for obstacle_collision,
  out_of_bounds and invalid_action_token.

Each directory has a `summary.json` with source/output hashes and construction
rules. `selected_ids.json` lists every Dev50 sample, base, and environment ID;
the training JSONL records carry their own base and environment IDs. All labels
were recomputed with the executor during CPU preparation. Train and Dev use
different frozen environments; the held-out test environments are also excluded.
The Train1000/1200 rows avoid base IDs, exact grid-plus-plan pairs and model
inputs used by the earlier Generation2000, Repair1500, Verification500 and
previous exploratory Verification1500, as recorded in their summaries.

## Construction code

`verification_v1/prepare_quality_scale.py` and
`verification_v1/prepare_dev50_quality.py` are the builders. They rely on the
frozen upstream data and split manifests used in the original project, which
are identified by SHA-256 in the summaries and are not recopied here.
`verification_v1/official_executor.py`, `common.py` and `src/models/` hold the
label, prompt and parser contracts. Construction CPU time is logged in each
summary separately from GPU training time.

## Best completed result

`results/best_completed_n1000_dev50/` contains predictions and a path-free
metrics summary for the completed Flan-T5-base Train1000 run at learning rate
`3e-4`, evaluated on this same Dev50. Validity Macro-F1 was 0.653; 24/25 invalid
paths were flagged, 10/25 valid paths were accepted, and both the first-error
step and reason were correct on 8/25 invalid paths. The original Dev10 replayed
10/10 generated token sequences. The later `1e-4` jobs failed before training
because CUDA device initialization failed on ACD1-18, so no result from them is
included.

## Shared project budget

The 1,000/1,200 training sets are **exploratory and outside** the original
shared limit of 4,000 training examples across Generation, Verification and
Repair. They must not be counted as formal in-budget training results. Formal
use of Dev50 requires the shared Dev allocation to be frozen as Generation100,
Repair50 and Verification50 (200 total); this directory does not change the
Repair team's Dev selection.
