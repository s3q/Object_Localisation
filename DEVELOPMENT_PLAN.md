# Development plan — Phases 2–4 (Task 4)

**Written 15 Dec 2026, before any Phase 2 experiment was run.** The protocol, the decision rules and the experiment list below were fixed in advance; deviations are recorded in the phase documents.

## 0. Starting point (Phase 1, verified)

- Tasks 1–3 are complete: [HANDOFF.md](HANDOFF.md), [docs/](docs/).
- `baseline.py` and `shapes.py` are unchanged; their SHA-256 values are recorded in [docs/BASELINE_RESULTS.md](docs/BASELINE_RESULTS.md).
- **Measured baseline (test set, seed 0):** accuracy 1.000, mean IoU 0.8385, IoU ≥ 0.5 0.990, IoU ≥ 0.75 0.868, 548,615 parameters, 17.6 s on the project PC.
- **Seed spread:** over 10 seeds the mean IoU SD is 0.013 and the IoU ≥ 0.75 SD is 0.040, so single runs cannot separate small effects.
- **Weakness evidence from Phase 1:**
  - classification is solved; the error is box *precision*, which is hardest for small objects;
  - the best epoch varies by seed (undertraining at 6 epochs);
  - triangles have the worst label-to-pixel agreement (0.916 vs 0.94);
  - 95.6 % of the parameters sit in one dense layer.
- **Ceiling hint:** the tightest whole-pixel box around each object scores a mean IoU of 0.934 against the labels, so a mean IoU of 0.90 is a realistic target.

**Open Phase 1 items.** None of these block Phase 2; all are tracked in the handoff.
- The `baseline.py` file date still needs confirming by the team.
- `.venv` lives inside OneDrive.
- The folder is not a git repository. A `.gitignore` is added, but no repository is created.

## 1. Evaluation protocol

| Item | Rule |
|---|---|
| Data | Train pool `make_shapes(6000, seed=0)` and test `make_shapes(1000, seed=1)`, both unchanged. No other generator seed is used. |
| Validation split | 1000 of the 6000 training images, **stratified by class**, split seed 4216, fixed. The other 5000 are the *dev-train* set. The split indices are saved to `outputs/experiments/split_indices.json`. |
| Development runs | Train on dev-train (5000) and evaluate on validation (1000) after every epoch. |
| Seeds | PyTorch seeds 0, 1, 2 for every configuration; 0–4 for finalists and inconclusive cases. Data seeds never change. |
| Primary metric | Validation **mean IoU**, mean over seeds. Secondary: IoU ≥ 0.75. Guard: class accuracy. |
| Test set | Loaded only by `final_evaluation.py`, which refuses to run until `outputs/final/decisions_frozen.json` exists. Every test access is logged to `outputs/final/test_access_log.jsonl`. |
| Final models | After the freeze, every configuration is retrained on all 6000 images with predetermined settings (fixed epoch count; early-stopping configurations use the median best epoch of their development runs). Each is then evaluated once on the test set. |
| Fair comparison | Same split, same seeds, same metrics, same hardware type (Modal T4) for all development runs. One change per experiment, measured against a named reference configuration. |

**Decision rule (fixed in advance).** Let Δ be the difference in mean validation mean IoU (configuration − reference) and SE = √(s₁²/n₁ + s₂²/n₂) over seeds.
- **Keep:** Δ > 2·SE, and validation accuracy does not fall by more than 0.5 percentage points.
- **Inconclusive:** 0 < Δ ≤ 2·SE. The configuration and its reference are re-run with seeds 3 and 4, and the rule is applied again to all 5 seeds. If it is still inconclusive, it is reported as "no clear benefit" and not kept, unless it is free (no training cost and no parameters).
- **Reject:** Δ ≤ 0, or the accuracy guard fails.
- The evidence is weighed with IoU ≥ 0.75 as a tie-breaker. No decision uses test data.

## 2. Code structure

| File | Purpose |
|---|---|
| `shapevision/data.py` | Original generator, stratified split, data fingerprint, box-consistent augmentation, guarded test loader |
| `shapevision/models.py` | One configurable CNN: baseline layout (verified identical to `baseline.py`), BatchNorm, CoordConv, soft-argmax head, adaptive/global pooling, depthwise-separable convolutions |
| `shapevision/losses.py` | Box conversions, smooth-L1, IoU/GIoU/DIoU losses, distillation loss |
| `shapevision/metrics.py` | Predictions, the four metrics, breakdowns, MACs counter |
| `shapevision/train.py` | Config-driven training loop: schedules, early stopping, checkpoints, exact resume, timing |
| `shapevision/experiments.py` | Experiment registry. It writes one JSON file per configuration to `configs/` |
| `run_experiments.py` | Local runner (CPU or GPU) |
| `modal_train.py` | Modal entry point: parallel runs, budget guard, persistent volume, automatic result download |
| `tests/` | `unittest` correctness tests; no extra dependency |
| `final_evaluation.py`, `enhanced.py`, `infer.py` | Frozen test evaluation, end-to-end final model, offline inference |

## 3. Phase 2 — individual enhancements (one change each, 3 seeds)

| ID | Category | Single change | Reference | Hypothesis |
|---|---|---|---|---|
| `p2_baseline` | — | `baseline.py` recipe on the dev split | — | Controlled reference |
| `p2_epochs30` | Training | 6 → 30 epochs | baseline | Model is undertrained at 6 epochs |
| `p2_earlystop` | Training | Keep the best validation epoch of `p2_epochs30` (no extra training) | epochs30 | Guards against late overfitting |
| `p2_cosine` | Training | Cosine learning-rate decay | baseline | Smaller final steps reduce the noise of the last epoch |
| `p2_adamw` | Training | AdamW, weight decay 0.05, 30 epochs | epochs30 | Regularises the 524k-weight dense layer |
| `p2_boxw{1,2,10,20}` | Loss | Box-loss weight 5 → 1, 2, 10, 20 | baseline | The weight 5 was hand-chosen |
| `p2_giou`, `p2_diou` | Loss | Smooth-L1 → GIoU / DIoU (weight 2) | baseline | Optimise the evaluation measure directly; scale-invariant, so it helps small objects |
| `p2_sl1_giou` | Loss | Smooth-L1 (5) + GIoU (2), as in DETR | baseline | Fine-grained L1 gradients plus IoU alignment |
| `p2_bn` | Architecture | BatchNorm after each convolution | baseline | Better-conditioned, faster optimisation |
| `p2_coordconv` | Architecture | Add x and y coordinate input channels | baseline | Gives features explicit position |
| `p2_softargmax` | Architecture | Centre predicted by a spatial soft-argmax over a 16×16 heat map | baseline | Translation-equivariant, sub-pixel centre estimate |
| `p2_hflip` | Data | Horizontal flip (p = 0.5, x′ = 63/64 − x) | baseline | Mirror images are valid samples; twice the effective data |
| `p2_hvflip` | Data | Horizontal and vertical flips | baseline | Tests the Phase 1 warning that a vertical flip inverts triangles (out of distribution) |
| `p2_square` | Post-processing | Report w = h = mean(ŵ, ĥ) (no training) | baseline | Uses the property w ≡ h found in Task 1 |

**Expansion rules.**
- Noise or contrast augmentation is added only if the baseline failure analysis shows contrast- or clutter-related failures.
- A loss variant is expanded only if an IoU loss helps.

**Phase 2 outputs.** `docs/PHASE_2_RESULTS.md` with:
- comparison table;
- learning curves;
- IoU distributions;
- breakdown by class, size and position;
- worst predictions;
- ablation.

## 4. Phase 3 — combination and optimisation

1. **Long-schedule reference R.** The baseline with the best training recipe from Phase 2.
2. **Forward selection.** Add each kept enhancement to R one at a time and apply the same decision rule. This tests for interactions instead of assuming additivity.
3. **Final combination.** Run the combined model with 5 seeds, then a **leave-one-out ablation**: remove each component in turn.
4. **Targeted search.** On Modal, about 12–16 configurations × 2 seeds covering learning rate, epochs, loss weights and width. The best 3 are re-run with 5 seeds. No exhaustive grid.
5. **Teacher.** Select the high-accuracy teacher by validation mean IoU and save it with its full configuration.

The targets (validation): accuracy ≥ 0.99, mean IoU ≥ 0.90, IoU ≥ 0.75 ≥ 0.95. They are research targets; actual outcomes are reported.

**Amendments of 15 Dec 2026, made after the Modal workspace was disabled (Section 6) and before the stage C results were analysed.**
- **Compute.** All remaining runs train on the local PC (Ryzen 5 7600X, 6 runs in parallel × 2 threads). Training times of these runs are measured under that load and are recorded as such (`concurrent_runs` in `metrics.json`). The training times in the final table are measured separately, one run at a time.
- **Stage C finalists.** The 3 configurations with the largest 2-seed screening gain are completed to seeds 0–2 and judged with the decision rule against C on the same seeds. Seeds 3–4 are added only if the result is inconclusive, as in Phase 2.
- **Stage D.** If two or more changes are kept, their combination is run on seeds 0–2.
- **Teacher.** The configuration with the highest mean validation IoU among C, the kept stage C changes and stage D, subject to the accuracy guard.
- **Phase 4 student recipe** (revised at 19:12, after the stage C screening had shown that the strongest training changes, 60 epochs and batch size 32, multiply training time; no Phase 4 run existed yet).
  - The student ladder (sizes, distillation, ablations) uses **C's 30-epoch recipe**, so every student costs about one C run on the local CPU.
  - The training changes kept in stage C are then tested **once, as a single change on the selected student**, with the same decision rule. If kept, they become part of the recommended model.
  - Architecture changes (width, depth) define the teacher; for the students they are size choices.
- **Scheduling, which does not affect any decision.**
  - Stage D's runs, and its full-data run with seed 0, start together with the finalists' seed-2 runs. They are discarded if fewer than two changes are kept.
  - Full-data runs never inform a decision.
- **Full-data retraining for the test evaluation.** Retrained with seeds 0–2:
  - every Phase 2 configuration (already done on Modal);
  - every Phase 3 configuration that was kept or is a candidate final model;
  - every Phase 4 configuration.

  Ablations, rejected Phase 3 changes and screening runs are reported on validation only, and their test columns stay empty.

## 5. Phase 4 — compression

1. **Students.** Students of about 150k, 75k, 50k and 25k parameters, built from:
   - adaptive pooling that keeps a coarse spatial grid;
   - smaller dense layers;
   - narrower channels;
   - depthwise-separable convolutions;
   - lightweight or soft-argmax heads.
2. **Training and distillation.** Each student is trained directly and with knowledge distillation from the teacher: softened logits for classification and teacher boxes for regression, plus the ground-truth losses. Both use the same recipe and 3 seeds.
3. **Deployment formats.**
   - ONNX export, with outputs checked against PyTorch.
   - ONNX Runtime INT8 static quantisation, calibrated on training images only.
4. **Measurements** (on the project PC, locally):
   - parameters;
   - file sizes, measured separately from theoretical parameter storage;
   - MACs, counted analytically per layer;
   - latency: median and p95 at batch 1, after warm-up, with a fixed thread count;
   - throughput;
   - memory;
   - accuracy.
5. **Selection rule (fixed now).** The recommended deployment model is the smallest model whose mean validation IoU is ≥ 0.90 and within 0.010 of the best model, with validation accuracy ≥ 0.99. If none qualifies, the Pareto-front model with the best trade-off is chosen, with the reason given.

## 6. Modal plan and budget

| Item | Plan |
|---|---|
| Account | Authenticated (profile verified; CLI and client 1.7.0). |
| Rates | From `modal billing rates`, 15 Dec 2026: T4 $0.54/h, L4 $0.74/h, CPU $0.0473/core-h; memory $0.00000222/GiB-s from the pricing page. |
| Hardware | Planned: T4 by default. **Actual: CPU containers** (4 physical cores, 8 threads). The T4 smoke test was refused because the workspace has no payment method. |
| Budget | $5 cap, enforced by `modal_train.py`. Each launch is refused if the ledger total plus the batch's worst-case cost (jobs × timeout × hourly rate) would exceed the cap. |
| Ledger and checks | Every batch is logged in `outputs/modal/usage_ledger.jsonl` and compared with `modal billing summary`. |
| Execution | First a smoke test (1 job, 1 epoch), then batches. `max_containers`, the timeout and the job limit are configurable. `scaledown_window` is 10 s to limit billed idle time. Runs are ephemeral (`modal run`), so no service stays deployed. |
| Persistence | Modal volume `cs6-shapevision-runs` holds per-run checkpoints, so an interrupted run resumes from its last epoch. Final weights, metrics and predictions are returned and saved locally automatically. Finished runs are skipped on relaunch. |
| Security | The token stays in `~/.modal.toml`. It is never read, printed or copied into the project. |
| Recommended | Also set a workspace spend limit in the Modal dashboard (Usage & Billing). |
| **Outcome (15 Dec 2026)** | Modal's billing report shows about $1.35 for this app, roughly 1.3–1.4× the ledger estimate, because CPU use above the 4-core request is billed. The workspace had only **$1.00** of credit and no payment method, so Modal **disabled the workspace** during Phase 3 stage B. Of that batch, 20 of 32 jobs had finished; the rest were trained locally. Modal is no longer used. The estimate in `modal_train.py` now includes the measured billing factor. |
| **New workspace (15 Dec 2026, from about 20:10)** | At the user's instruction, all remaining training runs on Modal in the new workspace. The first refusals ("exceeded its spend limit") came from the **old** workspace: the CLI and SDK still used the old profile, because the new token had not been written on this PC. After the user's login, the new profile is active. `modal_train.py` now prints the profile in use, refuses a mismatch with `--workspace`, and records the profile and the container's identity in the ledger. A one-epoch smoke test succeeded in the new workspace. |
| **Hardware actually used (from about 20:10)** | **T4 + 2 CPU cores**, the cheaper option in a measured 2-epoch benchmark: about $0.0005 per epoch for the stage D model, versus $0.0008 on a 4-core CPU container. Rates are those listed above, multiplied by the billing factor of 1.4. The $5 cap covers **both workspaces together**: the ledger carries the old workspace's actual cost, $1.21. |
| **Final cost (15 Dec 2026)** | From Modal's billing reports: old workspace $1.21 + new workspace $1.01 = **$2.23 of $5**. The ledger's conservative estimate is $3.31. No app or deployment is left running; only the run volume remains. |
| Runs per platform | Phase 2 and Phase 3 stages A–B: Modal CPU containers (old workspace). Part of stages A–C and the C/stage-A full retrains: **local CPU** (48 runs, labelled `platform: local`). Stage D, the remaining Phase 3 full retrains and all of Phase 4: **Modal T4** (new workspace). Validation decisions compare runs on the same seeds; the platform changes training time, not the protocol. |

## 7. Deliverables

- `enhanced.py` and `modal_train.py`;
- the `shapevision/` modules;
- `configs/`;
- `run_experiments.py`, `final_evaluation.py` and `infer.py`;
- `tests/`;
- checkpoints: the teacher and the lightweight model;
- the ONNX and INT8 models;
- `results_template.csv`, with every attempt;
- detailed logs in `outputs/experiments/`;
- `docs/PHASE_2_RESULTS.md`, `PHASE_3_RESULTS.md` and `PHASE_4_RESULTS.md`;
- README, requirements and handoff updates.

The dashboard, the report and the presentation are out of scope for now.
