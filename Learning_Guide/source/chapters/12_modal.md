# Training in the cloud with Modal {#ch-modal}

::goals
- Understand why and how the experiments ran in rented cloud containers.
- Read `modal_train.py` function by function: image, function, volume, parallel map, budget guard, ledger.
- Know which hardware trained which runs, what went wrong, and what it cost.
::end

## Why the cloud?

{M} One 30-epoch run of C took about 114 s in a cloud CPU container; on the local PC, with six runs sharing the processor, one run took 6 to 20 minutes. Phase 2 alone needed 48 runs. Modal [@modaldocs] rents containers by the second and starts many at once. {M} The 48 Phase 2 runs finished in 182 s of wall time, using 1,640 container-seconds in parallel.

What runs where:

- **On the local PC:** the code, the experiment registry, the decision of what to run, the budget check, and afterwards all analysis, figures, ONNX export, benchmarks and the dashboard. The test set never left the PC (it was not even generated in the cloud).
- **In the cloud:** only the training of one configuration with one seed, in its own container. Each container generates the 6,000 training images itself and proves with a SHA-256 checksum that they are identical to those of the PC.

## How Modal works {#sec-modal-concepts}

::table tab-modal-terms | Modal concepts used by the project | widths=3.2,13.8 align=ll
| Concept | Meaning |
| App | a named group of cloud functions that exists while `modal run` runs (here `cs6-shapevision`) |
| Image | the software inside a container: here Debian, Python 3.13, torch 2.15.0, numpy 2.5.5 and the project package |
| Function | a Python function that runs in a container; decorated with `@app.function(...)` with its hardware, time limit and retries |
| `map` | calls a function once for each item of a list; every call can get its own container |
| Volume | a disk that survives containers; used for checkpoints after every epoch |
| local entrypoint | the part of the program that runs on your own PC and starts the cloud calls |
::end

::code modal_train.py:60-66 | The image, the app and the volume

`add_local_python_source('shapevision')` copies the project package into the image when the container starts, so the cloud trains with exactly the local code. `CUBLAS_WORKSPACE_CONFIG` is needed for deterministic matrix products on a GPU [@torchrandom].

## `modal_train.py` function by function {#sec-modal-code}

::table tab-modal-functions | The functions of `modal_train.py` | widths=3.6,2.0,11.4 align=lcl
| Function | Lines | What it does |
| `run_job` | 69–109 | runs in the cloud: regenerates and checks the data, loads a teacher if needed, calls `train_run`, saves to the volume, returns the result files and the identity of the hardware (never credentials) |
| `live_rates` | 115–127 | asks Modal for the current prices; falls back to rates recorded in the file |
| `ledger_total` | 130–139 | adds up the estimated cost of finished batches and the worst case of batches that are still running |
| `seconds_per_epoch_estimate` | 142–155 | predicts the run time from earlier runs of the same configuration |
| `expand_configs` | 158–167 | turns `phase2` into the list of all Phase 2 configurations |
| `save_result` | 170–177 | writes the result files locally; `metrics.json` last, so a half-written run never looks finished |
| `download_finished` | 180–204 | copies runs from the volume that were finished but not downloaded |
| `main` | 207–327 | the local entrypoint: plan, check the budget, reserve, run in parallel, save, write the ledger |
::end

::code modal_train.py:69-97 | The cloud side. `retries` restarts a failed container once; the run then continues from its last checkpoint

::code modal_train.py:263-289 | The budget guard: a launch is refused if the money already spent plus the worst case of the new batch would exceed 5 USD

The *worst case* assumes that every job runs until its time limit. Because several batches could be launched at the same time, each launch first writes a *reservation* with its worst case into the ledger, and `ledger_total` counts open reservations as spent.

::code modal_train.py:290-311 | The parallel calls. `order_outputs=True` returns the results in the order of the jobs; failures are recorded instead of stopping the batch

**Checkpoints and resumption.** `train_run` writes `last.pt` with the model, the optimiser state and all random-number states after every epoch (`shapevision/train.py`, lines 212–218), atomically through a temporary file. If a container dies, Modal retries the job once, and the new container finds `last.pt` on the volume and continues exactly where it stopped. {M} No recorded run needed this.

## Which hardware trained which runs {#sec-hardware}

::table tab-hardware | Counted runs by hardware (from `metrics.json`) | widths=5.6,2.8,2.8,5.8 align=lrrl
| Hardware | Development runs | Full-data runs | Used for |
| Modal CPU container, 4 cores, 8 threads | 98 | 51 | Phase 2; Phase 3 stage A and the first 20 jobs of stage B |
| local PC, Ryzen 5 7600X, 2 threads per run, up to 6 runs at once | 35 | 10 | rest of stage B, stage C; full-data runs of C and three stage-A changes |
| Modal T4 GPU with 2 CPU cores | 60 | 68 | stage D, all of Phase 4, the remaining full-data runs |
| **total** | **193** | **129** | |
::end

The change of hardware did not change the experiments: the same code, the same data checksum and the same seeds were used everywhere, and every comparison is paired on seeds. It changed the *times*: {M} the 6-epoch baseline took 26 s in a CPU container, 3.5 s on a T4 and 17.6 s on the PC. For a fair time comparison, five configurations were retrained once on a T4 only to measure their time (`timing` runs, never evaluated).

**Why a T4 with two CPU cores?** {M} A two-epoch benchmark of the teacher on 15 December (`outputs/modal/bench_*.log`) took 9.3 s per epoch in a 4-core CPU container at 0.31 USD per hour, and 1.9 s per epoch on a T4 at 0.93 USD per hour: about 0.0008 and 0.0005 USD per epoch. The GPU is three times more expensive per hour and five times faster.

## What went wrong, and how it was handled {#sec-incidents}

1. **The GPU was refused.** The first smoke test on a T4 failed: the free workspace had no payment method (“Please add a payment method to use T4 GPU functions”, recorded in `docs/PHASE_2_RESULTS.md`). All of Phase 2 and stages A–B therefore ran in CPU containers.
2. **The workspace was disabled.** {M} At about 17:24, after 20 of the 32 jobs of stage B, Modal stopped the batch with “workspace … is disabled”: the free credit of 1 USD was used up. The ledger records the 12 missing jobs. They and stage C were trained on the local PC with the same code (`run_experiments.py`).
3. **The wrong account was used.** After a new workspace was created, the first launches were refused with “has exceeded its spend limit”. {M} The investigation showed that the command line still used the old profile. After a new login, the script printed the active profile, and an option `--workspace` was added that refuses to start if the active profile is a different one (lines 214–218).
4. **The estimate was wrong in both directions.** The first workspace billed about 1.4 times the ledger estimate (CPU use above the requested 4 cores is billed). The ledger was raised to the billed amount and later batches were estimated with a factor 1.4 (`BILLING_FACTOR`, line 57). In the second workspace this factor made the estimate about twice the bill. Both errors are on the safe side for the budget guard after the correction.

## What it cost {#sec-cost-modal}

::data tab-cloud | Every cloud batch (from `outputs/modal/usage_ledger.jsonl`; account names removed). The estimate is the project's own, not the bill. | cloud

::fig fig-cost | ch12_cost.png | 14.6 | Billed cost and own estimate per workspace. | Stacked bars of billed and estimated cost against the budget of 5 USD

::table tab-bill | Reconciliation of the costs | widths=6.4,2.4,2.4,5.8 align=lrrl
| Item | First workspace | Second workspace | Source |
| own estimate of the batches | 0.8614 | 2.0978 | sum of the batch entries of the ledger |
| billed by Modal for this app | **1.2148** | **1.0127** | `billing_check` entries (sum of the per-app costs) |
| **billed in total** | | **2.2275 USD** | 45 % of the 5 USD budget |
| ledger total | | 3.313 USD | the estimates plus a correction of 0.3534 that raised the first workspace to its bill |
::end

::check Three different cost numbers
`docs/PHASE_3_RESULTS.md` mentions “about 1.35 USD” for the first workspace. That number is the summary line of all short-lived apps of the month as shown at 17:40, before the per-app report was read; the per-app costs of the project's seven app runs add up to 1.2148 USD, which the ledger uses. The difference cannot be traced further from the recorded files. The audit's count of “488 container jobs” adds the 188 jobs of the reservations to the 300 jobs of the batches; the batches themselves contain 300 requested and 288 completed jobs.
::end

## How to run it yourself (commands only) {#sec-modal-commands}

The following commands show the use; they were not executed for this guide. Never print, copy or commit the token that `modal token new` stores.

::snippet bash | Example commands
# the client, in the project environment
pip install modal
# login in the browser; the token is stored in your user folder
modal token new
# which account will be used?
modal profile current
# 1-epoch check
modal run modal_train.py --configs p2_baseline --seeds 0 --epochs 1 --smoke
# plan and cost only
modal run modal_train.py --configs p2_giou --seeds 0,1,2 --dry-run
# CPU containers
modal run modal_train.py --configs phase2 --seeds 0,1,2
# a T4 per job
modal run modal_train.py --configs p3_d --seeds 0,1,2 --gpu T4 --cpu 2
# all 6,000 images
modal run modal_train.py --configs p3_d --seeds 0,1,2 --split full --gpu T4 --cpu 2
# fetch finished runs after a lost connection
modal run modal_train.py --download
# compare the bill with the ledger
modal billing report --for "this month"
::end

Everything also runs without Modal: `python run_experiments.py p2_giou --seeds 0 1 2` trains locally with the same code.

::summary
- The cloud trained one configuration and one seed per container, many at a time; the PC planned, checked and analysed.
- Every container regenerated the data and proved its identity with a checksum. Checkpoints after every epoch made runs resumable.
- Hardware: 149 runs in cloud CPU containers, 45 on the local PC, 128 on cloud T4 GPUs.
- A budget guard with reservations kept the total at 2.23 USD billed out of 5 USD.
::end
