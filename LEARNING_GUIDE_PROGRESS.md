# Learning guide: progress file

**Task (19 Dec 2026).** Write a separate, comprehensive learning document about this project: `Learning_Guide/ShapeVision_Complete_Development_Guide.docx` and `.pdf`, `Complete_Experiment_History.xlsx`, `Reproduction_Cheat_Sheet.pdf`, `figures/`, `source/`.
For the personal study of one team member: an electrical engineering student with basic machine-learning knowledge. Teach, do not summarise. About 40–70 pages, longer if necessary, no needless repetition.

**Rules from the request.**
- Do not change the six-page report, the research, the frozen models or the results. No training, no Modal jobs, no new test evaluation, no deletions, no commit, no push.
- Cross-check every claim against code, configurations and raw logs. State what cannot be verified. Never mix validation and test numbers.
- The repository is public: no personal names, student IDs, e-mail addresses, cloud account names or home-folder paths in the guide.

**Structure requested.** 16 chapters: 1 fundamentals, 2 data set, 3 baseline CNN line by line, 4 baseline training and metrics, 5 Phase 2 (every single enhancement), 6 Phase 3 (R, C, D, stages A–D), 7 soft-argmax, 8 compression, 9 distillation, 10 quantisation and ONNX, 11 training-data history, 12 Modal, 13 results, 14 dashboard, 15 reproduction tutorial, 16 at least 50 questions plus exercises with solutions. For every experiment the 20 points of section 2 of the request. Cover, clickable contents, lists of figures and tables, glossary, equations, highlighted code, references, chapter summaries and key points.

## How the guide is built (for a session that resumes)

- **Environment.** A separate virtual environment with python-docx 1.2, lxml, latex2mathml, Pygments, pymupdf, openpyxl, pandas (it lived in the old session scratchpad `.../s/912209559640/scratchpad/guideenv`; recreate it with `pip install -r Learning_Guide/source/requirements-guide.txt` if it is gone). Figures use the project `.venv` (read-only inference). Word (COM) finishes the document.
- `source/build_history.py` (project .venv) → `source/data/` runs.csv (354 records), attempts.csv (61), epochs.csv, ledger.csv, counts.json. Every number in the guide comes from here.
- `source/figures_a.py` … `figures_d.py` (project .venv) → `figures/*.png` (+ .svg for diagrams). Chapters 1–4, 5–7, 8–10, 11–14 + cover.
- `source/chapters/NN_*.md` → `source/build_guide.py` (guide env) → docx; markup described at the top of build_guide.py. `cards.py` holds the explained part of the experiment cards, `guide_data.py` the tables, values `{{v:p3_d}}` and references.
- `source/finish_docx.ps1 in.docx out.docx out.pdf` lets Word update contents, lists, fields and export the PDF with bookmarks.
- Trial build of some chapters: `bash build.sh 05,06` (in the scratchpad: builds t.docx, t.pdf, page images pg/qN.png).
- **Final build (20 Dec 2026).** `python build_guide.py --out <tmp>/full.docx`, then `finish_docx.ps1 <tmp>/full.docx ../ShapeVision_Complete_Development_Guide.docx ../ShapeVision_Complete_Development_Guide.pdf` (43 s), then `python clean_office.py` on the docx.
- **Workbook.** `python build_workbook.py <tmp>/book.xlsx` → `finish_workbook.ps1 <tmp>/book.xlsx ../Complete_Experiment_History.xlsx` (Excel calculates the 567 formulas) → `python clean_office.py ../Complete_Experiment_History.xlsx`. Sheets: Read me, Summary (42 formula checks against the guide), Attempts (61), Runs (354), Epochs (7,938), Cloud batches (18).
- **Cheat sheet.** `python build_cheatsheet.py` → `../Reproduction_Cheat_Sheet.pdf` (HTML printed by headless Edge with a temporary profile; numbers from `guide_data.value()` and `outputs/`, commands and lists parsed from the chapters, parameter and MAC sums asserted).
- **`clean_office.py`** replaces the Office user name that Word and Excel write into "last modified by" and removes Excel's absPath (the folder it saved in). Always run it after Word or Excel has saved a file.

## Status

| Step | Status |
|---|---|
| 0 Set-up, progress file | done |
| 1 Investigation of code, configurations, raw logs; run database (`source/data/`) | done |
| 2 Builder (`build_guide.py`, `guide_docx.py`, `guide_data.py`, `cards.py`, `finish_docx.ps1`) | done |
| 3 Figures (67 for chapters 1–14 and the cover), all inspected | done |
| Ch 0 front matter (how to use, models, evidence, conventions) | done, rendered |
| Ch 1 fundamentals | done, rendered and inspected |
| Ch 2 data set | done, rendered and inspected |
| Ch 3 baseline CNN line by line | done, rendered and inspected |
| Ch 4 training and evaluation | done, rendered and inspected |
| Ch 5 Phase 2 (17 changes, 16 cards) | done, rendered and inspected |
| Ch 6 Phase 3 (stages A–D, 11 cards) | done, rendered and inspected |
| Ch 7 soft-argmax | done, rendered and inspected |
| Ch 8 compression | done, rendered and inspected |
| Ch 9 distillation | done, rendered and inspected |
| Ch 10 quantisation and ONNX | done, rendered and inspected |
| Ch 11 training-data history | done, rendered and inspected |
| Ch 12 Modal | done, rendered and inspected |
| Ch 13 final results | done, rendered and inspected |
| Ch 14 dashboard | done, rendered and inspected |
| Ch 15 reproduction from scratch | done, rendered and inspected (reference code verified by check_reproduce.py) |
| Ch 16 questions and exercises | done, rendered and inspected (56 questions, 14 exercises; solutions computed by script) |
| Appendices (all attempts, training history, cloud batches, notes and discrepancies, glossary, references) | done, rendered and inspected (Appendix C headings fixed to C.1-C.3; glossary fits two pages) |
| Full build docx + pdf, workbook, cheat sheet | ALL DONE: guide docx + pdf (127 pages, every page inspected, 152 bookmarks); workbook (build_workbook.py + finish_workbook.ps1; 6 sheets, 567 formulas, 0 errors, all 42 Summary checks OK); cheat sheet (build_cheatsheet.py, 4 pages, every page inspected) |
| Quality control | DONE 20 Dec 2026: all 127 guide pages + 4 cheat-sheet pages inspected (fixes: Appendix C headings C.1-C.3, glossary row, two landscape headers, cheat-sheet clipping and alignment); pdfcheck clean; 45/45 code excerpts equal the files line by line; check_reproduce.py ALL CHECKS PASSED; workbook 0 formula errors, 42/42 checks OK; privacy scan 0 hits (after clean_office.py); 22/22 frozen checksums OK; test access log 1 entry; Word and Excel open the files; nothing outside Learning_Guide/ changed; no commit |

## Verified facts and discrepancies found (for Appendix C)

- Run counts: 193 development + 129 full-data = 322 counted runs; + 5 timing-only = 327 ("training runs" in the docs); 13 Phase 1 runs of `baseline.py`, 11 smoke records, 3 superseded local runs; 354 records in all. 43 configurations retrained on full data (129 runs); 44 tested configurations / 132 test models (p2_earlystop is retrained with 28 epochs; p2_square reuses the baseline's full runs).
- Cloud: 18 batches, 300 jobs requested, 288 completed (12 refused when the first workspace was disabled); 488 "container jobs" in the audit counts something else (not reproduced from the ledger; noted). Billed 1.2148 + 1.0127 = 2.2275 USD; ledger estimate 3.313 USD; the plan's "about 1.35 USD" was the app usage shown before credits, the final bill for the app was 1.2148.
- Finished timestamps in metrics.json: Modal runs in UTC, local runs in local time (UTC+4).
- train.py/models.py docstrings name `tests/test_models.py`; the test is `tests/test_training.py`.
- Distillation numbers in PHASE_4/PHASE_5 docs (smooth-L1 0.0008 vs 0.0006, GIoU 0.086 vs 0.070) do not match the epoch-30 dev means in the run records (0.00091 vs 0.00048; 0.090 vs 0.067); the direction is the same. The guide uses the raw records.
- Phase 2 doc "IoU fluctuates ±0.02 epoch to epoch": raw mean |change| epochs 20–30 is 0.014 (max 0.037).
- Test file of the deployed model 0.9539 vs three-seed mean 0.9523; teacher 0.9598.
