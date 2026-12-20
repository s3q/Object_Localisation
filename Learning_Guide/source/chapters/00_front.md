::front How to use this guide

This guide teaches one project completely: ShapeVision AI, Case Study 6 of ECCE4216. A small neural network looks at a 64 × 64 picture, names the object in it and draws a box around it. You need basic Python and school mathematics. Everything else is explained when it is first used. The aim is simple: after reading it, you can rebuild the whole project yourself from an empty folder and explain every decision.

#### Three ways to read it

- *Learn the ideas:* Chapters 1 to 4 in order, then 7, 8 and 13.
- *Rebuild the project:* Chapter 15, with Chapters 3, 5 and 11 beside you.
- *Prepare for questions:* the chapter summaries, then Chapter 16.

#### The five models to remember

::table | | widths=2.4,3.1,7.0,2.2,2.6 align=lllrc size=9
| Name in the text | Name in the files | What it is | Parameters | Test mean IoU |
| baseline | `p2_baseline` | the course network, 6 epochs | 548,615 | {{tm3:p2_baseline}} |
| R | `p2_epochs30` | the same network, 30 epochs: the reference of Phase 3 | 548,615 | {{tm3:p2_epochs30}} |
| C | `p3_comb` | R + cosine decay + soft-argmax + GIoU loss | 548,422 | {{tm3:p3_comb}} |
| D, the teacher | `p3_d` | C + deeper blocks + 60 epochs + batch size 32: the most precise model | 596,918 | {{tm3:p3_d}} |
| **final model** | `p4_s50_long` | the small model that was chosen and deployed | **44,326** | **{{tm3:p4_s50_long}}** |
::end

#### How to recognise evidence

- {M} A result that was recorded in this project. The file or table is named.
- {P} An explanation that fits the results and the literature but was not tested by its own experiment.
- *Validation* numbers come from 1,000 held-out training images. They were used for every decision. *Test* numbers come from the 1,000 test images. They were measured once, after all decisions were frozen. The two are never mixed: each table says which it shows.
- “0.9590 ± 0.0004” means the average and the standard deviation (SD) over several trainings. “Δ ± 2 SE” means a difference and twice its standard error (@sec-rule).

#### Conventions

- Code excerpts are copied automatically from the project files, with their real line numbers. If you open the file, you see the same lines.
- Pixel positions start at 0. Pixel (row *r*, column *c*) has its centre at x = *c*, y = *r*.
- 1 KiB = 1,024 bytes. M = million. A MAC is one multiplication followed by one addition.
- Times of day are local (UTC + 4) unless marked UTC.
- Numbers in brackets such as [@goodfellow2016] lead to the references at the end.

::note What was done for this guide
The guide was written from the source code, the 354 recorded training runs, the configuration files, the logs and the saved predictions. No model was trained, no cloud job was started and the test set was not evaluated again. Some figures use the frozen models on newly generated pictures; they are demonstrations, not results. Where two project documents disagree, the raw records decide. @app-notes lists every such case.
::end
