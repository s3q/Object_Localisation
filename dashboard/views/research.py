"""Page 9: findings with their evidence, the project documents, the verification audit, references and AI use."""
import os
import re

import pandas as pd
import streamlit as st

import common

common.require_data()
common.page_header('Research & references', 'What was tried, what worked and what did not, with the recorded evidence; the full '
                   'project documents; and the sources behind the methods.')

tab_find, tab_docs, tab_audit, tab_refs, tab_ai = st.tabs(['Findings', 'Documents', 'Verification', 'References', 'AI use and credits'])

# ------------------------------------------------------------------------------------------------ findings
# table file, configuration, idea, explanation. Numbers come from the decision tables, the explanation from the phase documents.
IDEAS = [
    ('phase2_comparison', 'p2_epochs30', '30 epochs instead of 6', 'The baseline was undertrained. The largest single gain.'),
    ('phase2_comparison', 'p2_softargmax', 'Soft-argmax centre head', 'The centre is read from a heat map, so position needs no dense-layer weights.'),
    ('phase2_comparison', 'p2_giou', 'GIoU loss instead of smooth-L1', 'Optimises overlap directly; helps small objects most.'),
    ('phase2_comparison', 'p2_diou', 'DIoU loss', 'Better boxes, but class accuracy fell below the guard at 6 epochs.'),
    ('phase2_comparison', 'p2_boxw10', 'Box-loss weight 10 instead of 5', 'A small gain within seed noise, even with 5 seeds.'),
    ('phase2_comparison', 'p2_cosine', 'Cosine decay at 6 epochs', 'No effect: there is no late-training noise to remove in 6 epochs.'),
    ('phase2_comparison', 'p2_bn', 'BatchNorm', 'Validation losses jumped between epochs: the running averages lag behind fast-changing weights.'),
    ('phase2_comparison', 'p2_coordconv', 'CoordConv (x and y input channels)', 'Slowed early learning; the flattened 8 × 8 map already encodes position.'),
    ('phase2_comparison', 'p2_adamw', 'AdamW with weight decay 0.05', 'No effect: the model hardly overfits.'),
    ('phase2_comparison', 'p2_hflip', 'Horizontal flips', 'Within noise: new images come from the same generator, so flips add little.'),
    ('phase2_comparison', 'p2_hvflip', 'Horizontal and vertical flips', 'Upside-down triangles never occur in the data and confuse the classifier.'),
    ('phase3_stageA', 'p3_cos', 'Cosine decay at 30 epochs', 'Now it helps: it removes the epoch-to-epoch noise of a constant learning rate.'),
    ('phase3_stageA', 'p3_cos_bn', 'BatchNorm with cosine decay', 'Still worse for boxes: batch-statistics noise hurts sub-pixel regression.'),
    ('phase3_stageB', 'p3_comb', 'C: the kept changes combined', 'Cosine + soft-argmax + smooth-L1 + GIoU. Gains overlap, so the sum is smaller than the parts.'),
    ('phase3_stageC', 'p3_hp_deep', 'Two convolutions per block', 'More capacity where the boxes are computed; 48k extra parameters.'),
    ('phase3_stageC', 'p3_hp_ep60', '60 epochs', 'C was still improving when its schedule ended.'),
    ('phase3_stageC', 'p3_hp_bs32', 'Batch size 32', 'Twice the update steps for the same number of epochs.'),
    ('phase3_stageD', 'p3_d', 'Teacher D: all three together', 'The most accurate model of the study.'),
    ('phase4_comparison', 'p4_s25_regress', '25k student without soft-argmax', 'Pooling removes position. Without the heat map, localisation collapses.'),
    ('phase4_comparison', 'p4_s50_kd', 'Distillation from the teacher', 'The soft-label loss took gradient share from the box losses; exact labels left nothing to distil for boxes.'),
    ('phase4_comparison', 'p4_s25_cls5', 'Class-loss weight 5 (25k student)', 'Fixes classification, costs localisation: the small trunk cannot serve both.'),
    ('phase4_comparison', 'p4_s50_long', '60 epochs and batch 32 for the 44k student', 'The same training package that helped the teacher. This is the recommended model.'),
]

with tab_find:
    common.evidence('val')
    s = common.js('summary.json')
    rows = []
    for f, cfg, idea, why in IDEAS:
        r = common.csv(f'decisions/{f}.csv').set_index('config').loc[cfg]
        rows.append({'idea': idea, 'change in mean IoU': r['delta'], '± 2 SE': 2 * r['se'], 'compared with': r['reference'],
                     'verdict': 'kept' if str(r['decision']).startswith('keep') else str(r['decision']), 'why': why, 'phase': f[:6].replace('phase', 'Phase '),
                     'configuration': cfg})
    t = pd.DataFrame(rows)
    st.markdown('**Every idea was judged by the same rule:** kept only if the gain in validation mean IoU exceeds 2 standard errors over '
                'the seeds and class accuracy falls by at most 0.005. Ideas that failed are part of the result.')
    pick = st.segmented_control('Show', ['All', 'Kept', 'Not kept'], default='All', required=True, key='find_show')
    v = t if pick == 'All' else t[(t.verdict == 'kept') == (pick == 'Kept')]
    ref = {'p2_baseline': 'baseline', 'p2_epochs30': 'R: 30 epochs', 'p3_cos': 'R + cosine', 'p3_comb': 'C', 'p4_s25': '25k student', 'p4_s50': '44k student'}
    st.table(pd.DataFrame({'Idea': v.idea, 'Compared with': v['compared with'].map(lambda c: ref.get(c, c)),
                           'Change in mean IoU (± 2 SE)': [f'{d:+.3f} ± {e:.3f}' for d, e in zip(v['change in mean IoU'], v['± 2 SE'])],
                           'Verdict': v.verdict.replace({'reject': 'rejected', 'reject (accuracy)': 'rejected: accuracy fell'}), 'Why': v.why}).set_index('Idea'))
    st.caption('INT8 quantisation was judged by its own rule (at most 0.005 below FP32) and rejected; see Model comparison. '
               'All 61 attempts are in the Experiment explorer.')
    f1 = common.csv('classification/summary.csv').set_index(['split', 'config']).macro_f1_mean['test', 'p2_baseline']
    a, b = st.columns(2, gap='large')
    with a:
        st.subheader('What the study shows')
        st.markdown(f"""- **The weakness was precision, not detection.** The baseline finds almost every object (IoU ≥ 0.5 in 99 % of test images) and names it
  correctly (macro F1 {f1:.4f}), but places its boxes a little off. The main gains came from better optimisation, an overlap-based loss and a better centre estimate.
- **Soft-argmax made compression possible.** It moves localisation out of the dense layer, where 95.6 % of the baseline's parameters were.
- **The compact model is close to the best one**: test mean IoU {s['recommended_three_seeds']['mean_IoU']:.3f} against
  {s['teacher_three_seeds']['mean_IoU']:.3f} for the teacher, with {s['parameters']['teacher'] / s['parameters']['recommended']:.1f} times fewer parameters.
- **Fewer parameters did not mean much less arithmetic.** The convolutions do 95 % of the work and were kept.""")
    with b:
        st.subheader('Limits')
        st.markdown("""- **Synthetic data.** One bright shape on noise. Nothing here says how the models behave on photographs.
- **Specialists.** Outside the training range all models degrade; at 1.5 times the training noise the compact model confuses shapes (see the robustness check).
- **Three to five seeds** per configuration. Small effects cannot be separated from chance: below about 0.02 at 6 epochs, about 0.005 for the final recipes.
- **One validation split** for all decisions. The single test evaluation shows no sign of overfitting to it.
- **Labels are ambiguous by about ± 0.5 px per edge**, because shapes are drawn on whole pixels. This limits the reachable IoU, most for small objects.
- **Latency was measured on one desktop CPU.** Other computers will give other times.""")

# ------------------------------------------------------------------------------------------------ documents
DOCS = {'Answers to the five report questions': 'REPORT_QUESTIONS.md', 'Task 1: data set analysis': 'DATASET_ANALYSIS.md',
        'Task 2: code and model explained': 'MODEL_UNDERSTANDING.md', 'Task 3: baseline reproduction': 'BASELINE_RESULTS.md',
        'Phase 2: single enhancements': 'PHASE_2_RESULTS.md', 'Phase 3: combination and tuning': 'PHASE_3_RESULTS.md',
        'Phase 4: compression and deployment': 'PHASE_4_RESULTS.md', 'Phase 5: verification': 'PHASE_5_VERIFICATION.md',
        'Classification metrics': 'CLASSIFICATION_METRICS.md', 'Robustness check (exploratory)': 'ROBUSTNESS.md',
        'Viva preparation: questions and answers': 'VIVA_PREPARATION.md', 'Model card': 'MODEL_CARD.md', 'Installation and deployment': 'DEPLOYMENT.md'}


@st.cache_data(show_spinner=False)
def sections(file):
    """Document title and its '## ' sections, ready for st.markdown ($ and ~ escaped outside code)."""
    with open(os.path.join(common.DATA, 'docs', file), encoding='utf-8') as f:
        text = f.read()

    def clean(part):
        return re.sub(r'(?<!\\)([$~])', r'\\\1', part)

    pieces = re.split(r'(```.*?```|`[^`\n]+`)', text, flags=re.S)
    text = ''.join(p if i % 2 else clean(p) for i, p in enumerate(pieces))
    head, *rest = re.split(r'(?m)^(?=## )', text)
    title = head.split('\n', 1)[0].lstrip('# ').strip()
    intro = head.split('\n', 1)[1] if '\n' in head else ''
    out = [('Introduction', intro)] if intro.strip(' \n-') else []
    for r in rest:
        h, _, body = r.partition('\n')
        out.append((h[3:].strip(), body))
    return title, out


def show_markdown(text):
    """Markdown with local figures shown through st.image."""
    parts = re.split(r'!\[([^\]]*)\]\(([^)]+)\)', text)
    for i in range(0, len(parts), 3):
        if parts[i].strip():
            st.markdown(parts[i], unsafe_allow_html=True)
        if i + 2 < len(parts):
            p = os.path.join(common.DATA, 'docs', *parts[i + 2].split('/'))
            if os.path.isfile(p):
                st.image(p, caption=parts[i + 1], width='stretch', alt=parts[i + 1])


with tab_docs:
    have = {k: f for k, f in DOCS.items() if os.path.isfile(os.path.join(common.DATA, 'docs', f))}
    c = st.columns([1, 1])
    name = c[0].selectbox('Document', list(have), key='doc_name')
    title, secs = sections(have[name])
    which = c[1].selectbox('Section', ['Whole document'] + [h for h, _ in secs], key=f'doc_sec_{have[name]}')
    st.header(title, divider='gray')
    for h, body in secs:
        if which in ('Whole document', h):
            if h != 'Introduction':
                st.subheader(h)
            show_markdown(body)
    dl = os.path.join(common.DATA, 'downloads')
    ready = sorted(os.listdir(dl)) if os.path.isdir(dl) else []
    if ready:
        st.divider()
        st.markdown('**Submission files**')
        for col, f in zip(st.columns(max(len(ready), 3)), ready):
            with open(os.path.join(dl, f), 'rb') as fh:
                col.download_button(f, fh.read(), f, icon=':material/picture_as_pdf:', key=f'dl_{f}')

# ------------------------------------------------------------------------------------------------ audit
with tab_audit:
    a = common.js('summary.json')['audit']
    c = st.columns(4)
    c[0].metric('Checks passed', f"{a['PASS']} of {a['checks']}")
    c[1].metric('Warnings', a['WARN'], help='Raw training logs contain local paths and cloud account names; packaged copies are redacted.')
    c[2].metric('Failures', a['FAIL'])
    c[3].metric('Test-set evaluations', common.js('summary.json')['test_access_log_entries'], help='One logged access, after every decision was frozen')
    st.markdown('The audit script recomputes every reported number from the saved run records and the saved test predictions. It trains '
                'nothing and never loads the test images. Full text: Documents → Phase 5.')
    icon = {'PASS': 'pass', 'WARN': 'warning', 'FAIL': 'FAIL', 'INFO': 'note'}
    st.dataframe(pd.DataFrame([{'check': r['id'], 'result': icon.get(r['status'], r['status']), 'what is checked': r['title'],
                                'finding': r['summary']} for r in a['rows']]), hide_index=True, height=600,
                 column_config={'finding': st.column_config.TextColumn(width='large'), 'what is checked': st.column_config.TextColumn(width='medium')})

# ------------------------------------------------------------------------------------------------ references
with tab_refs:
    st.markdown('Bibliographic details were checked against the publisher, proceedings or arXiv page of each paper in December 2026. '
                'The methods were implemented from these descriptions; no code was copied. Links need an internet connection.')
    for i, r in enumerate(common.js('references.json'), 1):
        st.markdown(f"{i}. {r['authors']} ({r['year']}). [{r['title']}]({r['link']}). *{r['venue']}*.  \n   Used for: {r['used_for']}.")

# ------------------------------------------------------------------------------------------------ AI use
with tab_ai:
    st.markdown("""#### Use of AI assistance
The code, experiments, documents and this dashboard were produced with **Claude Code (Anthropic)**, working from the course brief and the
team's instructions. The team reviews the work and is responsible for it. The brief allows AI assistants. It asks
that reused code is cited and that every member can explain every line.

#### Course material
`baseline.py` and `shapes.py` are the unchanged course files of ECCE4216, Case Study 6. The application contains its own copy of the image
generator, which is tested to be bit-identical to `shapes.py`.

#### Software
- **At run time:** Python, NumPy, ONNX Runtime, Pillow, pandas, Plotly and Streamlit.
- **For the research:** also PyTorch (training), ONNX, SciPy, scikit-learn and Matplotlib.
- **Training hardware:** Modal cloud (CPU containers and T4 GPUs) and one desktop PC. Total cloud cost: 2.23 USD.

#### Privacy
The application makes no network requests. Uploaded files are processed in memory on this computer and are not stored.""")
