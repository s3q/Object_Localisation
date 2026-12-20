"""Phase 8: the two packages that leave the project folder.

    python tools/build_packages.py                 # dist/ShapeVisionAI(.zip) and dist/ShapeVision_Submission(.zip)
    python tools/build_packages.py --refresh       # after edits in Word or PowerPoint: only renew the report, the slides and
                                                   # the script in dist/ShapeVision_Submission(.zip); finish_submission.bat

1. ShapeVisionAI: the application only (dashboard, command line, ONNX models, recorded results). No PyTorch, no training
   code, no experiment checkpoints, and no report or slides, because those carry names and student IDs.
2. ShapeVision_Submission: everything the project brief asks for (code, results table, report, presentation) with the
   evidence behind it: final models, logs and run records, but not the 341 experiment checkpoints.

Personal strings in text files are replaced in the copies: the home folder by ~, the Windows user name by <user>, and the
strings in the environment variable AUDIT_PRIVATE_PATTERNS (comma separated, e.g. cloud account names) by <private>. The
originals are never changed. Every file of a package is then scanned; a remaining hit stops the build.
Each package gets a MANIFEST.csv with size and SHA-256 of every file. At the end the script lists what is still missing in the
report and the slides (placeholders, parts that the brief requires, page limit, PDFs older than their source).
"""
import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, 'dist')
TEXT = {'.py', '.md', '.txt', '.csv', '.json', '.jsonl', '.log', '.toml', '.bat', '.ps1', '.js', '.svg'}
SKIP_DIRS = {'__pycache__', '.pytest_cache', 'node_modules'}

APP = ['launch_dashboard.bat', 'predict.bat', 'requirements-inference.txt', 'requirements-app.txt', 'requirements-app-lock.txt', '.streamlit',
       'shapevision_ai', 'dashboard', 'models/recommended.onnx', 'models/recommended_int8.onnx', 'models/teacher.onnx', 'models/extra',
       'models/model_config.json', 'models/MODEL_CARD.md', 'docs/DEPLOYMENT.md']

APP_SKIP = ['dashboard/data/downloads']
REPORT, REPORT_PDF = 'submission/ShapeVision_Report.docx', 'submission/ShapeVision_Report.pdf'
SLIDES, SLIDES_PDF = 'submission/ShapeVision_Slides.pptx', 'submission/ShapeVision_Slides.pdf'

SUBMISSION = ['baseline.py', 'shapes.py', 'enhanced.py', 'results_template.csv', 'README.md', 'Project_Brief.md', 'DEVELOPMENT_PLAN.md', 'requirements.txt',
              'requirements-lock.txt', 'requirements-inference.txt', 'requirements-app.txt', 'requirements-app-lock.txt', 'analysis.py', 'inspect_model.py',
              'reproduce_baseline.py', 'verify_metrics.py', 'plot_style.py', 'run_experiments.py', 'modal_train.py', 'phase2_report.py', 'phase3_report.py',
              'phase4_report.py', 'final_evaluation.py', 'infer.py', 'launch_dashboard.bat', 'predict.bat', '.streamlit', 'shapevision', 'shapevision_ai',
              'configs', 'dashboard', 'docs', 'models', 'tests', 'tools', 'submission', 'outputs']
# research records that only matter inside the project: cloud logs and account data, duplicate or temporary runs, development ONNX files
SUBMISSION_SKIP = ['outputs/modal', 'outputs/modal_smoke_console.log', 'outputs/phase4/onnx_dev', 'outputs/experiments/smoke', 'outputs/experiments/superseded_local',
                   'outputs/experiments/local_logs', 'outputs/experiments/timing', 'outputs/enhanced', 'outputs/audit/audit_results.json']
SUBMISSION_SKIP_RE = [re.compile(r'^outputs/experiments/.*\.(pt|log)$'), re.compile(r'^outputs/experiments/.*\.pt\.tmp$'),
                      # per-image validation predictions: only those of the four key models (seed 0), which the dashboard uses
                      re.compile(r'^outputs/experiments/runs/(?!(p2_baseline|p3_comb|p3_d|p4_s50_long)/dev_s0/).*/val_predictions\.npz$')]

APP_README = """# ShapeVision AI

Object localisation on 64 x 64 images: the trained models of the ECCE4216 Case Study 6 project in an offline application.

**Windows:** double-click `launch_dashboard.bat`. The first start creates a Python environment and downloads the packages
(Python 3.10 or newer and internet are needed once). Later starts need no internet. The dashboard opens at
<http://localhost:8501>.

**Other systems:**

```
python -m venv .venv-app
source .venv-app/bin/activate
pip install -r requirements-app.txt
streamlit run dashboard/app.py
```

**Command line:** `predict.bat predict --image picture.png` or `python -m shapevision_ai --help`.

More: `docs/DEPLOYMENT.md` (installation without internet, troubleshooting) and `models/MODEL_CARD.md` (what the model can and
cannot do). `requirements-app-lock.txt` lists the exact package versions that were tested.
"""

SUBMISSION_README = """# ShapeVision: submission for ECCE4216, Case Study 6 (Object Localisation)

| Deliverable of the brief | File |
|---|---|
| 1. Code: final model from start to end | `enhanced.py` (uses `shapevision/`); `baseline.py` and `shapes.py` are unchanged |
| 2. Results table with every attempt | `results_template.csv` (61 rows; see the note below) |
| 3. Report, 6 pages | `submission/ShapeVision_Report.pdf` (editable: `.docx`) |
| 4. Presentation, 8 minutes | `submission/ShapeVision_Slides.pptx` and `.pdf`; script and demo plan: `submission/Presentation_Script.md` |

**Extras:** an offline dashboard (`launch_dashboard.bat`), the trained models (`models/`), one document per phase (`docs/`), and the
recorded results (`outputs/`). Confusion matrices, precision, recall and F1 of every model: `docs/CLASSIFICATION_METRICS.md`.

## Reproduce

```
python -m venv .venv
.venv\\Scripts\\python.exe -m pip install -r requirements.txt -r requirements-app.txt
.venv\\Scripts\\python.exe baseline.py                          # the unchanged baseline, about 20 s
.venv\\Scripts\\python.exe enhanced.py --only recommended        # train, export and test the final model
.venv\\Scripts\\python.exe -m unittest discover -s tests         # tests that need the experiment checkpoints are skipped
```

Our reported models were trained on an NVIDIA T4 GPU. A retrained model will differ slightly (standard deviation of the test mean IoU
over seeds: 0.002).

## Notes

- **The 61 rows are attempts, not 61 tested models.** 44 configurations have test results (mean of three retrains); ablations and
  screening runs were judged on validation data only.
- **Two correct numbers:** 0.952 is the test mean IoU of the method (three retrains); 0.954 belongs to the one deployed file.
- **Not included:** the 341 experiment checkpoints (0.5 GB) and the cloud logs. Their SHA-256 values are in
  `outputs/final/decisions_frozen.json`. Personal paths and account names were replaced in the copied logs.
- `MANIFEST.csv` lists every file with its size and SHA-256.
"""


def patterns():
    home = os.path.expanduser('~')
    user = os.path.basename(home)
    pats = []
    for h in {home, home.replace('\\', '/'), home.replace('\\', '\\\\'), '/' + home[0].lower() + home[2:].replace('\\', '/')}:
        pats.append((re.compile(re.escape(h), re.I), '~'))
    pats.append((re.compile(re.escape(user), re.I), '<user>'))
    for s in os.environ.get('AUDIT_PRIVATE_PATTERNS', '').split(','):
        if s.strip():
            pats.append((re.compile(re.escape(s.strip()), re.I), '<private>'))
    return pats


def files_of(items, skip=(), skip_re=()):
    for item in items:
        p = os.path.join(ROOT, *item.split('/'))
        if os.path.isfile(p):
            yield item
            continue
        for dp, dirs, fs in os.walk(p):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for f in sorted(fs):
                rel = os.path.relpath(os.path.join(dp, f), ROOT).replace('\\', '/')
                if any(rel == s or rel.startswith(s + '/') for s in skip) or any(r.search(rel) for r in skip_re) or f.startswith('~$'):
                    continue
                yield rel


def copy(rel, dst, pats):
    """Copy one file; returns the number of replaced strings."""
    src, out = os.path.join(ROOT, *rel.split('/')), os.path.join(dst, *rel.split('/'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.splitext(rel)[1].lower() in TEXT:
        with open(src, encoding='utf-8', errors='surrogateescape', newline='') as f:
            text = f.read()
        n = 0
        for pat, new in pats:
            text, k = pat.subn(new, text)
            n += k
        if n:
            with open(out, 'w', encoding='utf-8', errors='surrogateescape', newline='') as f:
                f.write(text)
            return n
    shutil.copyfile(src, out)
    return 0


def scan(folder, pats):
    bad = []
    for dp, _, fs in os.walk(folder):
        for f in fs:
            with open(os.path.join(dp, f), 'rb') as h:
                raw = h.read()
            blobs = [raw]
            if f.lower().endswith(('.docx', '.pptx', '.zip', '.npz')):            # look inside Office files and archives too
                with zipfile.ZipFile(os.path.join(dp, f)) as z:
                    blobs += [z.read(n) for n in z.namelist()]
            for pat, _ in pats:
                b = re.compile(pat.pattern.encode(), re.I)
                if any(b.search(x) for x in blobs):
                    bad.append(os.path.relpath(os.path.join(dp, f), folder))
                    break
    return bad


def manifest(folder, replaced):
    rows = []
    for dp, dirs, fs in os.walk(folder):
        dirs.sort()
        for f in sorted(fs):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, folder).replace('\\', '/')
            with open(p, 'rb') as h:
                rows.append([rel, os.path.getsize(p), hashlib.sha256(h.read()).hexdigest(), 'personal strings replaced' if rel in replaced else ''])
    with open(os.path.join(folder, 'MANIFEST.csv'), 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([['file', 'bytes', 'sha256', 'note']] + rows)
    return len(rows), sum(r[1] for r in rows)


def finish(name, pats, replaced):
    """Scan the folder, write the manifest and the zip."""
    dst = os.path.join(DIST, name)
    bad = scan(dst, pats)
    if bad:
        sys.exit(f'{name}: personal strings left in {bad[:10]}')
    pt = [f for _, _, fs in os.walk(dst) for f in fs if f.endswith('.pt')]
    n, size = manifest(dst, replaced)
    arc = shutil.make_archive(dst, 'zip', DIST, name)
    print(f'{name}: {n} files, {size / 1e6:.1f} MB; zip {os.path.getsize(arc) / 1e6:.1f} MB; {len(replaced)} files with replaced strings; {len(pt)} .pt files')


def build(name, items, readme, skip=(), skip_re=()):
    dst = os.path.join(DIST, name)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    pats = patterns()
    replaced = {}
    for rel in files_of(items, skip, skip_re):
        n = copy(rel, dst, pats)
        if n:
            replaced[rel] = n
    with open(os.path.join(dst, 'README.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(readme)
    if name == 'ShapeVision_Submission':
        shutil.copyfile(os.path.join(ROOT, 'README.md'), os.path.join(dst, 'README_PROJECT.md'))
    finish(name, pats, replaced)
    return dst


def refresh():
    """Renew the files that people edit in an existing submission package. The other files were cleaned when it was built."""
    name = 'ShapeVision_Submission'
    dst = os.path.join(DIST, name)
    if not os.path.isfile(os.path.join(dst, 'MANIFEST.csv')):
        sys.exit('There is no package yet: run tools/build_packages.py without --refresh.')
    with open(os.path.join(dst, 'MANIFEST.csv'), encoding='utf-8', newline='') as f:
        replaced = {r['file'] for r in csv.DictReader(f) if r['note']}
    pats = patterns()
    for rel in (REPORT, REPORT_PDF, SLIDES, SLIDES_PDF, 'submission/Presentation_Script.md'):
        if copy(rel, dst, pats):
            replaced.add(rel)
    for pdf in (REPORT_PDF, SLIDES_PDF):                                              # offered on the research page of the dashboard
        for root in (ROOT, dst):
            shutil.copyfile(os.path.join(ROOT, pdf), os.path.join(root, 'dashboard', 'data', 'downloads', os.path.basename(pdf)))
    finish(name, pats, replaced)


def office_text(rel, parts):
    with zipfile.ZipFile(os.path.join(ROOT, rel)) as z:
        xml = '\n'.join(z.read(n).decode('utf-8') for n in z.namelist() if re.fullmatch(parts, n))
    return re.sub(r'<[^>]+>', '', re.sub(r'</(w|a):p>', '\n', xml))


def review():
    """What is still missing before the files can be handed in."""
    todo = []
    report = office_text(REPORT, r'word/document\.xml')
    slides = office_text(SLIDES, r'ppt/(slides|notesSlides)/\w+\.xml')
    left = [p for p in ('Member 1', 'Member 2', 'student ID', 'to be filled in', 'Confirm before submitting') if p in report]
    if left:
        todo.append(f'report: fields to fill in: {left}')
    if 'contribution' not in report.lower():
        todo.append('report: the contribution of each team member is missing; the brief requires it (Section 8, item 3)')
    if '[Member' in slides or '[names]' in slides:
        todo.append('slides: write your names on slide 1 and in its notes')
    for source, pdf in ((REPORT, REPORT_PDF), (SLIDES, SLIDES_PDF)):
        if os.path.getmtime(os.path.join(ROOT, source)) > os.path.getmtime(os.path.join(ROOT, pdf)):
            todo.append(f'{pdf} is older than {os.path.basename(source)}: run finish_submission.bat')
    with open(os.path.join(ROOT, REPORT_PDF), 'rb') as f:
        pages = len(re.findall(rb'/Type\s*/Page\b', f.read()))
    if not 1 <= pages <= 6:
        todo.append(f'report: {pages} pages in the PDF; the limit is 6')
    print('\nBefore you submit:' if todo else '\nReport and slides: no placeholder left, contributions stated, PDFs up to date, page limit kept.')
    for t in todo:
        print(' -', t)


def checksums():
    with open(os.path.join(DIST, 'SHA256SUMS.txt'), 'w', encoding='utf-8', newline='\n') as f:
        for z in ('ShapeVisionAI.zip', 'ShapeVision_Submission.zip'):
            with open(os.path.join(DIST, z), 'rb') as h:
                f.write(f'{hashlib.sha256(h.read()).hexdigest()}  {z}\n')


def closed(*files):
    """Stop before anything changes if a file is still open in Office."""
    for rel in files:
        try:
            with open(os.path.join(ROOT, rel), 'rb') as f:
                f.read(1)
        except PermissionError:
            sys.exit(f'{rel} is open in another program. Save and close it, then run this again.')


def main():
    closed(REPORT, REPORT_PDF, SLIDES, SLIDES_PDF)
    if '--refresh' in sys.argv:
        refresh()
        checksums()
        review()
        return
    os.makedirs(DIST, exist_ok=True)
    app = build('ShapeVisionAI', APP, APP_README, APP_SKIP)
    out = subprocess.run([sys.executable, '-m', 'shapevision_ai', 'models'], cwd=app, capture_output=True, text=True)
    if out.returncode or out.stdout.count(' ok') < 5:
        sys.exit('the packaged models do not load:\n' + out.stdout + out.stderr)
    for dp, dirs, _ in os.walk(app):
        for d in [d for d in dirs if d == '__pycache__']:                         # left by the check above
            shutil.rmtree(os.path.join(dp, d))
    print('ShapeVisionAI: all 5 packaged models load and match their SHA-256')
    build('ShapeVision_Submission', SUBMISSION, SUBMISSION_README, SUBMISSION_SKIP, SUBMISSION_SKIP_RE)
    checksums()
    review()


if __name__ == '__main__':
    main()
