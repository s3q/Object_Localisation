"""Phase 7/8: drive the running dashboard in a real browser and save the screenshots used as demo fallback.

    python -m streamlit run dashboard/app.py --server.headless true --server.port 8599
    python tools/take_screenshots.py [--port 8599]            # needs playwright and Microsoft Edge

The script uses the pages as a person would: it changes controls, compares models, uploads files, downloads results and
uploads them again, and runs a stress test. It stops if a page shows an error or if the browser contacts any other host.
Output: docs/screenshots/NN_name.png.
"""
import argparse
import io
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from shapevision_ai import synthetic                                    # noqa: E402
from shapevision_ai.render import to_rgb                                # noqa: E402

OUT = os.path.join(ROOT, 'docs', 'screenshots')


class Browser:
    def __init__(self, play, base, scheme='light', width=1440, height=900):
        self.b = play.chromium.launch(channel='msedge')
        self.ctx = self.b.new_context(viewport={'width': width, 'height': height}, color_scheme=scheme, device_scale_factor=1.5,
                                      accept_downloads=True)
        self.pg, self.base, self.size, self.foreign = self.ctx.new_page(), base, (width, height), set()
        self.pg.on('request', lambda r: self.foreign.add(r.url) if not r.url.startswith((base, base.replace('http', 'ws'), 'data:', 'blob:')) else None)

    def settle(self, ms=900):
        self.pg.wait_for_timeout(300)
        for _ in range(240):
            if not self.pg.locator('[data-testid="stStatusWidget"], [data-testid="stSpinner"], [data-stale="true"]').count():
                break
            self.pg.wait_for_timeout(250)
        self.pg.wait_for_timeout(ms)
        exc = self.pg.locator('[data-testid="stException"]')
        if exc.count():
            sys.exit('error on the page: ' + exc.first.inner_text()[:600])

    def open(self, page):
        self.pg.goto(f'{self.base}/{page}')
        self.pg.wait_for_selector('h1', timeout=60000)
        self.settle()

    def tab(self, name):
        self.pg.get_by_role('tab', name=name).click()
        self.settle()

    def click(self, *args, **kw):
        """Click the visible match (tabs that are not open keep their controls in the page, hidden)."""
        self.pg.locator(*args, **kw).filter(visible=True).first.click()
        self.settle()

    def seed(self, value):
        box = self.pg.get_by_label('Seed', exact=True).filter(visible=True).first
        box.fill(str(value))
        box.press('Enter')
        self.settle(1200)

    def choose(self, label, option):
        box = self.pg.get_by_label(label, exact=True).filter(visible=True).first
        box.scroll_into_view_if_needed()                          # an open list closes when the page scrolls
        self.pg.wait_for_timeout(500)
        box.click()
        self.pg.get_by_role('option', name=option, exact=True).click()
        self.settle()

    def shot(self, name, full=False, top=0):
        self.pg.evaluate("y => document.querySelector('[data-testid=\"stMain\"]').scrollTo(0, y)", top)
        if full:
            h = self.pg.evaluate("() => document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
            self.pg.set_viewport_size({'width': self.size[0], 'height': min(h, 2600)})
        self.settle(700)
        from PIL import Image
        im = Image.open(io.BytesIO(self.pg.screenshot())).convert('RGB')
        path = os.path.join(OUT, f'{name}.png')
        im.save(path, optimize=True)
        self.pg.set_viewport_size({'width': self.size[0], 'height': self.size[1]})
        print(f'{name}.png  {im.width} x {im.height}  {os.path.getsize(path) / 1024:.0f} KiB', flush=True)


def check(ok, what):
    print(('ok    ' if ok else 'FAILED ') + what, flush=True)
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8599)
    args = ap.parse_args()
    from PIL import Image
    from playwright.sync_api import sync_playwright
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp()
    scene = synthetic.make_scene(31415, synthetic.SceneControls(shape=1, size=15, cx=20, cy=44))
    photo = os.path.join(tmp, 'photo.png')
    to_rgb(scene.image, 8).save(photo)
    with sync_playwright() as play:
        w = Browser(play, f'http://localhost:{args.port}')
        pg = w.pg
        w.open('')
        w.shot('01_overview')
        w.open('inference_lab')
        w.shot('02_inference_lab')
        # the demo of the talk: seed 532 against the baseline, then seed 2036 with double noise against the teacher
        w.seed(532)
        w.choose('Compare with', 'Baseline (549k)')
        check([x[:4] for x in pg.get_by_test_id('stMetricValue').all_inner_texts()[0::2]] == ['0.97', '0.46'] or
              [round(float(x), 2) for x in pg.get_by_test_id('stMetricValue').all_inner_texts()[0::2]] == [0.97, 0.47],
              f"seed 532: IoU {pg.get_by_test_id('stMetricValue').all_inner_texts()[0::2]}")
        w.shot('03_compare_two_models', top=250)
        w.seed(2036)
        w.choose('Compare with', 'Teacher D (597k)')
        knob = pg.get_by_role('slider', name='Background noise (SD)').filter(visible=True).first
        knob.focus()
        for _ in range(8):
            pg.keyboard.press('ArrowRight')
        w.settle(1500)
        check(pg.get_by_text('wrong: it is a circle').count() == 1, 'seed 2036 with noise 0.16: the final model is wrong, the teacher right')
        w.shot('03b_noise_weak_spot', top=250)
        for _ in range(8):
            pg.keyboard.press('ArrowLeft')
        w.settle()
        # upload a picture: no true box, so no IoU
        w.choose('Compare with', 'none')
        w.click('label', has_text='Upload a file')
        pg.locator('input[type=file]').set_input_files(photo)
        w.settle(1500)
        check(pg.get_by_test_id('stMetricValue').filter(has_text='n/a').count() == 1, 'uploaded picture: IoU is n/a')
        check(pg.get_by_text('Square', exact=True).count() >= 1, 'uploaded picture: the square is recognised')
        w.shot('04_upload_a_picture', full=True)
        # download a generated scene and upload it again: same IoU
        w.click('label', has_text='Generate a scene')
        iou = pg.get_by_test_id('stMetricValue').first.inner_text()
        with pg.expect_download() as d:
            pg.get_by_role('button', name='Download image (.npz)').click()
        npz = os.path.join(tmp, 'scene.npz')
        d.value.save_as(npz)
        z = np.load(npz)
        check(z['X'].shape == (1, 1, 64, 64) and z['B'].shape == (1, 4), 'downloaded .npz holds the image and its true box')
        with pg.expect_download() as d:
            pg.get_by_role('button', name='Download annotated PNG').click()
        png = os.path.join(tmp, 'annotated.png')
        d.value.save_as(png)
        check(Image.open(png).size == (384, 384), 'downloaded PNG opens')
        w.click('label', has_text='Upload a file')
        pg.locator('input[type=file]').set_input_files(npz)
        w.settle(1500)
        check(pg.get_by_test_id('stMetricValue').first.inner_text() == iou, f're-uploaded scene gives the same IoU ({iou})')
        w.tab('Batch of scenes')
        pg.get_by_role('button', name='Run batch').click()
        w.settle(1500)
        check(pg.get_by_text('Six lowest-IoU scenes').count() == 1, 'batch run finishes')
        w.shot('05_batch')
        w.open('dataset_explorer')
        w.shot('06_dataset_statistics')
        w.tab('Hardest cases')
        w.shot('07_hardest_cases')
        w.open('experiment_explorer')
        w.tab('Learning curves')
        w.shot('08_learning_curves')
        w.tab('Decisions and ablations')
        w.shot('09_decisions', full=True)
        w.open('model_comparison')
        w.shot('10_pareto')
        w.tab('Test accuracy in detail')
        w.shot('11_test_accuracy', full=True)
        w.tab('What compression saved')
        w.shot('12_compression', full=True)
        w.open('classification')
        check(pg.get_by_test_id('stMetricValue').all_inner_texts()[:3] == ['0.9997', '0.9997', '1'], 'classification: the recommended model makes 1 mistake in the test predictions')
        w.shot('12b_classification', full=True)
        with pg.expect_download() as d:
            pg.get_by_role('button', name='Download report (.txt)').first.click()
        report = os.path.join(tmp, 'report.txt')
        d.value.save_as(report)
        with open(report, encoding='utf-8') as f:
            check(f.read().count('weighted avg') == 3, 'classification report downloads, with one part per retrain')
        w.tab('Compare models')
        w.shot('12c_classification_models', full=True)
        w.click('button', has_text='Validation')
        check(pg.get_by_text('used for decisions').count() == 1 and pg.get_by_text('822 of 3,000').count() + pg.get_by_text('These models were trained on 5000 images').count() >= 1,
              'classification: the validation view is labelled as validation')
        w.open('architecture')
        w.shot('13_architecture')
        w.tab('Inside the model')
        w.shot('14_feature_maps', full=True)
        w.tab('Soft-argmax step by step')
        w.shot('15_soft_argmax', full=True)
        w.shot('15b_soft_argmax_slide', top=330)
        w.open('robustness_lab')
        w.shot('16_robustness_noise')
        w.choose('Property to change', 'Object contrast')
        pg.get_by_role('button', name='Run the stress test').click()
        w.settle(1500)
        check(pg.get_by_text('brightness added to the object').count() >= 1, 'stress test on another property runs')
        w.open('research')
        w.shot('17_findings')
        check(not w.foreign, f'no request left this computer {sorted(w.foreign)[:3]}')
        w.b.close()
        d = Browser(play, f'http://localhost:{args.port}', scheme='dark')
        d.open('model_comparison')
        d.shot('18_dark_theme')
        d.b.close()


if __name__ == '__main__':
    main()
