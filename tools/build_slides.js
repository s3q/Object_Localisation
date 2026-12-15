// Phase 8: the presentation (8 minutes, 11 slides + 4 backup slides) as an editable PowerPoint file, and the timed script.
//
//   npm install pptxgenjs jszip        (once, in any folder; set NODE_PATH to its node_modules)
//   node tools/build_slides.js         -> submission/ShapeVision_Slides.pptx, submission/Presentation_Script.md
//   powershell tools/to_pdf.ps1 slides -> submission/ShapeVision_Slides.pdf (Microsoft PowerPoint)
//
// Numbers come from submission/source/facts.json (tools/collect_facts.py) and the recorded tables. Charts are native and
// editable. After edits made by hand, the script refuses to overwrite the files (tools/keep_edits.js); --out <file>
// builds a fresh copy elsewhere, --force replaces the edited files.
const fs = require('fs');
const path = require('path');
const JSZip = require('jszip');
const Pptx = require('pptxgenjs');
const keep = require('./keep_edits.js');

const ROOT = path.resolve(__dirname, '..');
const OUT = keep.target(path.join(ROOT, 'submission', 'ShapeVision_Slides.pptx'));
const SCRIPT = path.join(path.dirname(OUT), 'Presentation_Script.md');
keep.check(OUT, SCRIPT);
const FIG = path.join(ROOT, 'submission', 'figures');
const SHOTS = path.join(ROOT, 'docs', 'screenshots');
const FACTS = JSON.parse(fs.readFileSync(path.join(ROOT, 'submission', 'source', 'facts.json'), 'utf8'));
const f = (k) => { if (!FACTS[k]) throw new Error(`unknown fact: ${k}`); return FACTS[k].text; };
const v = (k) => { f(k); return FACTS[k].value; };
const SPEAKERS = 2;                                                           // team members who present: 1, 2 or 3
const LAST = { 1: [11], 2: [6, 11], 3: [4, 7, 11] }[SPEAKERS];                // the last slide of each speaker

// ------------------------------------------------------------------------------------------------ theme and layouts
const THEME = { name: 'ShapeVision', headFontFace: 'Calibri', bodyFontFace: 'Calibri', colors: {
  dk1: '14181F', lt1: 'FFFFFF', dk2: '4A5464', lt2: 'EEF2F7', accent1: '257DE0', accent2: 'F47230', accent3: '00A383', accent4: '7A8494', accent5: '1FA64A',
  accent6: '6A4CE2', hlink: '257DE0', folHlink: '6A4CE2' } };
const pres = new Pptx();
pres.layout = 'LAYOUT_WIDE';                                                  // 13.33 x 7.5 inches
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = 'ShapeVision: small and accurate object localisation';
pres.author = 'ECCE4216 project team';
pres.company = 'ECCE4216';
pres.subject = 'ECCE4216 Case Study 6';
const C = pres.SchemeColor;
const HEX = THEME.colors;

const titleBox = { name: 'title', type: 'title', x: 0.6, y: 0.38, w: 12.1, h: 0.85, fontSize: 34, bold: true, align: 'left', valign: 'middle', margin: 0 };
pres.defineSlideMaster({ title: 'Opening (dark)', background: { color: C.text1 }, objects: [
  { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.0, w: 6.2, h: 1.3, fontSize: 54, bold: true, color: C.background1, align: 'left', valign: 'bottom', margin: 0 }, text: 'Title' } },
  { placeholder: { options: { name: 'body', type: 'body', x: 0.8, y: 3.45, w: 6.2, h: 1.1, fontSize: 24, color: C.background2, align: 'left', valign: 'top', margin: 0 }, text: 'Subtitle' } }] });
pres.defineSlideMaster({ title: 'Content', background: { color: C.background1 }, slideNumber: { x: 12.45, y: 7.0, w: 0.5, h: 0.3, fontSize: 11, color: C.accent4, align: 'right' }, objects: [
  { placeholder: { options: { ...titleBox, color: C.text1 }, text: 'Title' } },
  { text: { text: 'ShapeVision · ECCE4216 Case Study 6', options: { x: 0.6, y: 7.0, w: 5, h: 0.3, fontSize: 11, color: C.accent4, margin: 0, isTextBox: true } } }] });
pres.defineSlideMaster({ title: 'Closing (dark)', background: { color: C.text1 }, objects: [
  { placeholder: { options: { ...titleBox, color: C.background1 }, text: 'Title' } }] });

// ------------------------------------------------------------------------------------------------ helpers
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, color: C.text1, fontSize: 18, align: 'left', valign: 'top', ...o });

// The motif of the deck: the corner marks of a bounding box around the one thing that matters on a slide.
function corners(s, x, y, w, h, color, len = 0.32, width = 3.5) {
  const line = (x1, y1, lw, lh) => s.addShape(pres.ShapeType.line, { x: x1, y: y1, w: lw, h: lh, line: { color, width }, objectName: 'box corner' });
  for (const [cx, dx] of [[x, 1], [x + w, -1]]) for (const [cy, dy] of [[y, 1], [y + h, -1]]) {
    line(dx > 0 ? cx : cx - len, cy, len, 0);
    line(cx, dy > 0 ? cy : cy - len, 0, len);
  }
}

function stat(s, x, y, w, big, small, color, o = {}) {
  text(s, big, { x, y, w, h: o.bh || 0.75, fontSize: o.size || 44, bold: true, color, valign: 'middle', align: o.align || 'left', objectName: 'key number' });
  text(s, small, { x, y: y + (o.bh || 0.75) + 0.04, w, h: o.sh || 0.75, fontSize: o.small || 16, color: C.text2, align: o.align || 'left' });
}

const png = (file) => { const d = fs.readFileSync(file); return [d.readUInt32BE(16), d.readUInt32BE(20)]; };
function image(s, file, x, y, w, alt, o = {}) {
  const [pw, ph] = png(file);
  const h = (w * ph) / pw;
  s.addImage({ path: file, x, y, w, h, altText: alt, objectName: path.basename(file, '.png'), ...o });
  return h;
}
const axis = { catAxisLabelColor: C.text2, valAxisLabelColor: C.text2, catAxisLabelFontSize: 14, valAxisLabelFontSize: 13, catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt',
  valGridLine: { color: 'DDE3EA', size: 0.75 }, catGridLine: { style: 'none' } };

const script = [];                                                            // the timed script, also written as Markdown
let clock = 0;
function notes(s, seconds, title, words, tips = '') {
  const who = `Speaker ${LAST.findIndex((x) => script.length < x) + 1}`;
  const t = (x) => `${Math.floor(x / 60)}:${String(x % 60).padStart(2, '0')}`;
  const range = `${t(clock)}–${t(clock + seconds)}`;
  clock += seconds;
  script.push({ range, seconds, who, title, words, tips, count: words.split(/\s+/).length });
  s.addNotes(`[${who}]  ${range}  (${seconds} s)\n\n${words}${tips ? `\n\nNote: ${tips}` : ''}`);
}
const slide = (master, section, title) => { const s = pres.addSlide({ masterName: master, sectionTitle: section }); if (title) s.addText(title, { placeholder: 'title' }); return s; };

// ------------------------------------------------------------------------------------------------ 1 title
pres.addSection({ title: 'Problem and rules' });
let s = slide('Opening (dark)', 'Problem and rules', 'ShapeVision');
s.addText('Small and accurate object localisation\nECCE4216, Case Study 6', { placeholder: 'body' });
text(s, LAST.map((_, i) => `[Member ${i + 1}]`).join('  ·  '), { x: 0.8, y: 6.35, w: 7, h: 0.4, fontSize: 18, color: C.background2, objectName: 'team names (fill in)' });
image(s, path.join(FIG, 'slide_cover.png'), 7.75, 1.1, 5.0, 'A bright triangle on a noisy dark image with its bounding box');
notes(s, 10, 'Title', 'Good morning. We are [names]. Our project is Case Study 6, object localisation. One small network names a shape and draws a box around it.', 'Replace the names on the slide and here.');

// ------------------------------------------------------------------------------------------------ 2 data
s = slide('Content', 'Problem and rules', 'Finding the shape is easy; placing the box is hard');
image(s, path.join(FIG, 'slide_samples.png'), 0.6, 1.5, 7.1, 'Six training images with their true boxes: small square, small circle, small triangle, large triangle, large square, bright circle');
stat(s, 8.35, 1.55, 4.4, '7,000 images', '6,000 for training, 1,000 for testing; 64 × 64 pixels; three balanced classes', C.text1, { size: 34, bh: 0.6 });
stat(s, 8.35, 3.15, 4.4, '10 to 26 px', 'object size; every shape is clearly visible on the noise', C.text1, { size: 34, bh: 0.6 });
corners(s, 8.12, 4.72, 4.6, 1.75, C.accent1);
stat(s, 8.35, 4.85, 4.2, `${f('iou.shift_10px_0.75')} px`, 'is the largest shift a 10-px object allows if IoU must stay above 0.75', C.accent1, { size: 40, bh: 0.65 });
notes(s, 40, 'Task and data', `Each image is 64 by 64 pixels and holds one circle, square or triangle on noise. We have 6,000 training and 1,000 test images. The classes are balanced, the data are clean, and every shape is clearly visible. So finding the shape is easy. The difficulty is precision. We measure a box with IoU: the overlap divided by the area that both boxes cover. For a ten-pixel object, a shift of only ${f('iou.shift_10px_0.75')} pixels already reaches the limit of the strict test, IoU above 0.75. Small objects are the hardest ones, and our error analysis confirmed it.`, `Spearman correlation between size and IoU of the baseline: ${f('fail.rho_size')}; contrast, clutter and edge distance: at most ${f('fail.rho_others')}.`);

// ------------------------------------------------------------------------------------------------ 3 baseline
s = slide('Content', 'Problem and rules', 'Baseline reproduced; one layer holds 96 % of its parameters');
image(s, path.join(FIG, 'diagram_baseline.png'), 0.6, 1.4, 12.1, 'Baseline network: three convolution blocks, a dense layer with 524,416 parameters, a class head and a box head');
const th = (t) => ({ text: t, options: { bold: true, color: C.text1, fill: { color: C.background2 } } });
const td = (t, o = {}) => ({ text: t, options: { color: C.text1, ...o } });
s.addTable([
  [th('Unchanged baseline.py, test set'), th('Mean IoU'), th('IoU ≥ 0.75')],
  [td('Reference in the brief'), td(f('ref.iou')), td(f('ref.iou75'))],
  [td('Our run', { bold: true }), td(f('run.iou'), { bold: true }), td(f('run.iou75'), { bold: true })],
  [td('Ten random seeds, mean ± SD'), td(f('seeds.iou')), td(f('seeds.iou75'))],
], { x: 0.6, y: 4.5, w: 7.0, colW: [3.7, 1.6, 1.7], rowH: 0.46, fontSize: 16, border: { type: 'solid', pt: 0.75, color: 'DDE3EA' }, valign: 'middle', objectName: 'baseline results' });
corners(s, 8.3, 4.45, 4.4, 1.95, C.accent2);
stat(s, 8.6, 4.6, 3.9, `${f('base.dense_share')} %`, `of all parameters sit in the dense layer, which does only ${f('base.dense_mac_share')} % of the arithmetic`, C.accent2, { size: 46, bh: 0.8 });
notes(s, 45, 'Baseline', `The baseline has three convolution blocks, one dense layer and two heads: one for the class, one for the box. We ran it unchanged and got a mean IoU of ${f('run.iou')}. The reference is ${f('ref.iou')}. The difference is smaller than the spread between random seeds, so the baseline is reproduced. The same test told us that single runs are unreliable: the strict score moves by plus or minus 0.04 from seed to seed. One more observation becomes important later. The dense layer holds 96 percent of all parameters, but does only five percent of the arithmetic.`, 'Two runs were identical; a separate script recomputed the metrics.');

// ------------------------------------------------------------------------------------------------ 4 rules
s = slide('Content', 'Problem and rules', 'We fixed the rules before the first experiment');
const steps = [['Split once', '5,000 images to train, 1,000 to validate'], ['One change', 'at a time, repeated with 3 to 5 seeds'], ['Keep it only if', 'the gain exceeds 2 standard errors and accuracy holds'], ['Freeze', 'all decisions; until then the test set stays locked'], ['Test once', '1,000 new images, 3 retrained models per recipe']];
steps.forEach(([a, b], i) => {
  const x = 0.6 + i * 2.48, last = i === 4;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.75, w: 2.18, h: 2.2, rectRadius: 0.08, fill: { color: last ? C.accent1 : C.background2 }, line: { type: 'none' }, objectName: `step ${i + 1}` });
  text(s, a, { x: x + 0.15, y: 1.95, w: 1.9, h: 0.45, fontSize: 21, bold: true, color: last ? C.background1 : C.text1 });
  text(s, b, { x: x + 0.15, y: 2.5, w: 1.92, h: 1.35, fontSize: 16, color: last ? C.background1 : C.text2 });
  if (i < 4) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.21, y: 2.72, w: 0.24, h: 0.26, fill: { color: C.accent4 }, line: { type: 'none' }, objectName: 'arrow' });
});
stat(s, 0.9, 4.75, 3.4, f('n.runs'), 'training runs, each with its settings and results on file', C.text1, { size: 54, bh: 0.9 });
stat(s, 4.95, 4.75, 3.6, f('n.attempts'), 'attempts in results_template.csv, failures included', C.text1, { size: 54, bh: 0.9 });
corners(s, 8.95, 4.6, 3.7, 1.95, C.accent1);
stat(s, 9.25, 4.75, 3.2, '1', 'evaluation on the test set, after the freeze', C.accent1, { size: 54, bh: 0.9 });
notes(s, 40, 'Rules', `Before the first experiment we wrote down the rules. We split the training images once: 5,000 to train, 1,000 to validate. We change one thing at a time and repeat it with three to five seeds. We keep a change only if the gain is larger than two standard errors and the accuracy holds. The test set stayed locked in the code until all decisions were frozen. Then we used it once. We made ${f('n.runs')} training runs, and all ${f('n.attempts')} attempts are in our results table, including the failures.`, 'The reproduction of the baseline tests by design and came before; nothing was chosen from it.');

// ------------------------------------------------------------------------------------------------ 5 single changes
pres.addSection({ title: 'Enhancements' });
s = slide('Content', 'Enhancements', 'Four changes helped; five did not');
const bars = [['30 epochs, not 6', 'p2_epochs30'], ['Soft-argmax centre', 'p2_softargmax'], ['GIoU loss', 'p2_giou'], ['Cosine decay (30 epochs)', 'p3_cos'], ['Box-loss weight 10', 'p2_boxw10'],
  ['Horizontal flips', 'p2_hflip'], ['AdamW', 'p2_adamw'], ['CoordConv', 'p2_coordconv'], ['BatchNorm', 'p2_bn']];
const kept = (k) => FACTS[`${k}.decision`].value.startsWith('keep');
if (bars.filter(([, k]) => kept(k)).length !== 4) throw new Error('the title counts four kept changes');
const order = bars.slice().reverse();                                         // PowerPoint draws the first category at the bottom
s.addChart(pres.charts.BAR, [{ name: 'Change in validation mean IoU', labels: order.map((b) => b[0]), values: order.map((b) => +v(`${b[1]}.delta`).toFixed(4)) }], {
  x: 0.5, y: 1.4, w: 8.0, h: 5.35, barDir: 'bar', barGapWidthPct: 55, chartColors: order.map((b) => (kept(b[1]) ? HEX.accent1 : 'A9B1BD')), ...axis, catAxisLabelFontSize: 16, catAxisLabelPos: 'low',
  valAxisMinVal: -0.3, valAxisMaxVal: 0.1, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: '+0.0;−0.0;0', showLegend: false, showValue: false, showTitle: true,
  title: 'Change in validation mean IoU (thin lines: ± 2 standard errors)', titleFontSize: 14, titleColor: C.text2, titleFontFace: '+mn-lt', objectName: 'effects chart',
  altText: 'Bar chart: 30 epochs, soft-argmax, GIoU and cosine decay raise validation mean IoU; BatchNorm lowers it by 0.157' });
const errorBars = order.map((b) => v(`${b[1]}.2se`));
text(s, [{ text: 'Kept', options: { bold: true, color: C.accent1, fontSize: 22, breakLine: true } }, { text: 'They attack small box errors: more training, an overlap loss, a better centre.', options: { fontSize: 18 } }], { x: 8.9, y: 1.6, w: 3.85, h: 1.5 });
text(s, [{ text: 'Not kept', options: { bold: true, color: C.text2, fontSize: 22, breakLine: true } }, { text: 'Noise in the features (BatchNorm), or problems this task does not have (CoordConv, flips).', options: { fontSize: 18 } }], { x: 8.9, y: 3.2, w: 3.85, h: 1.6 });
corners(s, 8.75, 5.0, 4.0, 1.6, C.accent1);
stat(s, 8.98, 5.1, 3.6, `${f('val.p2_baseline')} → ${f('val.p3_comb')}`, 'validation mean IoU with the kept changes together (model C)', C.accent1, { size: 34, bh: 0.65 });
notes(s, 60, 'Single changes', `These are our main single changes. The bar shows the change in validation mean IoU, the thin line the uncertainty. Blue means kept. Thirty epochs instead of six gave the largest gain: the baseline was not trained long enough. Soft-argmax and the GIoU loss come next. GIoU trains the overlap itself, and it helps small objects most. Cosine decay did nothing in six epochs, but it helped in thirty, because the late training noise only appears in long runs. The grey bars did not pass. BatchNorm hurt: it adds noise to features that must encode fractions of a pixel. CoordConv and flips solve problems this task does not have. Together, the kept changes raise the validation score from ${f('val.p2_baseline')} to ${f('val.p3_comb')}. We call this model C.`, 'Cosine decay is compared with the 30-epoch model, all other bars with the baseline (AdamW: with 30 epochs).');

// ------------------------------------------------------------------------------------------------ 6 soft-argmax
s = slide('Content', 'Enhancements', 'Soft-argmax reads the centre from a heat map');
image(s, path.join(FIG, 'slide_softargmax.png'), 0.6, 1.45, 5.3, 'Heat map over a triangle with the weights of columns and rows; the two lines cross at the predicted centre');
[['1', 'Heat map', 'A 1 × 1 convolution turns the 64 feature maps into one map of 16 × 16 cells.'], ['2', 'Weights', 'Softmax makes the 256 values positive with sum 1.'], ['3', 'Average position', 'x = Σ p·x and y = Σ p·y. The result lies between the cells: sub-pixel precision.']].forEach(([n, a, b], i) => {
  const y = 1.5 + i * 1.22;
  s.addShape(pres.ShapeType.ellipse, { x: 6.5, y, w: 0.56, h: 0.56, fill: { color: C.accent2 }, line: { type: 'none' }, objectName: `step ${n}` });
  text(s, n, { x: 6.5, y, w: 0.56, h: 0.56, fontSize: 20, bold: true, color: C.background1, align: 'center', valign: 'middle' });
  text(s, [{ text: a, options: { bold: true, fontSize: 20, breakLine: true } }, { text: b, options: { fontSize: 17, color: C.text2 } }], { x: 7.25, y: y - 0.03, w: 5.45, h: 1.1 });
});
stat(s, 6.5, 5.3, 2.3, f('rec.p_heat'), 'parameters, for every position in the image', C.accent2, { size: 46, bh: 0.75 });
corners(s, 9.1, 5.18, 3.6, 1.55, C.accent2);
stat(s, 9.35, 5.3, 3.2, `${f('val.p4_s25')} → ${f('val.p4_s25_regress')}`, 'mean IoU of a small model when soft-argmax is removed', C.accent2, { size: 34, bh: 0.65 });
notes(s, 65, 'Soft-argmax', `This is the key idea. The baseline computes the centre in its dense layer, which has to learn a separate pattern of weights for every place an object can be. Soft-argmax works differently. First, a one-by-one convolution turns the feature maps into one heat map of 16 by 16 cells. Second, softmax turns the heat map into weights that add up to one. Third, we take the weighted average of the cell positions. That average is the centre. The blue bars are the weights of the columns, the orange bars those of the rows. The result lies between the cells, so it is precise to a fraction of a pixel, and we can train it directly. It needs only ${f('rec.p_heat')} parameters. In a large model it is a convenience. In a small model it is essential: without it, mean IoU drops from ${f('val.p4_s25')} to ${f('val.p4_s25_regress')}.`, `Removing it from the large model C changes mean IoU by only ${f('p3_loo_sa.d')}: a big dense layer can learn the positions too. Method: Levine et al., 2016.`);

// ------------------------------------------------------------------------------------------------ 7 compression
s = slide('Content', 'Enhancements', `Without the big layer, the model is ${f('file.ratio')} times smaller`);
image(s, path.join(FIG, 'fig2_architecture.png'), 0.95, 1.3, 11.4, 'Final model: three convolution blocks, a soft-argmax branch for the centre and a small dense branch for class and size');
[[f('rec.params'), `parameters, not ${f('base.params')} (−${f('rec.param_cut')} %)`, C.accent1], [`${f('t_rec.kib')} KiB`, `model file, not ${f('t_base.kib')} KiB`, C.accent1], [`−${f('rec.mac_cut')} %`, 'arithmetic: the convolutions did not change', C.text2], [`${f('t_rec.ms2')} ms`, `per image on one CPU thread: ${f('speed.ratio')} times faster`, C.text2]].forEach(([a, b, col], i) => stat(s, 0.75 + i * 3.1, 5.35, 2.75, a, b, col, { size: 36, bh: 0.7, small: 16 }));
notes(s, 50, 'Compression', `Because the heat map finds the position, the dense layer only has to name the shape and estimate its size. So we could shrink it from 524,000 parameters to about 20,000. The whole model goes from 549,000 to 44,000 parameters, and the file from 2.1 megabytes to ${f('t_rec.kib')} kilobytes. One honest remark about speed: the convolutions do almost all the arithmetic, and we kept them. So the model is ${f('file.ratio')} times smaller, but only ${f('speed.ratio')} times faster. It needs ${f('t_rec.ms2')} milliseconds per image on one CPU thread.`, 'Chosen by a rule fixed beforehand: the smallest model within 0.010 of the best validation mean IoU, with accuracy of at least 0.99.');

// ------------------------------------------------------------------------------------------------ 8 results
pres.addSection({ title: 'Results' });
s = slide('Content', 'Results', `On the test set, mean IoU rises from ${f('t_base.iou3')} to ${f('t_rec.iou3')}`);
const per = fs.readFileSync(path.join(ROOT, 'dashboard', 'data', 'final', 'test_per_image.csv'), 'utf8').trim().split(/\r?\n/).map((r) => r.split(','));
const col = (app) => [0, 1, 2].map((k) => per[0].indexOf(`${app}_s${k}_iou`));
const grid = Array.from({ length: 51 }, (_, i) => (50 + i) / 100);
const share = (app) => { const idx = col(app); const all = per.slice(1).flatMap((r) => idx.map((i) => +r[i])); return grid.map((t) => +((100 * all.filter((x) => x >= t).length) / all.length).toFixed(2)); };
const series = [['Baseline', 'baseline'], ['C', 'combined_c'], ['Final model', 'recommended'], ['Teacher D', 'teacher']];
s.addChart(pres.charts.LINE, series.map(([name, app]) => ({ name, labels: grid.map((t) => t.toFixed(2)), values: share(app) })), {
  x: 0.5, y: 1.4, w: 6.5, h: 5.35, chartColors: [HEX.accent4, HEX.accent2, HEX.accent1, HEX.accent3], lineSize: 3, lineDataSymbol: 'none', ...axis, catAxisLabelFrequency: 10, valAxisMinVal: 0, valAxisMaxVal: 100,
  valAxisMajorUnit: 25, valAxisLabelFormatCode: '0" %"', showLegend: true, legendPos: 'b', legendFontSize: 15, legendColor: C.text1, legendFontFace: '+mn-lt', showTitle: true, title: 'Test images above each IoU threshold',
  titleFontSize: 14, titleColor: C.text2, titleFontFace: '+mn-lt', objectName: 'strictness chart', altText: 'Line chart: the share of test images above an IoU threshold falls early for the baseline and late for the other models' });
const R = (name, p, k, o = {}) => [td(name, o), td(p, o), td(f(`${k}.iou`), o), td(`${f(`${k}.iou75_pct`)} %`, o)];
s.addTable([[th('Mean of 3 retrains'), th('Parameters'), th('Mean IoU'), th('IoU ≥ 0.75')], R('Baseline', f('base.params'), 't_base'), R('C', f('c.params'), 't_c'), R('Teacher D', f('teach.params'), 't_teach'),
  R('Final model', f('rec.params'), 't_rec', { bold: true, fill: { color: 'E4EFFC' } })], { x: 7.35, y: 1.6, w: 5.4, colW: [1.35, 1.2, 1.75, 1.1], rowH: 0.5, fontSize: 15, border: { type: 'solid', pt: 0.75, color: 'DDE3EA' }, valign: 'middle', objectName: 'test results' });
corners(s, 7.35, 4.6, 5.4, 1.95, C.accent1);
text(s, [{ text: f('t_rec.iou3'), options: { bold: true, fontSize: 30, color: C.accent1 } }, { text: '  the method: mean of three retrains', options: { fontSize: 18, breakLine: true } },
  { text: f('t_file.iou3'), options: { bold: true, fontSize: 30, color: C.accent1 } }, { text: '  the one file that we deploy', options: { fontSize: 18 } }], { x: 7.6, y: 4.75, w: 5.0, h: 1.65, valign: 'middle', paraSpaceAfter: 6 });
notes(s, 50, 'Test results', `Now the test set, used once. The final model reaches a mean IoU of ${f('t_rec.iou3')}, against ${f('t_base.iou3')} for the baseline. Both are averages of three retrained models. Every box passes the strict threshold of 0.75; for the baseline it was ${f('t_base.iou75_pct')} percent. The chart raises the threshold step by step. Our small model stays close to teacher D, our most accurate model, which is thirteen times larger. One remark on numbers: ${f('t_rec.iou3')} describes the method. The single file that you will see in the demo scores ${f('t_file.iou3')}.`, `Teacher D = C with two convolutions per block, 60 epochs and batch size 32. At a threshold of 0.90: final model ${f('ge90.rec')} %, teacher ${f('ge90.teach')} %, baseline ${f('ge90.base')} %.`);

// ------------------------------------------------------------------------------------------------ 9 limits
s = slide('Content', 'Results', 'What did not work, and where the model fails');
[['Learning from the teacher', `Distillation improved the class accuracy, but mean IoU fell by ${f('p4_s50_kd.delta').replace('−', '')}. Exact labels left nothing to learn from the teacher’s boxes.`], ['8-bit weights (INT8)', `${f('t_int8.kib')} KiB, but slower (${f('t_int8.ms2')} ms) and ${f('int8.val_drop')} worse. Our limit was 0.005.`],
  ['BatchNorm', `Worse boxes, even with a decaying learning rate (${f('p3_cos_bn.delta')}).`]].forEach(([a, b], i) => {
  const y = [1.5, 3.4, 5.0][i], h = [1.7, 1.4, 1.4][i];
  s.addShape(pres.ShapeType.roundRect, { x: 0.6, y, w: 5.5, h, rectRadius: 0.06, fill: { color: C.background2 }, line: { type: 'none' }, objectName: 'card' });
  text(s, [{ text: a, options: { bold: true, fontSize: 20, breakLine: true } }, { text: b, options: { fontSize: 16, color: C.text2 } }], { x: 0.85, y: y + 0.13, w: 5.05, h: h - 0.22 });
});
const rob = fs.readFileSync(path.join(ROOT, 'outputs', 'robustness', 'robustness_summary.csv'), 'utf8').trim().split(/\r?\n/).map((r) => r.split(','));
const head = rob[0], noise = rob.slice(1).filter((r) => r[0] === 'noise_sd');
const levels = [...new Set(noise.map((r) => +r[1]))].sort((a, b) => a - b).filter((x) => x >= 0.04 && x !== 0.06 && x !== 0.1);
const acc = (cfg) => levels.map((l) => +(100 * +noise.find((r) => +r[1] === l && r[2] === cfg)[head.indexOf('accuracy_mean')]).toFixed(1));
s.addChart(pres.charts.LINE, [['Baseline', 'p2_baseline'], ['C', 'p3_comb'], ['Final model', 'p4_s50_long'], ['Teacher D', 'p3_d']].map(([name, cfg]) => ({ name, labels: levels.map((l) => `${+(l / 0.08).toFixed(1)}×`), values: acc(cfg) })), {
  x: 6.5, y: 1.4, w: 6.3, h: 4.35, chartColors: [HEX.accent4, HEX.accent2, HEX.accent1, HEX.accent3], lineSize: 3, lineDataSymbol: 'circle', lineDataSymbolSize: 9, ...axis, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
  valAxisLabelFormatCode: '0" %"', showLegend: true, legendPos: 'b', legendFontSize: 15, legendColor: C.text1, legendFontFace: '+mn-lt', showTitle: true, title: 'Class accuracy when the noise differs from training (1×)', titleFontSize: 14,
  titleColor: C.text2, titleFontFace: '+mn-lt', objectName: 'noise chart', altText: 'Line chart: with 1.5 times the training noise, class accuracy falls for the baseline, C and the final model, but not for teacher D' });
text(s, 'The small model confuses shapes in noisier images. So does C, which is 12 times larger: size is not the main cause. Only the deeper teacher stays stable.', { x: 6.75, y: 5.8, w: 5.95, h: 1.0, fontSize: 17 });
notes(s, 45, 'Limits', 'Some ideas failed, and we report them too. Learning from the teacher, called distillation, improved the class accuracy but made the boxes worse. Eight-bit weights made the file smaller, but the model became slower and lost slightly more than the limit we had set. The most important limitation is on the right. When the noise is stronger than in training, the small model starts to confuse the shapes. The large model C does nearly the same, so size is not the main cause. Only the deeper teacher stays stable. Training with varied noise would be our next step.', `Check made after the freeze, with new images and three retrains per model. At 1.5 times the noise: final model ${f('noise.acc_rec')}, C ${f('noise.acc_c')}, teacher ${f('noise.acc_teach')}.`);

// ------------------------------------------------------------------------------------------------ 10 demo
s = slide('Content', 'Results', 'Live demo: the model runs offline on this laptop');
[['A hard image', 'Seed 532, a triangle of 11 px: our model (“Recommended” in the app) against the baseline'], ['Any image', 'Press “Random scene”: every prediction is computed now'], ['The weak spot', 'Seed 2036 with double noise: our model against the teacher']].forEach(([a, b], i) => {
  const y = 1.75 + i * 1.5;
  s.addShape(pres.ShapeType.ellipse, { x: 0.6, y, w: 0.56, h: 0.56, fill: { color: C.accent1 }, line: { type: 'none' }, objectName: `demo step ${i + 1}` });
  text(s, String(i + 1), { x: 0.6, y, w: 0.56, h: 0.56, fontSize: 20, bold: true, color: C.background1, align: 'center', valign: 'middle' });
  text(s, [{ text: a, options: { bold: true, fontSize: 22, breakLine: true } }, { text: b, options: { fontSize: 17, color: C.text2 } }], { x: 1.35, y: y - 0.04, w: 4.6, h: 1.4 });
});
const dh = image(s, path.join(FIG, 'shot_compare.png'), 6.95, 1.5, 5.35, 'Dashboard: the same small triangle localised by the final model (IoU 0.971) and by the baseline (IoU 0.468)');
corners(s, 6.75, 1.35, 5.75, dh + 0.3, C.accent1);
notes(s, 60, 'Live demo', 'This is our dashboard. It runs on this laptop, without internet. Here is a hard example that we chose: a triangle of eleven pixels. Green is the true box, blue the prediction. Our model reaches an IoU of 0.97; the baseline misses with 0.47. [Press Random scene twice.] These are new images, computed now. Over 3,000 such images our model averages 0.955. [Seed 2036, compare with Teacher D, noise 0.16.] And here is the weak spot: with double noise our model calls this circle a triangle, while the teacher is right.', 'Steps, checks before the talk and the fallback are in Presentation_Script.md. If the app does not start, continue with the backup slides after the conclusion.');

// ------------------------------------------------------------------------------------------------ 11 conclusion
s = slide('Closing (dark)', 'Results', 'Three things to remember');
[[`${f('t_base.iou3')} → ${f('t_rec.iou3')}`, 'A small network, trained well, beats a large one that is trained briefly.'], [`−${f('rec.param_cut')} %`, 'Soft-argmax finds the position without a large layer. That is what makes the model small.'], ['1 test', 'Rules fixed in advance and one test evaluation make the numbers trustworthy.']].forEach(([a, b], i) => {
  const x = 0.8 + i * 4.1;
  corners(s, x, 2.1, 3.6, 3.1, [C.accent1, C.accent2, C.accent5][i], 0.4, 4);
  text(s, a, { x: x + 0.3, y: 2.4, w: 3.05, h: 0.9, fontSize: i ? 40 : 32, bold: true, color: C.background1, valign: 'middle' });
  text(s, b, { x: x + 0.3, y: 3.4, w: 3.05, h: 1.65, fontSize: 19, color: C.background2 });
});
text(s, 'Thank you. Questions?', { x: 0.8, y: 6.0, w: 8, h: 0.6, fontSize: 26, bold: true, color: C.background1 });
notes(s, 15, 'Conclusion', 'Three things to remember. A small network, trained well, beats a large one that is trained briefly. Soft-argmax makes it small. And fixed rules make the numbers trustworthy. Thank you.', 'Every member answers questions: see docs/VIVA_PREPARATION.md.');
if (clock !== 480) throw new Error(`the script takes ${clock} s, not 480`);

// ------------------------------------------------------------------------------------------------ backup
pres.addSection({ title: 'Backup' });
for (const [title, file, w, points, note] of [
  ['Backup: a hard image for the baseline', 'shot_compare.png', 5.55, [['Seed 532', 'a triangle of 11 px'], [f('demo.532_rec'), 'IoU of our model (“Recommended” in the app)'], [f('demo.532_base'), 'IoU of the baseline: below 0.5, a miss'], [`${f('demo.mean_rec')} and ${f('demo.mean_base')}`, 'averages of the two models over 3,000 new images']], 'Demo fallback 1.'],
  ['Backup: the weak spot of our model', 'shot_noise.png', 5.55, [['Seed 2036', 'a circle, with twice the noise of the training images'], ['Triangle', 'says our model with full confidence, and its box is too large'], ['Circle', `says teacher D, with an IoU of ${f('demo.2036_teach')}`]], 'Demo fallback 2.'],
  ['Backup: soft-argmax on a live image', 'shot_softargmax.png', 7.0, [['0.07 px', 'error of the weighted mean'], ['2.10 px', 'error of the strongest cell alone'], ['4 px', 'size of one heat-map cell']], 'Demo fallback 3.']]) {
  s = slide('Content', 'Backup', title);
  image(s, path.join(FIG, file), 0.6, 1.4, w, title);
  points.forEach(([a, b], i) => stat(s, w + 1.2, 1.6 + i * 1.32, 11.5 - w, a, b, C.accent1, { size: 28, bh: 0.5, small: 17, sh: 0.6 }));
  s.addNotes(note);
}
s = slide('Content', 'Backup', 'Backup: ablation and test scores of every key model');
s.addTable([[th('Ablation (validation)'), th('Mean IoU'), th('Change')], [td('C, all parts'), td(f('val.p3_comb')), td('–')], [td('C without GIoU'), td(f('val.p3_loo_giou')), td(f('p3_loo_giou.d'))], [td('C without cosine decay'), td(f('val.p3_loo_cos')), td(f('p3_loo_cos.d'))],
  [td('C without soft-argmax'), td(f('val.p3_loo_sa')), td(f('p3_loo_sa.d'))], [td('Small model'), td(f('val.p4_s25')), td('–')], [td('Small model without soft-argmax', { bold: true }), td(f('val.p4_s25_regress'), { bold: true }), td(f('p4_s25_regress.d'), { bold: true })]],
{ x: 0.6, y: 1.55, w: 5.9, colW: [3.1, 1.1, 1.7], rowH: 0.5, fontSize: 15, border: { type: 'solid', pt: 0.75, color: 'DDE3EA' }, valign: 'middle' });
const T = (n, k, p, val) => [td(n), td(p), td(val), td(f(`${k}.iou`)), td(f(`${k}.time`))];
s.addTable([[th('Test (3 retrains)'), th('Parameters'), th('Validation'), th('Test mean IoU'), th('Training (s)')], T('Baseline', 't_base', f('base.params'), f('val.p2_baseline')), T('30 epochs', 't_ep30', f('base.params'), f('val.p2_epochs30')), T('C', 't_c', f('c.params'), f('val.p3_comb')),
  T('Teacher D', 't_teach', f('teach.params'), f('val.p3_d')), T('Final model', 't_rec', f('rec.params'), f('val.p4_s50_long'))], { x: 6.8, y: 1.55, w: 5.95, colW: [1.15, 1.2, 1.05, 1.65, 0.9], rowH: 0.5, fontSize: 14, border: { type: 'solid', pt: 0.75, color: 'DDE3EA' }, valign: 'middle' });
text(s, 'Keep a change only if the gain exceeds 2 standard errors and accuracy falls by at most 0.005. Deploy the smallest model with validation mean IoU ≥ 0.90, within 0.010 of the best, and accuracy ≥ 0.99.', { x: 0.6, y: 5.55, w: 12.1, h: 0.9, fontSize: 17, color: C.text2 });
s.addNotes('For questions about the ablation, the selection rule or training time (NVIDIA T4).');

// ------------------------------------------------------------------------------------------------ write
async function addErrorBars() {
  // PowerPoint draws custom error bars; the library cannot write them, so they are added to the chart of slide 5.
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  const charts = Object.keys(zip.files).filter((n) => /^ppt\/charts\/chart\d+\.xml$/.test(n));
  let done = 0;
  for (const name of charts) {
    let xml = await zip.file(name).async('string');
    if (!xml.includes('Change in validation mean IoU')) continue;
    const pts = `<c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="${errorBars.length}"/>${errorBars.map((e, i) => `<c:pt idx="${i}"><c:v>${e.toFixed(5)}</c:v></c:pt>`).join('')}</c:numLit>`;
    const bar = `<c:errBars><c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/><c:plus>${pts}</c:plus><c:minus>${pts}</c:minus><c:spPr><a:ln w="22225"><a:solidFill><a:srgbClr val="${HEX.dk1}"/></a:solidFill></a:ln></c:spPr></c:errBars>`;
    xml = xml.replace('<c:cat>', `${bar}<c:cat>`);                            // the schema wants errBars just before c:cat
    zip.file(name, xml);
    done += 1;
  }
  if (done !== 1) throw new Error(`error bars: ${done} charts changed`);
  fs.writeFileSync(OUT, await zip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' }));
}

function writeScript() {
  const time = (a, b) => { const t = script.slice(a - 1, b).reduce((x, y) => x + y.seconds, 0); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`; };
  const parts = `${LAST.map((b, i) => { const a = i ? LAST[i - 1] + 1 : 1; return `${i ? 's' : 'S'}peaker ${i + 1} takes slides ${a} to ${b} (${time(a, b)})`; }).join(', ')}.`;
  const rows = script.map((x, i) => `| ${i + 1} | ${x.title} | ${x.who} | ${x.range} | ${x.seconds} s | ${x.count} |`).join('\n');
  const body = script.map((x, i) => `### ${i + 1}. ${x.title} (${x.who}, ${x.range})\n\n${x.words}\n${x.tips ? `\n*Background: ${x.tips}*\n` : ''}`).join('\n');
  fs.writeFileSync(SCRIPT, `# Presentation script and demo plan

Eight minutes, 11 slides, ${['one speaker', 'two speakers', 'three speakers'][SPEAKERS - 1]}; then questions. The same text is in the speaker notes of \`ShapeVision_Slides.pptx\`.
${parts} **Every member must be able to explain every part.**

## 1. Timing

| Slide | Topic | Speaker | Time | Length | Words |
|---|---|---|---|---|---|
${rows}
| | **Total** | | | **${clock / 60} min** | **${script.reduce((a, x) => a + x.count, 0)}** |

The word counts match a calm speed of about 130 to 140 words per minute. If you run late, drop the second demo step and the last sentence of slide 9.

## 2. Script

${body}
## 3. Live demo plan (slide 10, 60 seconds)

**Ten minutes before the talk**

1. Double-click \`launch_dashboard.bat\`. The browser opens <http://localhost:8501>. No internet is needed.
2. Check the sidebar: “5 of 5 models ready”.
3. Open **Inference lab**. Set the seed to **532** and “Compare with” to **Baseline (549k)**. Leave the page like this.
4. Set the browser zoom so that both images and both IoU values are visible (about 90 % on a full-HD projector).
5. Close other programs and switch off notifications.

| Step | What to do | What the audience sees | Time |
|---|---|---|---|
| 1 | Show the prepared page (seed 532) | Triangle, 11 px. Our model: IoU **0.97**. Baseline: **0.47**, below the 0.5 limit | 20 s |
| 2 | Press **Random scene** twice | New images with new results at once | 15 s |
| 3 | Seed **2036**; “Compare with” **Teacher D**; noise slider to **0.16** | Our model calls the circle a triangle; teacher D is right | 25 s |

Say openly that seed 532 was chosen because it is hard for the baseline. Over 3,000 generated images the averages are ${f('demo.mean_rec')} for our model and ${f('demo.mean_base')} for the baseline.

**If something goes wrong**

| Problem | What to do |
|---|---|
| The app does not start, or the projector fails | Use backup slides 12 to 14 (screenshots of the same three steps) |
| The browser shows an old page | Press F5; the app keeps running in its window |
| Port 8501 is taken | Close the other Streamlit window, or add \`--server.port 8502\` to the command in the launcher |
| No time left | Skip steps 2 and 3 and go to the conclusion |

More screenshots: \`docs/screenshots/\`.
`);
}

pres.writeFile({ fileName: OUT }).then(async () => {
  await addErrorBars();
  const skill = process.env.PPTX_THEME_SCRIPT;                                // writes the theme colours into the file
  if (!skill) throw new Error('set PPTX_THEME_SCRIPT to apply_theme.js');
  await require(skill).applyTheme(OUT, THEME);
  writeScript();
  keep.record(OUT, SCRIPT);
  console.log(path.relative(ROOT, OUT), `${(fs.statSync(OUT).size / 1024).toFixed(0)} KiB; talk ${clock} s, ${script.reduce((a, x) => a + x.count, 0)} words`);
});
