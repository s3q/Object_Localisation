// Phase 8: the report as an editable Word file. Numbers come from submission/source/facts.json (tools/collect_facts.py).
//
//   npm install docx                  (once, in any folder; set NODE_PATH to its node_modules)
//   node tools/build_report.js        -> submission/ShapeVision_Report.docx
//   powershell tools/to_pdf.ps1       -> submission/ShapeVision_Report.pdf (Microsoft Word)
//
// The Word file can be edited by hand afterwards. The script then refuses to overwrite it (tools/keep_edits.js);
// --out <file> builds a fresh copy elsewhere, --force replaces the edited file.
const fs = require('fs');
const path = require('path');
const D = require('docx');
const keep = require('./keep_edits.js');

const ROOT = path.resolve(__dirname, '..');
const OUT = keep.target(path.join(ROOT, 'submission', 'ShapeVision_Report.docx'));
keep.check(OUT);
const FACTS = JSON.parse(fs.readFileSync(path.join(ROOT, 'submission', 'source', 'facts.json'), 'utf8'));
const REFS = JSON.parse(fs.readFileSync(path.join(ROOT, 'docs', 'references.json'), 'utf8'));
const FONT = 'Calibri';
const BLUE = '1F4E8C';
const WIDTH = 9638;                                            // text width in twentieths of a point: A4 with 2 cm margins

const f = (key) => {
  if (!FACTS[key]) throw new Error(`unknown fact: ${key}`);
  return FACTS[key].text;
};

// ------------------------------------------------------------------------------------------------ text helpers
const cited = [];
const cite = (key) => {
  if (!REFS.find((r) => r.key === key)) throw new Error(`unknown reference: ${key}`);
  if (!cited.includes(key)) cited.push(key);
  return `[${cited.indexOf(key) + 1}]`;
};

// **bold**  *italic*  `code`  {{field to fill in}}  @key@ citation
function runs(text, base = {}) {
  const out = [];
  const parts = text.replace(/@([a-z]+\d{4})@/g, (_, k) => cite(k)).replace(/ × /g, '\u00A0×\u00A0').split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\{\{[^}]+\}\})/);
  for (const p of parts) {
    if (!p) continue;
    if (p.startsWith('**')) out.push(new D.TextRun({ text: p.slice(2, -2), bold: true, ...base }));
    else if (p.startsWith('*')) out.push(new D.TextRun({ text: p.slice(1, -1), italics: true, ...base }));
    else if (p.startsWith('`')) out.push(new D.TextRun({ text: p.slice(1, -1), ...base, font: 'Consolas', size: (base.size || 22) - 2 }));
    else if (p.startsWith('{{')) out.push(new D.TextRun({ text: p.slice(2, -2), highlight: 'yellow', ...base }));
    else out.push(new D.TextRun({ text: p, ...base }));
  }
  return out;
}

const P = (text, o = {}) => new D.Paragraph({ children: runs(text, o.run), spacing: { after: 90, ...(o.spacing || {}) }, keepNext: o.keepNext, alignment: o.align });
const H = (text) => new D.Paragraph({ heading: D.HeadingLevel.HEADING_1, children: [new D.TextRun({ text })] });
const B = (text) => new D.Paragraph({ children: runs(text), numbering: { reference: 'bullets', level: 0 }, spacing: { after: 45 } });
const caption = (text, o = {}) => new D.Paragraph({ children: runs(text, { size: 18 }), spacing: { before: o.before ?? 40, after: o.after ?? 130 }, keepNext: o.keepNext });

function figure(file, widthCm, alt) {
  const data = fs.readFileSync(path.join(ROOT, 'submission', 'figures', file));
  const w = data.readUInt32BE(16), h = data.readUInt32BE(20);                 // PNG size
  const px = (widthCm / 2.54) * 96;
  const svg = fs.readFileSync(path.join(ROOT, 'submission', 'figures', file.replace('.png', '.svg')));   // vector drawing, PNG as fallback
  return new D.Paragraph({ keepNext: true, spacing: { before: 60, after: 0 }, alignment: D.AlignmentType.CENTER,
    children: [new D.ImageRun({ type: 'svg', data: svg, fallback: { type: 'png', data }, transformation: { width: px, height: (px * h) / w }, altText: { title: file, description: alt, name: file } })] });
}

// ------------------------------------------------------------------------------------------------ tables
const rule = (size, color = '7F7F7F') => ({ style: D.BorderStyle.SINGLE, size, color });
const none = { style: D.BorderStyle.NONE, size: 0, color: 'FFFFFF' };

function table(widths, head, rows, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.round((x * WIDTH) / total));
  const centre = o.centre || [];
  // every row except the last keeps with the next one, so a table never splits over two pages
  const cell = (text, i, kind, last) => new D.TableCell({
    width: { size: w[i], type: D.WidthType.DXA }, verticalAlign: D.VerticalAlign.CENTER,
    margins: { top: 22, bottom: 22, left: 60, right: 60 },
    shading: kind === 'head' ? { type: D.ShadingType.CLEAR, fill: 'E8EEF6', color: 'auto' } : kind === 'strong' ? { type: D.ShadingType.CLEAR, fill: 'F1F6E9', color: 'auto' } : undefined,
    borders: { left: none, right: none, top: kind === 'head' ? rule(8) : none, bottom: kind === 'head' ? rule(6) : rule(last ? 8 : 2, last ? '7F7F7F' : 'D9D9D9') },
    children: [new D.Paragraph({ keepNext: !last, alignment: centre.includes(i) ? D.AlignmentType.CENTER : D.AlignmentType.LEFT, spacing: { after: 0 },
      children: runs(kind === 'head' ? `**${text}**` : text, { size: o.size || 18 }) })],
  });
  return new D.Table({ width: { size: WIDTH, type: D.WidthType.DXA }, columnWidths: w, layout: D.TableLayoutType.FIXED, rows: [
    new D.TableRow({ tableHeader: true, cantSplit: true, children: head.map((t, i) => cell(t, i, 'head')) }),
    ...rows.map((r, k) => new D.TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, (o.strong || []).includes(k) ? 'strong' : 'body', k === rows.length - 1)) })),
  ] });
}
const gap = (after = 110) => new D.Paragraph({ children: [], spacing: { after, line: 20, lineRule: D.LineRuleType.EXACT } });

// ------------------------------------------------------------------------------------------------ content
const c = [];
c.push(new D.Paragraph({ heading: D.HeadingLevel.TITLE, children: [new D.TextRun('ShapeVision: small and accurate object localisation')] }));
c.push(P('ECCE4216 course project, Case Study 6: Object Localisation · December 2026', { spacing: { after: 30 }, run: { color: '444444' } }));
c.push(P('{{Member 1, student ID}}   {{Member 2, student ID}}   {{Member 3, student ID}}', { spacing: { after: 120 } }));

c.push(P(`**Summary.** A small CNN must name the one shape in a 64 × 64 image and draw its box. We reproduced the course baseline (test mean IoU ${f('run.iou')}; reference ${f('ref.iou')}) and then tested changes one at a time on validation data, under a rule fixed in advance. Longer training with cosine decay and smaller batches, a GIoU loss term and a soft-argmax centre head raise the test mean IoU from ${f('t_base.iou3sd')} to **${f('t_rec.iou3sd')}** (mean ± SD of three retrains) and the share of boxes with IoU ≥ 0.75 from ${f('t_base.iou75_pct')} % to ${f('t_rec.iou75_pct')} %. Soft-argmax also makes the large dense layer unnecessary. The final model has **${f('rec.params')} parameters instead of ${f('base.params')}** and needs ${f('t_rec.ms2')} ms per image on one CPU thread.`));

// 1 ---------------------------------------------------------------------------------------------
c.push(H('1  Problem and data (Task 1)'));
c.push(P('The course generator `shapes.py` draws one circle, square or triangle on a noisy background with three faint blobs of clutter. It gives 6,000 training images (seed 0) and 1,000 test images (seed 1): 64 × 64 pixels, one channel, float32 values from 0 to 1.2. A label holds the class and the box (x-centre, y-centre, width, height) as fractions of the image side. Both sets are clean: no missing values, no duplicates, and every box lies inside its image. The training images show:'));
c.push(B(`**Balanced classes:** ${f('data.n_circle')} circles, ${f('data.n_square')} squares and ${f('data.n_triangle')} triangles (χ² test, p = ${f('data.p_balance')}), so accuracy is a fair measure.`));
c.push(B('**Size** is uniform from 10 to 26 px. Width always equals height (correlation 1), so a label has only three independent numbers.'));
c.push(B(`**Position** is unrelated to size in x and y (|r| ≤ ${f('data.r_size_xy')}), but large objects stay nearer the middle (r = ${f('data.r_size_offset')} between size and distance from the centre), because the whole box must fit.`));
c.push(B(`**Visibility is never the problem.** Every object is ${f('data.cnr_min')} to ${f('data.cnr_max')} noise standard deviations brighter than its surroundings.`));
c.push(B(`**Precision is the hard part.** Shapes are drawn on whole pixels, so even the tightest pixel box agrees with the label only to a mean IoU of ${f('data.pixel_iou_small')} for objects of 10–14 px (${f('data.pixel_iou_large')} for 22–26 px).`));
c.push(figure('fig1_samples.png', 17, 'Twelve training images with their true boxes in two rows of six, sorted from hardest to easiest.'));
c.push(caption('**Figure 1.** Question 1: twelve random training images (fixed seed) with their true boxes, sorted from hardest (top left) to easiest (bottom right) by the mean rank of three properties: small size, clutter beside the object and low contrast.'));
c.push(P(`**Question 1: which images look hardest?** The small ones: #2221 (${f('img2221.size')} px, also the faintest) and #158 (${f('img158.size')} px). The small triangles #2128 and #478 consist of only ${f('img2128.pixels')} and ${f('img478.pixels')} pixels. Clutter is strongest beside #2190. Because looks can mislead, we compared these properties with the baseline’s errors on validation images. Its IoU rises clearly with object size (Spearman ρ = ${f('fail.rho_size')}) and hardly depends on contrast, clutter or distance to the edge (|ρ| ≤ ${f('fail.rho_others')}). Size is what makes an image hard.`));

// 2 ---------------------------------------------------------------------------------------------
c.push(H('2  Code and models (Task 2)'));
c.push(P('**The baseline.** `baseline.py` trains one network with two outputs. Three blocks of 3 × 3 convolution, ReLU and max-pooling turn the image into 64 maps of 8 × 8 values. A dense layer condenses them into 128 features. From these, one head scores the three classes and the other predicts the four box numbers. Adam @kingma2015@ minimises cross-entropy + 5 × smooth-L1 for 6 epochs with learning rate 0.001 and batch size 64. The script then reports class accuracy, mean IoU and the shares of boxes with IoU ≥ 0.5 and ≥ 0.75 on the test images. The settings that matter most are the number of epochs, the learning-rate schedule, the weight of the box loss and the width of the dense layer.'));
c.push(P(`**Question 5: tensor shapes.** Table 1 follows one batch through the baseline and our final model. Padding keeps height and width in each convolution; each max-pooling halves them. The baseline’s dense layer holds ${f('base.dense_share')} % of its parameters but does only ${f('base.dense_mac_share')} % of its arithmetic.`, { keepNext: true }));
c.push(caption('**Table 1.** Question 5: output shape after each step for a batch of 64 images, and parameters. All convolutions are 3 × 3.', { before: 60, after: 50, keepNext: true }));
c.push(table([3.9, 5.0, 1.78, 4.54, 1.78], ['Step', 'Baseline: output', 'Parameters', 'Final model: output', 'Parameters'], [
  ['input', '64 × 1 × 64 × 64', '–', 'the same', '–'],
  ['conv 16 + ReLU → max-pool', '64 × 16 × 64 × 64 → 64 × 16 × 32 × 32', f('base.p_conv1'), 'the same', f('rec.p_conv1')],
  ['conv 32 + ReLU → max-pool', '64 × 32 × 32 × 32 → 64 × 32 × 16 × 16', f('base.p_conv2'), 'the same', f('rec.p_conv2')],
  ['conv 64 + ReLU → max-pool', '64 × 64 × 16 × 16 → 64 × 64 × 8 × 8', f('base.p_conv3'), 'the same', f('rec.p_conv3')],
  ['(average-pool →) flatten', '64 × 4096', '–', '64 × 64 × 2 × 2 → 64 × 256', '–'],
  ['dense + ReLU', '64 × 128', f('base.p_dense'), '64 × 80', f('rec.p_dense')],
  ['class head', '64 × 3', f('base.p_cls'), '64 × 3', f('rec.p_cls')],
  ['box head + sigmoid', '64 × 4  (x, y, w, h)', f('base.p_box'), '64 × 2  (w, h)', f('rec.p_box')],
  ['soft-argmax head', '–', '–', '64 × 1 × 16 × 16 → 64 × 2  (x, y)', f('rec.p_heat')],
  ['**total**', '', `**${f('base.params')}**`, '', `**${f('rec.params')}**`],
], { centre: [2, 4] }));
c.push(gap());
c.push(P(`**Question 2: IoU and its thresholds.** IoU is the overlap of the predicted and the true box divided by the area they cover together: 1 for a perfect box, 0 without overlap. Example: the true box is (0.50, 0.50, 0.25, 0.25) and the prediction (0.52, 0.49, 0.27, 0.23). No number is wrong by more than 1.3 px, yet IoU is only ${f('iou.example')}. By the PASCAL VOC convention @everingham2010@ a box with **IoU ≥ 0.5** is a hit: the two boxes then share at least as much area as they do not share, so the right object was found even if the outline is rough. **IoU ≥ 0.75** is stricter. If a box of side s is shifted sideways by d, IoU = (s − d)/(s + d), so the allowed shift falls from s/3 to s/7. For a 10-px object that is ${f('iou.shift_10px_0.5')} px against ${f('iou.shift_10px_0.75')} px. The baseline shows the difference: ${f('run.iou50_pct')} % of its test boxes pass 0.5, but only ${f('run.iou75_pct')} % pass 0.75.`));
c.push(P(`**Question 3: the sigmoid and the factor 5.** Box labels are fractions between 0 and 1. The sigmoid puts every output in the same range, keeps width and height positive (with a negative width the IoU formula breaks down) and starts training from a sensible guess, a half-size box in the middle. The factor 5 balances the two tasks in the shared layers. Box errors are small numbers: an error of 1 px in all four values costs only ${f('loss.sl1_1px')}, while being 90 % sure of the right class costs 0.105. At the first training step, the factor makes the box gradient on the shared layers ${f('grad.ratio')} times the class gradient; without it the ratio would be ${f('grad.ratio_without5')}. The value 5 is hand-chosen. In our tests, 1 and 2 gave worse boxes, and 10 and 20 no significant gain.`));
c.push(P(`**Question 4: smooth-L1 and squared error.** For an error e, smooth-L1 is e²/(2β) if |e| < β and |e| − β/2 otherwise; here β = 0.05 of the image side, or 3.2 px. With squared error the pull (the gradient) grows with the error: a 20-px error pulls ${f('loss.mse_ratio_20_1')} times as hard as a 1-px error, so a few bad boxes dominate the update. With smooth-L1 every error above 3.2 px pulls equally, which makes it less sensitive to outliers @girshick2015@. Near the target the pull fades smoothly, unlike plain L1. And because our errors are fractions below 1, squared error is also too weak for fine corrections: at 1 px its gradient is ${f('loss.mse_grad_1px')}, against ${f('loss.sl1_grad_1px')} for smooth-L1.`));

// 3 ---------------------------------------------------------------------------------------------
c.push(H('3  Reproducing the baseline (Task 3)'));
c.push(caption('**Table 2.** The unchanged `baseline.py` on the test set.', { before: 0, after: 50, keepNext: true }));
c.push(table([34, 13, 13, 13, 13, 18], ['', 'Accuracy', 'Mean IoU', 'IoU ≥ 0.5', 'IoU ≥ 0.75', 'Training time'], [
  ['Reference (project brief)', f('ref.acc'), f('ref.iou'), f('ref.iou50'), f('ref.iou75'), `${f('ref.time')} s, laptop`],
  ['**Our run** (two identical runs)', f('run.acc'), `**${f('run.iou')}**`, f('run.iou50'), f('run.iou75'), `${f('run.time')} s, desktop CPU`],
  ['Ten random seeds (0–9), mean ± SD', f('seeds.acc'), f('seeds.iou'), f('seeds.iou50'), f('seeds.iou75'), 'the same'],
], { centre: [1, 2, 3, 4, 5] }));
c.push(gap());
c.push(P(`The baseline is reproduced: ${f('base.params')} parameters, and the small differences in mean IoU and IoU ≥ 0.75 are well inside the spread between random seeds. A separate script recomputed all metrics from the predictions. Table 2 also holds a warning. IoU ≥ 0.75 varies by ± ${f('seeds.iou75_sd')} from seed to seed, so a single run cannot prove a small improvement.`));

// 4 ---------------------------------------------------------------------------------------------
c.push(H('4  Rules for a fair comparison'));
c.push(B('**Validation split.** The 6,000 training images were split once, balanced by class, into 5,000 for training and 1,000 for validation. Every choice was made on these 1,000 images.'));
c.push(B('**One change at a time,** with 3 to 5 random seeds, against a named reference. For the same seed our training code produces exactly the weights of `baseline.py` (checked bit by bit), so a difference comes from the change and not from the code.'));
c.push(B('**A rule fixed before the first experiment:** keep a change only if validation mean IoU rises by more than 2 standard errors (SE) and class accuracy falls by at most 0.005.'));
c.push(B(`**Test set used once.** The code kept it locked until all decisions were frozen. The ${f('n.tested')} main configurations were then retrained on all 6,000 images with seeds 0, 1 and 2, and tested once; ablations stayed on validation data. Only the baseline reproduction (Section 3), which tests by design, came earlier.`));
c.push(B(`**Everything is recorded:** ${f('n.runs')} training runs; all ${f('n.attempts')} attempts, including the failures, are in \`results_template.csv\`.`));

// 5 ---------------------------------------------------------------------------------------------
c.push(H('5  Enhancements (Task 4)'));
c.push(P('The baseline finds the objects but places its boxes slightly off, above all on small ones. We therefore worked on the amount of optimisation, the box loss and the way the centre is predicted, and then on the size of the network.', { keepNext: true }));
c.push(caption('**Table 3.** Main experiments: change in validation mean IoU (± 2 SE) and decision. Compared with: B = baseline, 6 epochs; R = B with 30 epochs; C = combination; S = 44k-parameter model trained like C; F = final model.', { before: 40, after: 50, keepNext: true }));
c.push(table([17.5, 49, 33, 5, 22, 14.5], ['Category', 'Change', 'Why we tried it', 'vs', 'Δ mean IoU', 'Decision'], [
  ['Training', '30 epochs instead of 6', '6 epochs may be too few', 'B', f('p2_epochs30.d'), '**keep**'],
  ['', 'Cosine learning-rate decay @loshchilov2017@, 6 epochs', 'smaller steps at the end', 'B', f('p2_cosine.d'), 'reject'],
  ['', 'the same with 30 epochs', 'late noise needs long runs', 'R', f('p3_cos.d'), '**keep**'],
  ['Loss', 'GIoU @rezatofighi2019@ instead of smooth-L1', 'trains the overlap itself', 'B', f('p2_giou.d'), '**keep**'],
  ['', 'GIoU (× 2) added to smooth-L1 (× 5) @carion2020@', 'combines both strengths', 'R', f('p3_sl1giou.d'), '**keep**'],
  ['', 'Box-loss weight 2 / 10 instead of 5', '5 was hand-chosen', 'B', `${f('p2_boxw2.delta')} / ${f('p2_boxw10.delta')}`, 'no benefit'],
  ['Architecture', 'Soft-argmax centre head @levine2016@', 'reads position from a map', 'B', f('p2_softargmax.d'), '**keep**'],
  ['', 'BatchNorm @ioffe2015@', 'faster optimisation', 'B', f('p2_bn.d'), 'reject'],
  ['', 'CoordConv @liu2018@: x and y as extra inputs', 'gives the position directly', 'B', f('p2_coordconv.d'), 'reject'],
  ['Data', 'Horizontal flips', 'more variety', 'B', f('p2_hflip.d'), 'no benefit'],
  ['Combination', '**C** = R + cosine + soft-argmax + GIoU', 'do the gains add up?', 'R', f('p3_comb.d'), '**keep**'],
  ['Tuning', '**Teacher D** = C + 2 convolutions per block, 60 epochs, batch size 32', 'more capacity, more steps', 'C', f('p3_d.d'), '**keep**'],
  ['Compression', '**Final model** = S with 60 epochs, batch size 32', 'the recipe that helped D', 'S', f('p4_s50_long.d'), '**keep**'],
  ['', 'S distilled @hinton2015@ from teacher D', 'learn from a better model', 'S', f('p4_s50_kd.d'), 'reject'],
  ['', 'Final model in 8-bit integers (INT8) @jacob2018@', 'smaller; allowed loss: 0.005', 'F', `−${f('int8.val_drop')}`, 'reject'],
], { centre: [3, 4, 5] }));
c.push(gap());
c.push(P('We also tried AdamW, DIoU, vertical flips, box-loss weights 1 and 20, early stopping and other model sizes; `results_template.csv` lists every attempt with its numbers.'));
c.push(P(`**Soft-argmax, the key idea.** The baseline computes the centre in its dense layer, which must learn a separate weight pattern for every place an object can be. The soft-argmax head needs none. A 1 × 1 convolution turns the last 16 × 16 feature maps into one heat map; softmax turns its 256 values into weights p that add up to 1; the centre is the weighted mean of the cell positions, x = Σ p·x and y = Σ p·y (Figures 2 and 3a). The mean falls *between* cells, so it is precise to a fraction of a pixel, and it is differentiable, so the box loss trains the heat map directly. Convolutions work the same everywhere in the image, which is why ${f('rec.p_heat')} parameters are enough.`));
c.push(P('**Ablation.** Table 4 removes one part at a time. In the large model C, GIoU and cosine decay are needed, but soft-argmax is not: a big dense layer can learn the positions as well. Its value appears when the dense layer shrinks. Without it, a small model can no longer say where the object is. Soft-argmax is what makes compression possible.', { keepNext: true }));
c.push(caption('**Table 4.** Ablation on validation data (C: 5 seeds; small model: 3 seeds).', { before: 40, after: 50, keepNext: true }));
c.push(table([66, 30, 39], ['Model', 'Mean IoU', 'Change when the part is removed'], [
  ['C: 30 epochs, cosine decay, soft-argmax, smooth-L1 + GIoU', f('val.p3_comb'), '–'],
  ['C without GIoU', f('val.p3_loo_giou'), f('p3_loo_giou.d')],
  ['C without cosine decay', f('val.p3_loo_cos'), f('p3_loo_cos.d')],
  ['C without soft-argmax (centre from the dense layer)', f('val.p3_loo_sa'), f('p3_loo_sa.d')],
  ['C without smooth-L1 (GIoU only)', f('val.p3_comb_giou'), f('p3_comb_giou.d')],
  [`Small model with soft-argmax (${f('p4_s25.params')} parameters)`, f('val.p4_s25'), '–'],
  ['**Small model without soft-argmax**', `**${f('val.p4_s25_regress')}**`, `**${f('p4_s25_regress.d')}**`],
], { centre: [1, 2] }));
c.push(gap());
c.push(figure('fig2_architecture.png', 17, `Diagram of the final model: three convolution blocks, then a soft-argmax branch for the centre and a small dense branch for class and size.`));
c.push(caption(`**Figure 2.** The final model (${f('rec.params')} parameters). The centre comes from the heat map (orange); the dense branch (green) only has to name the shape and estimate its size.`));
c.push(P(`**Compression.** We kept C’s convolutions, averaged the 8 × 8 maps down to 2 × 2 and cut the dense layer from 128 to 80 units. This model S has ${f('rec.param_cut')} % fewer parameters than the baseline and C’s accuracy (validation mean IoU ${f('val.p4_s50')}). With the longer recipe it reaches ${f('val.p4_s50_long')}. Two models with about 25,000 parameters still found the objects, but some of their training runs never learned to tell the shapes apart (class accuracy ${f('valacc.p4_d25')} and ${f('valacc.p4_s25')} on average). A five times heavier class loss repaired this, but mean IoU was then only ${f('val.p4_s25_cls5')} and ${f('val.p4_d25_cls5')}. Both versions fail the selection rule in Section 6.`));

// 6 ---------------------------------------------------------------------------------------------
c.push(H('6  Results: before and after'));
c.push(P(`**Choosing the final model.** Before training any small model we fixed this rule: take the smallest model whose validation mean IoU is at least 0.90 and within 0.010 of the best model, with accuracy ≥ 0.99. Only the 44k model with the longer recipe passes (Figure 3b). One correction for the record: we first compared with the best *small* model, while the rule as coded compares with the best model overall, teacher D. Both readings select the same final model.`));
c.push(caption('**Table 5.** Test results (1,000 images, one evaluation after all decisions were frozen): mean ± SD of three retrains, or one file where stated. “Valid.” is the validation mean IoU on which decisions were based.', { before: 40, after: 50, keepNext: true }));
c.push(table([31, 13, 8.5, 10.5, 19, 9, 9.5, 11, 9, 9], ['Model', 'Parameters', 'Valid.', 'Accuracy', 'Mean IoU', 'IoU ≥ 0.5', 'IoU ≥ 0.75', 'Training (s)', 'File (KiB)', 'CPU (ms)'], [
  ['Baseline', f('base.params'), f('val.p2_baseline'), f('t_base.acc'), f('t_base.iou'), f('t_base.iou50'), f('t_base.iou75'), f('t_base.time'), f('t_base.kib'), f('t_base.ms')],
  ['Best single change: 30 epochs', f('base.params'), f('val.p2_epochs30'), f('t_ep30.acc'), f('t_ep30.iou'), f('t_ep30.iou50'), f('t_ep30.iou75'), f('t_ep30.time'), '–', '–'],
  ['C: combined changes', f('c.params'), f('val.p3_comb'), f('t_c.acc'), f('t_c.iou'), f('t_c.iou50'), f('t_c.iou75'), f('t_c.time'), f('t_c.kib'), f('t_c.ms')],
  ['Teacher D: most accurate', f('teach.params'), f('val.p3_d'), f('t_teach.acc'), f('t_teach.iou'), f('t_teach.iou50'), f('t_teach.iou75'), f('t_teach.time'), f('t_teach.kib'), f('t_teach.ms')],
  ['**Final model**', `**${f('rec.params')}**`, f('val.p4_s50_long'), f('t_rec.acc'), `**${f('t_rec.iou')}**`, f('t_rec.iou50'), `**${f('t_rec.iou75')}**`, f('t_rec.time'), `**${f('t_rec.kib')}**`, `**${f('t_rec.ms')}**`],
  ['   its deployed file (seed 0)', f('rec.params'), '–', f('t_file.acc'), f('t_file.iou'), f('t_file.iou50'), f('t_file.iou75'), '–', f('t_file.kib'), f('t_file.ms')],
  ['   the file in INT8 (rejected)', f('rec.params'), f('int8.val3'), f('t_int8.acc'), f('t_int8.iou'), f('t_int8.iou50'), f('t_int8.iou75'), '–', f('t_int8.kib'), f('t_int8.ms')],
], { centre: [1, 2, 3, 4, 5, 6, 7, 8, 9], size: 17, strong: [4] }));
c.push(caption('Training: one NVIDIA T4 GPU. CPU: median time per image, one thread of an AMD Ryzen 5 7600X. 1 KiB = 1,024 bytes.', { before: 40, after: 110 }));
c.push(P(`The final model gains ${f('gain.iou')} in mean IoU over the baseline. Every test box passes IoU ≥ 0.75 and ${f('ge90.rec')} % pass 0.90 (baseline: ${f('ge90.base')} %; Figure 3c); its worst box has IoU ${f('worst.rec')} (baseline: ${f('worst.base')}). Validation and test put the models of Table 5 in the same order: there is no sign that our choices overfitted the validation images. The final model stays within ${f('gap.teacher_bound')} of teacher D with ${f('teach.param_ratio')} times fewer parameters and a quarter of its CPU time, which is why we prefer it to the teacher. Two numbers must be kept apart: **${f('t_rec.iou3')} describes the method** (three retrains); **${f('t_file.iou3')} belongs to the one file we deploy**, seed 0, which was fixed before the test. Compression saved storage rather than arithmetic. The file shrinks ${f('file.ratio')} times, but the convolutions are unchanged and the model still does ${f('rec.macs')} of the baseline’s ${f('base.macs')} million multiplications per image. It is therefore only ${f('speed.ratio')} times faster.`));
c.push(figure('fig3_results.png', 17, 'Three panels: a heat map over a triangle with the predicted centre; validation mean IoU against parameters; share of test images above each IoU threshold.'));
c.push(caption('**Figure 3.** (a) Heat map of the final model on a new image: the cross is the weighted mean. (b) Validation mean IoU against size; the blue zone is within 0.010 of the best model; hollow points fail the accuracy condition. (c) Share of test images above each IoU threshold, mean of three retrains; the dotted line marks 0.75.'));

c.push(P(`**Classification in detail.** Table 6 was calculated from the saved predictions after the freeze; no decision used it. The four main models name the shapes almost perfectly: their ${f('cls.main_wrong')} mistakes in ${f('cls.main_total')} test predictions all confuse a circle and a square. What separates them is the box. The two small models, both rejected, fail in some training runs (validation F1 of the first: ${f('cls.s25.val_low')} to ${f('cls.s25.val_high')}). Circles suffer most, triangles least.`));
c.push(caption('**Table 6.** Classification on the test set, mean of three retrains (macro averages). “Valid. F1”: macro F1 on validation images.', { before: 40, after: 50, keepNext: true }));
const K = (name, k, b = (x) => x) => [name, ...['val_f1', 'p', 'r'].map((x) => f(`cls.${k}.${x}`)), b(f(`cls.${k}.f1`)), ...['wf1', 'circle', 'square', 'triangle'].map((x) => f(`cls.${k}.${x}`)), b(`${f(`cls.${k}.wrong`)} / 3,000`)];
c.push(table([23.4, 8.4, 8.6, 7, 7, 10.8, 8.2, 8.6, 9.6, 10], ['Model', 'Valid. F1', 'Precision', 'Recall', 'F1', 'Weighted F1', 'F1 circle', 'F1 square', 'F1 triangle', 'Wrong'], [
  K('Baseline', 'base'), K('C: combined changes', 'c'), K('Teacher D', 'teach'), K('**Final model**', 'rec', (x) => `**${x}**`),
  K(`Small: ${f('p4_s25.params')} parameters`, 's25'), K(`Small: ${f('p4_d25.params')} parameters`, 'd25'),
], { centre: [1, 2, 3, 4, 5, 6, 7, 8, 9], size: 17, strong: [3] }));
c.push(gap(40));

// 7 ---------------------------------------------------------------------------------------------
c.push(H('7  Discussion'));
c.push(P('**What worked, and why**', { spacing: { after: 40 }, keepNext: true }));
c.push(B('**More optimisation.** The errors were small offsets, and removing them takes many small steps. Cosine decay helps only in long runs, where a constant learning rate keeps the weights moving until the end.'));
c.push(B(`**A loss that measures overlap.** Smooth-L1 punishes one pixel equally on small and large boxes; GIoU punishes it more on small ones. On objects of 10–14 px it gained ${f('small.gain')}.`));
c.push(B('**Soft-argmax,** which moved the question “where?” out of the dense layer. Its gain overlaps with that of GIoU, because both correct the centre; this is why C gains less than the sum of its parts.'));
c.push(P('**What did not work, and why**', { spacing: { before: 60, after: 40 }, keepNext: true }));
c.push(B(`**BatchNorm** adds batch-to-batch noise to features that must encode fractions of a pixel. It hurt even with a decaying learning rate (${f('p3_cos_bn.d')}). **CoordConv** and **flips** solve problems this task does not have: the flattened maps already encode position, and the training images already cover the generator’s variety.`));
c.push(B(`**Distillation** raised the class accuracy of S from ${f('valacc.p4_s50')} to ${f('valacc.p4_s50_kd')} but cost mean IoU. The soft-label term was the largest part of the loss and took influence away from the box terms. Synthetic labels are exact, so the teacher’s boxes had nothing to add.`));
c.push(B(`**INT8** lost ${f('int8.val_drop')} mean IoU, just over our limit of 0.005, and we kept to the limit. It was also slower (${f('t_int8.ms2')} against ${f('t_rec.ms2')} ms): in so small a model the conversion steps cost more than integer arithmetic saves.`));
c.push(P('**Limitations**', { spacing: { before: 60, after: 40 }, keepNext: true }));
c.push(B(`**The models are specialists.** In a check made after the freeze, with noise 1.5 times as strong as in training, the final model’s class accuracy fell to ${f('noise.acc_rec')} (three retrains). C, with 12 times the parameters but the same shallow convolutions, fell to ${f('noise.acc_c')}; teacher D stayed at 1.00. Depth, not size, seems to protect. Training with varied noise is the obvious next step.`));
c.push(B('The data are synthetic, with one object per image; photographs are out of scope. We used one validation split and 3 to 5 seeds, so very small effects stay undecided. Labels are ambiguous by about half a pixel per edge, which caps the IoU of small objects. CPU times come from one computer.'));

// 8 ---------------------------------------------------------------------------------------------
c.push(H('8  Contributions, use of AI and reproduction'));
c.push(table([22, 58, 20], ['Team member', 'Contribution (tasks, files, experiments)', 'Part of the talk'], [
  ['{{Name, ID}}', '{{to be filled in}}', '{{slides}}'],
  ['{{Name, ID}}', '{{to be filled in}}', '{{slides}}'],
  ['{{Name, ID}}', '{{to be filled in}}', '{{slides}}'],
]));
c.push(gap(90));
c.push(P('**Use of AI.** We used the AI assistant Claude Code (Anthropic) to write code, run the experiments and draft the documents, including this report. No external code was copied; the methods follow the cited papers. {{Confirm before submitting: every member has checked the results and can explain every line of the code.}}'));
c.push(P('**Reproduction.** `enhanced.py --only recommended` trains, exports and tests the final model; `baseline.py` is unchanged. `launch_dashboard.bat` starts our offline demonstration with the trained models. Decisions, logs and tables are in `docs/` and `outputs/`.'));
c.push(H('References'));
for (const key of cited.slice()) {
  const r = REFS.find((x) => x.key === key);
  const link = r.link.replace(/^https?:\/\/(doi\.org\/|www\.)?/, (m) => (m.includes('doi.org') ? 'doi:' : ''));
  c.push(new D.Paragraph({ spacing: { after: 14 }, indent: { left: 340, hanging: 340 },
    children: runs(`[${cited.indexOf(key) + 1}] ${r.authors} (${r.year}). ${r.title}. *${r.venue.replace(/-/g, '–').replace('arXiv:', 'arXiv:')}*. ${link}`, { size: 17 }) }));
}

// ------------------------------------------------------------------------------------------------ document
const heading = (size, before, after) => ({ run: { font: FONT, size, bold: true, color: BLUE }, paragraph: { spacing: { before, after }, keepNext: true } });
const doc = new D.Document({
  creator: 'ECCE4216 project team', lastModifiedBy: 'ECCE4216 project team', title: 'ShapeVision: small and accurate object localisation',
  subject: 'ECCE4216 Case Study 6', description: '',
  styles: { default: {
    document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 245 } } },
    title: { run: { font: FONT, size: 36, bold: true, color: BLUE }, paragraph: { spacing: { before: 0, after: 40 }, keepNext: true } },
    heading1: heading(26, 170, 60),
  } },
  numbering: { config: [{ reference: 'bullets', levels: [{ level: 0, format: D.LevelFormat.BULLET, text: '•', alignment: D.AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 300, hanging: 220 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1077, bottom: 1021, left: 1134, right: 1134, footer: 500 } } },
    footers: { default: new D.Footer({ children: [new D.Paragraph({ alignment: D.AlignmentType.CENTER, children: [
      new D.TextRun({ text: 'ShapeVision · ECCE4216 Case Study 6 · page ', size: 16, color: '666666' }), new D.TextRun({ children: [D.PageNumber.CURRENT], size: 16, color: '666666' }),
      new D.TextRun({ text: ' of ', size: 16, color: '666666' }), new D.TextRun({ children: [D.PageNumber.TOTAL_PAGES], size: 16, color: '666666' })] })] }) },
    children: c,
  }],
});
D.Packer.toBuffer(doc).then(async (buf) => {
  // Word otherwise shrinks pictures to 200 dpi when it saves or exports the file
  const zip = await require('jszip').loadAsync(buf);
  const name = 'word/settings.xml';
  const xml = await zip.file(name).async('string');
  zip.file(name, xml.replace('</w:compat>', '</w:compat><w:doNotAutoCompressPictures/>'));
  for (const k of Object.keys(zip.files)) if (zip.files[k].dir) delete zip.files[k];          // no folder entries
  const out = await zip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' });
  fs.writeFileSync(OUT, out);
  keep.record(OUT);
  console.log(path.relative(ROOT, OUT), `${(out.length / 1024).toFixed(0)} KiB, ${cited.length} references`);
});
