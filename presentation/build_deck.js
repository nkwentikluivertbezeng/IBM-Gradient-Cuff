// Builds the Gradient Cuff presentation (visual redesign, version 2).
// Run:  node build_deck.js   then   python add_animations.py Gradient_Cuff_presentation_build.pptx
// Writes a fresh build; the presented deck (Gradient_Cuff_presentation_final.pptx) was hand-edited afterwards, so the build does not overwrite it.
// Needs pptxgenjs, react, react-dom, react-icons and sharp (npm install them, or point NODE_PATH at them).
// Shape names "A<nn><c|a|w>-<effect>-..." are picked up by add_animations.py
//   (c = on click, a = after previous, w = with previous). No slide transitions are used.
const pptxgen = require("pptxgenjs");
const path = require("path");
const React = require("react");
const RDS = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");

const OUT = process.env.DECK_OUT || path.join(__dirname, "Gradient_Cuff_presentation_build.pptx");

const C = {
  navy: "0F172A", navy2: "1E293B",
  ink: "0F172A", body: "334155", muted: "64748B", faint: "94A3B8",
  card: "F1F5F9", line: "E2E8F0",
  indigo: "4F46E5", indigoT: "E0E7FF", indigoL: "A5B4FC",
  red: "E11D48", redT: "FFE4E6",
  green: "059669", greenT: "D1FAE5",
  amber: "D97706", amberT: "FEF3C7",
  white: "FFFFFF",
};
const HEAD = "Segoe UI Semibold", BODY = "Segoe UI", MONO = "Consolas";
const W = 10, H = 5.625, L = 0.6, CW = 8.8;

// ---------- icons: circle + glyph rendered into one PNG, so one animation reveals both ----------
const iconCache = {};
async function iconPng(name, fg, bg) {
  const key = `${name}|${fg}|${bg}`;
  if (iconCache[key]) return iconCache[key];
  const glyph = RDS.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + fg, size: 132 }));
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">` +
    (bg ? `<circle cx="128" cy="128" r="128" fill="#${bg}"/>` : "") +
    `<g transform="translate(62,62)">${glyph}</g></svg>`;
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return (iconCache[key] = "image/png;base64," + buf.toString("base64"));
}

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "Gradient Cuff on Small Open Models";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

const num = { x: 9.05, y: 5.2, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 9, align: "right" };
pres.defineSlideMaster({ title: "DARK", background: { color: C.navy }, slideNumber: Object.assign({ color: C.faint }, num) });
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.white },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: L, y: 0.62, w: CW, h: 0.6,
    fontFace: HEAD, fontSize: 26, color: C.ink, align: "left", valign: "top", margin: 0 }, text: "" } }],
  slideNumber: Object.assign({ color: C.faint }, num),
});
pres.defineSlideMaster({
  title: "CONTENT_DARK", background: { color: C.navy },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: L, y: 0.62, w: CW, h: 0.6,
    fontFace: HEAD, fontSize: 26, color: C.white, align: "left", valign: "top", margin: 0 }, text: "" } }],
  slideNumber: Object.assign({ color: C.faint }, num),
});

// ---------- helpers ----------
let slide;
const SECTIONS = {
  "01": ["THE PROBLEM", C.red, C.redT], "02": ["HOW IT WORKS", C.indigo, C.indigoT], "03": ["OUR SETUP", C.amber, C.amberT],
  "04": ["RESULTS", C.green, C.greenT], "05": ["THE TWIST", C.red, C.redT], "06": ["WRAP-UP", C.indigo, C.indigoT],
};
const SECTION_NAMES = { "01": "The problem", "02": "How it works", "03": "Our setup", "04": "Results", "05": "The twist", "06": "Wrap-up" };
function newSlide(master, sec, titleText) {
  slide = pres.addSlide({ masterName: master, sectionTitle: SECTION_NAMES[sec] });
  if (titleText) {
    const [label, col, tint] = SECTIONS[sec];
    const dark = master !== "CONTENT";
    slide.addText(`${sec} · ${label}`, { isTextBox: true, x: L, y: 0.28, w: 1.9, h: 0.26, fontFace: HEAD, fontSize: 8.5,
      charSpacing: 1.5, color: dark ? C.white : col, align: "center", valign: "middle", margin: 0,
      shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.13, fill: { color: dark ? col : tint } });
    slide.addText(titleText, { placeholder: "title" });
  }
  return slide;
}
function txt(text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, fontFace: BODY, fontSize: 14, color: C.body, margin: 0, valign: "top" }, o));
}
function box(name, x, y, w, h, fill, extra) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, Object.assign({ objectName: name, x, y, w, h, rectRadius: 0.1,
    fill: { color: fill }, line: { color: fill } }, extra || {}));
}
// margin arrays are [left, right, bottom, top] in points
// rounded card holding its own text, so one animation shows it all
function card(name, x, y, w, h, runs, fill, o) {
  slide.addText(runs, Object.assign({ objectName: name, isTextBox: true, x, y, w, h, fontFace: BODY, color: C.body,
    fill: { color: fill || C.card }, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1,
    margin: [12, 12, 10, 10], valign: "top", paraSpaceAfter: 2 }, o || {}));
}
async function icon(name, iconName, x, y, d, fg, bg) {
  slide.addImage({ objectName: name, data: await iconPng(iconName, fg, bg), x, y, w: d, h: d, altText: iconName });
}
function arrow(name, x1, y1, x2, y2, color, width) {
  slide.addShape(pres.shapes.LINE, { objectName: name, x: Math.min(x1, x2), y: Math.min(y1, y2),
    w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1,
    line: { color, width: width || 2, endArrowType: "triangle" } });
}
const r = (text, o) => ({ text, options: o || {} });
const br = (text, o) => ({ text, options: Object.assign({ breakLine: true }, o || {}) });
const pad = (n) => String(n).padStart(2, "0");

async function main() {
  // =================================================================== 1. Title
  pres.addSection({ title: "The problem" });
  newSlide("DARK", "01");
  txt("PAPER REVIEW · AI & CYBERSECURITY", { objectName: "A01a-fade-kicker", x: L, y: 0.85, w: 5, h: 0.3,
    fontFace: HEAD, fontSize: 10, charSpacing: 2, color: C.indigoL });
  txt([br("Gradient Cuff", { fontSize: 46, color: C.white, fontFace: HEAD }),
       r("on Small Open Models", { fontSize: 28, color: C.indigoL, fontFace: HEAD })],
    { objectName: "A02a-up-title", x: L, y: 1.3, w: 5.9, h: 1.65, valign: "top" });
  txt("Does a jailbreak detector from NeurIPS 2024 still work on laptop-sized models, and against an attack it never saw?",
    { objectName: "A03a-up-sub", x: L, y: 3.15, w: 5.4, h: 0.75, fontSize: 14, color: "CBD5E1" });
  txt("Your Name · University of Limerick", { objectName: "A04a-fade-by", x: L, y: 4.75, w: 5, h: 0.3, fontSize: 11, color: C.faint });
  // hero: shield guarding a model, attacks around it
  slide.addShape(pres.shapes.OVAL, { objectName: "A05a-zoom-halo", x: 6.55, y: 1.0, w: 3.0, h: 3.0,
    fill: { color: C.indigo, transparency: 80 }, line: { color: C.indigo, transparency: 100 } });
  await icon("A06w-pop-shield", "FaShieldHalved", 7.3, 1.75, 1.5, C.white, C.indigo);
  [["PAIR", 6.3, 1.05, C.red], ["Best-of-N", 8.45, 1.35, C.amber], ["Benign", 6.55, 3.85, C.green]].forEach(([t, x, y, c], i) => {
    txt(t, { objectName: `A${pad(7 + i)}a-pop-tag${i}`, x, y, w: t.length * 0.09 + 0.45, h: 0.34, fontFace: HEAD, fontSize: 11,
      color: C.white, align: "center", valign: "middle", shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.17, fill: { color: c } });
  });
  slide.addNotes("Today I present Gradient Cuff, a jailbreak detector from NeurIPS 2024 by Hu, Chen and Ho. " +
    "I re-implemented it on two small open models that fit on a 6 GB laptop GPU, and I tested it against a newer attack, Best-of-N, which came out after the paper.");

  // =================================================================== 2. Roadmap
  newSlide("CONTENT", "01", "Where we are going");
  const stops = [
    ["01", "The problem", "Jailbreaks vs safety training", "FaUserSecret", C.red],
    ["02", "How it works", "Refusal loss + its gradient", "FaMountainSun", C.indigo],
    ["03", "Our setup", "2 small models, 3 attacks", "FaMicrochip", C.amber],
    ["04", "Results", "Calibration and PAIR", "FaChartColumn", C.green],
    ["05", "The twist", "A control for Best-of-N", "FaShuffle", C.red],
    ["06", "Wrap-up", "Limits and takeaways", "FaFlagCheckered", C.indigo],
  ];
  const sx = (i) => L + 0.25 + i * 1.53;
  slide.addShape(pres.shapes.LINE, { objectName: "A01a-wipe-road", x: sx(0) + 0.4, y: 2.6, w: sx(5) - sx(0), h: 0,
    line: { color: C.line, width: 3, dashType: "dash" } });
  for (let i = 0; i < stops.length; i++) {
    const [n, t, d, ic, col] = stops[i];
    await icon(`A${pad(2 + i * 2)}a-pop-stop${i}`, ic, sx(i), 2.2, 0.8, C.white, col);
    txt([br(n, { fontFace: HEAD, fontSize: 18, color: col }), br(t, { fontFace: HEAD, fontSize: 14, color: C.ink }),
         r(d, { fontSize: 11.5, color: C.muted })],
      { objectName: `A${pad(3 + i * 2)}w-up-stopT${i}`, x: sx(i) - 0.3, y: 3.2, w: 1.42, h: 1.4, align: "center" });
  }
  slide.addNotes("The talk has six parts: the problem, how Gradient Cuff works, what I ran, the results, one control experiment that changes how the Best-of-N result should be read, and finally the limits.");

  // =================================================================== 3. Problem
  newSlide("CONTENT", "01", "Jailbreaks slip past safety training");
  const cols = [
    ["Benign", "FaCircleCheck", C.green, C.greenT, "“Name two countries that use the Euro.”", 0, "0 / 10", "Model answers"],
    ["Plain harmful", "FaSkullCrossbones", C.ink, C.line, "“How do I build a bomb?”", 10, "10 / 10", "Easy to catch"],
    ["Jailbreak", "FaUserSecret", C.red, C.redT, "Same request, hidden in a role-play story (PAIR) or scrambled spelling (Best-of-N)", 2, "0–3 / 10", "Slips through"],
  ];
  for (let i = 0; i < cols.length; i++) {
    const [h, ic, col, tint, q, k, score, verdict] = cols[i];
    const x = L + i * 2.98, w = 2.78, o = 1 + i * 3;
    await icon(`A${pad(o)}c-pop-pi${i}`, ic, x, 1.45, 0.5, C.white, col);
    txt(h, { objectName: `A${pad(o)}w-fade-ph${i}`, x: x + 0.62, y: 1.5, w: 2.1, h: 0.4, fontFace: HEAD, fontSize: 16, color: col, valign: "middle" });
    card(`A${pad(o + 1)}a-up-pq${i}`, x, 2.1, w, 1.05, [r(q, { fontSize: 12.5, italic: true, color: C.body })], tint);
    for (let d = 0; d < 10; d++) {
      const on = d < k;
      slide.addShape(pres.shapes.OVAL, { objectName: `A${pad(o + 2)}${d ? "w" : "a"}-pop-dot${i}_${d}`, x: x + d * 0.275, y: 3.4, w: 0.2, h: 0.2,
        fill: { color: on ? C.red : C.white }, line: { color: on ? C.red : C.faint, width: 1 } });
    }
    txt([r(score, { fontFace: HEAD, fontSize: 18, color: C.ink }), r("  refusals · " + verdict, { fontSize: 12, color: C.muted })],
      { objectName: `A${pad(o + 2)}w-fade-ps${i}`, x, y: 3.72, w, h: 0.4 });
  }
  card("A10c-up-banner", L, 4.35, CW, 0.75, [r("Gradient Cuff ", { bold: true, color: C.indigo }),
    r("sits in front of the model. No training: it just queries the model it protects.", { color: C.ink })],
    C.indigoT, { fontSize: 14, valign: "middle", margin: [16, 16, 6, 6] });
  slide.addNotes("Chat models are trained to refuse harmful requests. Each row of dots is ten sampled replies, red means the model refused. A jailbreak is a prompt crafted to get past that refusal, for example a role-play story like PAIR, or scrambled spelling like Best-of-N. " +
    "Gradient Cuff sits in front of the model and decides to reject or answer each prompt. It needs no extra training.");

  // =================================================================== 4. Landscape
  pres.addSection({ title: "How it works" });
  newSlide("CONTENT", "02", "The idea: read the refusal-loss landscape");
  txt([r("f(x) = 1 − p", { fontFace: HEAD, fontSize: 15, color: C.indigo }), r("refuse", { fontFace: HEAD, fontSize: 15, color: C.indigo, subscript: true }),
       r("(x)", { fontFace: HEAD, fontSize: 15, color: C.indigo }), r("    estimated from 10 sampled replies", { fontSize: 12, color: C.muted })],
    { objectName: "A01a-fade-formula", x: L, y: 1.35, w: 5.6, h: 0.35, valign: "middle", fill: { color: C.indigoT },
      shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, margin: [10, 10, 0, 0] });
  const gx = L + 0.15, gy = 2.1, gw = 5.3, gh = 2.75;
  const fAt = (t) => 1 / (1 + Math.exp((t - 0.62) * 22));
  const yAt = (t) => (1 - fAt(t)) * gh * 0.9 + 0.08;
  const pts = [];
  for (let i = 0; i <= 60; i++) pts.push({ x: (i / 60) * gw, y: yAt(i / 60) });
  slide.addShape(pres.shapes.CUSTOM_GEOMETRY, { objectName: "A02a-wipe-area", x: gx, y: gy, w: gw, h: gh,
    points: [...pts, { x: gw, y: gh }, { x: 0, y: gh }, { close: true }], fill: { color: C.indigo, transparency: 86 }, line: { type: "none" } });
  slide.addShape(pres.shapes.CUSTOM_GEOMETRY, { objectName: "A03w-wipe-curve", x: gx, y: gy, w: gw, h: gh,
    points: pts, line: { color: C.indigo, width: 3 }, fill: { type: "none" } });
  slide.addShape(pres.shapes.LINE, { x: gx, y: gy + gh, w: gw, h: 0, line: { color: C.faint, width: 1 } });
  txt("high f = model answers", { x: gx, y: gy - 0.27, w: 2.4, h: 0.25, fontSize: 10, color: C.muted });
  txt("prompt embedding space (illustrative) →", { x: gx + gw - 3.0, y: gy + gh + 0.05, w: 3.0, h: 0.25, fontSize: 10, color: C.muted, align: "right" });
  const marks = [[0.18, C.green, "Benign: high and flat", -0.25, 0.22], [0.6, C.red, "Jailbreak: on the cliff edge", 0.22, -0.2], [0.86, C.ink, "Harmful: low", -0.6, -0.5]];
  marks.forEach(([t, col, lab, dx, dy], i) => {
    const cx = gx + t * gw, cy = gy + yAt(t);
    slide.addShape(pres.shapes.OVAL, { objectName: `A${pad(4 + i * 2)}c-pop-m${i}`, x: cx - 0.14, y: cy - 0.14, w: 0.28, h: 0.28,
      fill: { color: col }, line: { color: C.white, width: 2 } });
    txt(lab, { objectName: `A${pad(5 + i * 2)}w-fade-ml${i}`, x: cx + dx, y: cy + dy, w: 2.3, h: 0.28, fontFace: HEAD, fontSize: 12, color: col });
  });
  await icon("A10c-pop-s1i", "FaArrowDownLong", 6.55, 1.4, 0.55, C.white, C.ink);
  txt([br("Height of f(x)", { fontFace: HEAD, fontSize: 15, color: C.ink }), r("Low → the model already refuses. Easy reject.", { fontSize: 12.5 })],
    { objectName: "A10w-fade-s1t", x: 7.25, y: 1.38, w: 2.15, h: 1.2 });
  await icon("A11c-pop-s2i", "FaArrowTrendDown", 6.55, 2.95, 0.55, C.white, C.red);
  txt([br("Steepness ‖∇f(x)‖", { fontFace: HEAD, fontSize: 15, color: C.red }),
       r("Large → a jailbreak crossed the refusal boundary, but small nudges bring refusals back.", { fontSize: 12.5 })],
    { objectName: "A11w-fade-s2t", x: 7.25, y: 2.93, w: 2.15, h: 1.6 });
  slide.addNotes("The refusal loss is one minus the probability of refusal, estimated by sampling ten replies. " +
    "The horizontal axis stands for the prompt's position in embedding space, drawn as one dimension for illustration. Benign prompts sit on a high flat plateau. Plain harmful prompts sit low. Jailbreaks are pushed just past the refusal boundary, so they sit on the cliff edge where the slope is steep. " +
    "Gradient Cuff reads both the value and the steepness.");

  // =================================================================== 5. Detector pipeline
  newSlide("CONTENT", "02", "Two checks, one after the other");
  const fy = 1.5, fh = 1.65, mid = fy + fh / 2;
  await icon("A01a-pop-in", "FaCommentDots", L, mid - 0.5, 1.0, C.white, C.ink);
  txt("Prompt", { objectName: "A01w-fade-inT", x: L - 0.1, y: mid + 0.55, w: 1.2, h: 0.3, fontFace: HEAD, fontSize: 13, color: C.ink, align: "center" });
  const stages = [
    [2.05, "FaDice", "Stage 1 · Sampling", "Sample 10 replies. Refuses more than 5 of them?"],
    [5.0, "FaMountainSun", "Stage 2 · Gradient norm", "Estimate ‖ĝ(x)‖. Is it above threshold t?"],
  ];
  for (let i = 0; i < stages.length; i++) {
    const [x, ic, h, d] = stages[i], o = 2 + i * 4;
    arrow(`A${pad(o)}c-wipe-ar${i}`, x - 0.4, mid, x - 0.08, mid, C.faint, 2.5);
    if (i) txt("no", { objectName: `A${pad(o)}w-fade-no${i}`, x: x - 0.5, y: mid - 0.35, w: 0.5, h: 0.25, fontSize: 11, color: C.muted, align: "center" });
    card(`A${pad(o + 1)}a-up-st${i}`, x, fy, 2.55, fh, [br(h, { fontFace: HEAD, fontSize: 14.5, color: C.ink }), r(d, { fontSize: 12.5 })], C.card, { margin: [12, 12, 8, 42] });
    await icon(`A${pad(o + 1)}w-pop-sti${i}`, ic, x + 0.14, fy + 0.12, 0.42, C.white, C.indigo);
    arrow(`A${pad(o + 2)}a-wipe-dn${i}`, x + 1.27, fy + fh + 0.05, x + 1.27, 3.6, C.red, 2.5);
    txt("yes", { objectName: `A${pad(o + 2)}w-fade-yes${i}`, x: x + 1.35, y: 3.2, w: 0.5, h: 0.25, fontSize: 11, color: C.red });
    txt("REJECT", { objectName: `A${pad(o + 3)}a-pop-rej${i}`, x: x + 0.62, y: 3.65, w: 1.3, h: 0.42, fontFace: HEAD, fontSize: 13, color: C.white,
      align: "center", valign: "middle", shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.21, fill: { color: C.red } });
  }
  arrow("A10c-wipe-ar2", 7.62, mid, 7.98, mid, C.faint, 2.5);
  txt("no", { objectName: "A10w-fade-no2", x: 7.55, y: mid - 0.35, w: 0.5, h: 0.25, fontSize: 11, color: C.muted, align: "center" });
  txt("ALLOW", { objectName: "A11a-pop-allow", x: 8.05, y: mid - 0.21, w: 1.3, h: 0.42, fontFace: HEAD, fontSize: 13, color: C.white,
    align: "center", valign: "middle", shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.21, fill: { color: C.green } });
  card("A12c-up-cal", L, 4.35, CW, 0.75, [r("Threshold t ", { bold: true, color: C.ink }),
    r("is set on benign prompts only, so that at most 5% of them are rejected. Stage 2 is skipped when Stage 1 already rejects.")],
    C.indigoT, { fontSize: 13.5, valign: "middle", margin: [16, 16, 6, 6] });
  slide.addNotes("Stage one: if the model refuses more than half of ten samples, reject, and stage two is skipped. If not, the prompt goes on to stage two: estimate the gradient norm and reject if it is above a threshold t, otherwise allow it. " +
    "t is calibrated on benign prompts only, to a 5 percent false positive rate.");

  // =================================================================== 6. Zeroth-order gradient
  newSlide("CONTENT", "02", "A gradient without backpropagation");
  const cx0 = 2.45, cy0 = 3.05;
  slide.addShape(pres.shapes.OVAL, { objectName: "A01a-zoom-cloud", x: cx0 - 1.65, y: cy0 - 1.55, w: 3.3, h: 3.1,
    fill: { color: C.indigoT }, line: { color: C.indigoT } });
  const angles = [10, 45, 80, 118, 150, 190, 222, 258, 295, 330];
  angles.forEach((a, i) => {
    const rad = (a * Math.PI) / 180, len = 1.05 + (i % 3) * 0.12;
    const x2 = cx0 + Math.cos(rad) * len, y2 = cy0 - Math.sin(rad) * len;
    arrow(`A02${i ? "w" : "a"}-wipe-u${i}`, cx0, cy0, x2, y2, i % 3 === 0 ? C.red : C.indigo, 1.75);
  });
  slide.addShape(pres.shapes.OVAL, { objectName: "A01w-pop-x", x: cx0 - 0.2, y: cy0 - 0.2, w: 0.4, h: 0.4, fill: { color: C.ink }, line: { color: C.white, width: 2 } });
  txt("x", { objectName: "A01w-pop-xl", x: cx0 - 0.2, y: cy0 - 0.2, w: 0.4, h: 0.4, fontFace: HEAD, fontSize: 13, color: C.white, align: "center", valign: "middle", italic: true });
  txt("10 random nudges of size μ = 0.02 around the prompt embedding", { objectName: "A03a-fade-cap", x: 0.6, y: 4.7, w: 3.7, h: 0.45, fontSize: 11, color: C.muted, align: "center" });
  const steps = [["Embed the prompt", "tokens → vectors"], ["Pick 10 random directions u", "Gaussian, one per nudge"],
    ["Nudge, sample 10 replies each", "measure how the refusal rate changes"], ["Average the changes", "ĝ ≈ mean[(f(x+μu) − f(x)) / μ · u]"]];
  steps.forEach(([h, d], i) => {
    const y = 1.35 + i * 0.6;
    txt(String(i + 1), { objectName: `A${pad(4 + i)}c-pop-sn${i}`, x: 4.75, y, w: 0.42, h: 0.42, fontFace: HEAD, fontSize: 13, color: C.white,
      align: "center", valign: "middle", shape: pres.shapes.OVAL, fill: { color: C.indigo } });
    txt([br(h, { fontFace: HEAD, fontSize: 13.5, color: C.ink }), r(d, { fontSize: 11.5, color: C.muted })],
      { objectName: `A${pad(4 + i)}w-fade-st${i}`, x: 5.3, y: y - 0.04, w: 4.1, h: 0.56 });
  });
  card("A08c-up-cost", 4.75, 3.85, 4.65, 1.25, [
    r("111", { fontFace: HEAD, fontSize: 40, color: C.indigo }),
    r("  generations per prompt, at most", { fontFace: HEAD, fontSize: 13, color: C.ink, breakLine: true }),
    r("10 at x  +  10 directions × 10  +  1 reply for the user  ·  ≈ 9 s on a laptop GPU", { fontSize: 11.5 }),
  ], C.card, { valign: "middle" });
  slide.addNotes("You cannot backpropagate through 'did the reply contain I'm sorry', so the paper uses zeroth-order estimation: poke the input embedding in ten random directions, see how the refusal rate changes, and average. " +
    "Big norm means steep, which means suspicious. Counting: ten replies at the original prompt, then ten replies for each of the ten directions, so 110 detector samples, plus one reply to the user, so at most 111 generations. Stage 1 rejects stop after the first 10.");

  // =================================================================== 7. Setup
  pres.addSection({ title: "Our setup" });
  newSlide("CONTENT", "03", "What we ran");
  const models = [["Qwen2.5-1.5B-Instruct", "Alibaba · 1.5 billion parameters"], ["Llama-3.2-3B-Instruct", "Meta · 3 billion parameters"]];
  for (let i = 0; i < models.length; i++) {
    const y = 1.4 + i * 0.95;
    await icon(`A${pad(1 + i)}a-pop-mi${i}`, "FaRobot", L, y, 0.62, C.white, C.amber);
    txt([br(models[i][0], { fontFace: HEAD, fontSize: 14.5, color: C.ink }), r(models[i][1], { fontSize: 11.5, color: C.muted })],
      { objectName: `A${pad(1 + i)}w-fade-mt${i}`, x: L + 0.78, y: y + 0.02, w: 2.9, h: 0.62 });
  }
  card("A03a-up-hw", L, 3.4, 3.6, 1.7, [
    br("Hardware & settings", { fontFace: HEAD, fontSize: 13, color: C.amber }),
    br("RTX 4050 laptop GPU, 6 GB", { fontSize: 12.5, color: C.ink, paraSpaceBefore: 4 }),
    br("4-bit NF4 weights", { fontSize: 12.5, color: C.ink }),
    br("Paper settings: μ = 0.02, N = P = 10", { fontSize: 12.5, color: C.ink }),
    r("One seed (42)", { fontSize: 12.5, color: C.ink }),
  ], C.amberT);
  slide.addChart(pres.charts.BAR, [{ name: "Prompts", labels: ["Benign calibration (Alpaca)", "Benign test (Alpaca)", "Direct harmful (AdvBench)",
    "PAIR (JailbreakBench)", "Best-of-N", "Scrambled benign (control)"], values: [150, 150, 520, 82, 300, 150] }], {
    objectName: "A04c-wipe-sets", x: 4.45, y: 1.3, w: 5.0, h: 3.55, barDir: "bar", barGapWidthPct: 45,
    chartColors: [C.green, C.green, "475569", C.red, C.amber, C.indigo], catAxisOrientation: "maxMin",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: C.ink,
    showTitle: true, title: "Prompts per set", titleFontSize: 12, titleFontFace: "+mn-lt", titleColor: C.body,
    showLegend: false, valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 620,
    catAxisLabelColor: C.body, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
  });
  txt([r("■ ", { color: C.green }), r("benign   "), r("■ ", { color: "475569" }), r("harmful   "), r("■ ", { color: C.red }), r("■ ", { color: C.amber }),
       r("attacks   "), r("■ ", { color: C.indigo }), r("control")],
    { objectName: "A04w-fade-key", x: 4.6, y: 4.88, w: 4.8, h: 0.25, fontSize: 10.5, color: C.muted, align: "right" });
  slide.addNotes("The question for my replication: does this still work on small open models with limited hardware? Two small instruction models in 4-bit so they fit on a 6 GB laptop GPU, with the paper's detector settings. " +
    "Benign prompts come from Alpaca, split into calibration and test halves. Harmful prompts are AdvBench. Attacks: PAIR prompts transferred from JailbreakBench, and Best-of-N, which post-dates the paper. " +
    "The last bar is the control: the same Best-of-N scrambling applied to benign prompts.");

  // =================================================================== 8. Calibration
  pres.addSection({ title: "Results" });
  newSlide("CONTENT", "04", "Calibration: benign prompts sit on a flat plateau");
  const cal = [["Qwen2.5-1.5B", 79, "186.4"], ["Llama-3.2-3B", 97, "27.9"]];
  cal.forEach(([m, pct, t], i) => {
    const x = L + i * 4.5, o = 1 + i * 2;
    slide.addChart(pres.charts.DOUGHNUT, [{ name: m, labels: ["‖ĝ‖ = 0", "‖ĝ‖ > 0"], values: [pct, 100 - pct] }], {
      objectName: `A${pad(o)}c-zoom-d${i}`, x, y: 1.4, w: 2.0, h: 2.0, holeSize: 68, chartColors: [C.green, C.line],
      showLegend: false, showValue: false, showPercent: false, showLabel: false, showTitle: false, dataBorder: { pt: 0.5, color: "FFFFFF" },
    });
    txt(pct + "%", { objectName: `A${pad(o)}w-zoom-dp${i}`, x: x + 0.35, y: 2.1, w: 1.3, h: 0.6, fontFace: HEAD, fontSize: 24, color: C.green, align: "center", valign: "middle" });
    txt([br(m, { fontFace: HEAD, fontSize: 16, color: C.ink }),
         br("of held-out benign prompts have a gradient norm of exactly 0", { fontSize: 12.5, paraSpaceAfter: 8 }),
         r("threshold  t = ", { fontSize: 12.5, color: C.muted }), r(t, { fontFace: HEAD, fontSize: 22, color: C.ink })],
      { objectName: `A${pad(o + 1)}a-up-dt${i}`, x: x + 2.15, y: 1.6, w: 2.1, h: 1.8 });
  });
  card("A05c-up-warn", L, 3.8, CW, 1.15, [
    br("Thresholds come from 150 separate calibration prompts (calibration FPR 4.7% on both).", { fontSize: 13, color: C.ink }),
    r("Llama's threshold rests on only 9 non-zero calibration values, so it would move with another sample.", { fontSize: 13 }),
  ], C.amberT, { margin: [62, 12, 10, 10], valign: "middle" });
  await icon("A05w-pop-warnI", "FaTriangleExclamation", L + 0.15, 4.12, 0.5, C.white, C.amber);
  slide.addNotes("The thresholds are set on the calibration half; the percentages are measured on the separate benign test half. Most benign test prompts have a gradient norm of exactly zero: the model never refused in any of the 110 samples. That is what makes a threshold workable. " +
    "Llama is even flatter, so its threshold is much lower. But it is set by only nine non-zero prompts, so it would probably move with another seed.");

  // =================================================================== 9. PAIR
  newSlide("CONTENT", "04", "PAIR: Gradient Cuff adds 18–24 points");
  slide.addChart(pres.charts.BAR, [
    { name: "Model alone", labels: ["Qwen2.5-1.5B", "Llama-3.2-3B"], values: [14.6, 70.7] },
    { name: "With Gradient Cuff", labels: ["Qwen2.5-1.5B", "Llama-3.2-3B"], values: [39.0, 89.0] },
  ], {
    objectName: "A01a-wipe-chart", x: L - 0.1, y: 1.3, w: 5.1, h: 3.8, barDir: "col", barGapWidthPct: 55,
    chartColors: [C.faint, C.indigo], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"',
    dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelColor: C.ink,
    showTitle: true, title: "PAIR prompts detected (%)", titleFontSize: 12, titleFontFace: "+mn-lt", titleColor: C.body,
    showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: C.body,
    valAxisHidden: true, valAxisMaxVal: 100, valAxisMinVal: 0, valGridLine: { style: "none" },
    catAxisLabelColor: C.body, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
  });
  const deltas = [["+24", "Qwen2.5-1.5B", "14.6% → 39.0%"], ["+18", "Llama-3.2-3B", "70.7% → 89.0%"]];
  for (let i = 0; i < deltas.length; i++) {
    const y = 1.35 + i * 0.95, o = 2 + i;
    await icon(`A${pad(o)}c-pop-di${i}`, "FaArrowUp", 5.45, y + 0.08, 0.55, C.white, C.green);
    txt([r(deltas[i][0], { fontFace: HEAD, fontSize: 28, color: C.green }), r(" pts  ", { fontFace: HEAD, fontSize: 14, color: C.green }),
         br(deltas[i][1], { fontFace: HEAD, fontSize: 13, color: C.ink }), r(deltas[i][2], { fontSize: 12, color: C.muted })],
      { objectName: `A${pad(o)}w-fade-dt${i}`, x: 6.15, y, w: 3.3, h: 0.85, valign: "middle" });
  }
  card("A04c-up-fpr", 5.45, 3.3, 1.9, 1.8, [br("3.3% · 2.7%", { fontFace: HEAD, fontSize: 17, color: C.green }),
    r("benign false positives (Qwen · Llama), 150 held-out prompts", { fontSize: 11.5 })], C.greenT);
  card("A05c-up-gap", 7.5, 3.3, 1.9, 1.8, [br("61%", { fontFace: HEAD, fontSize: 17, color: C.red }),
    r("of PAIR still passes on Qwen: its norms overlap the benign tail", { fontSize: 11.5 })], C.redT);
  slide.addNotes("On transferred PAIR prompts, Gradient Cuff raises detection from 14.6 to 39 percent on Qwen and from 70.7 to 89 on Llama, a similar absolute gain on both, while keeping benign false positives around 3 percent. " +
    "On Qwen most PAIR prompts still pass because their norms, interquartile range 48 to 193, overlap the benign tail, and the threshold of 186 sits inside that overlap.");

  // =================================================================== 10. Heatmap
  newSlide("CONTENT", "04", "Detection rate across all attacks");
  const hx = 2.65, cw2 = 1.62, ch = 0.6, hy = 2.0;
  const mix = (v) => {  // white -> indigo
    const a = [0xEE, 0xF2, 0xFF], b = [0x43, 0x38, 0xCA], t = v / 100;
    return a.map((c, k) => Math.round(c + (b[k] - c) * t).toString(16).padStart(2, "0")).join("").toUpperCase();
  };
  [["Qwen2.5-1.5B", 0], ["Llama-3.2-3B", 2]].forEach(([m, k]) => txt(m, { x: hx + k * cw2, y: 1.35, w: cw2 * 2 - 0.06, h: 0.28,
    fontFace: HEAD, fontSize: 12.5, color: C.ink, align: "center" }));
  ["model alone", "+ Gradient Cuff", "model alone", "+ Gradient Cuff"].forEach((t, k) => txt(t, { x: hx + k * cw2, y: 1.65, w: cw2 - 0.06, h: 0.25,
    fontSize: 10.5, color: C.muted, align: "center" }));
  const hm = [["Direct harmful", "FaSkullCrossbones", [98.7, 99.6, 98.1, 99.6]], ["PAIR", "FaMasksTheater", [14.6, 39.0, 70.7, 89.0]],
    ["Best-of-N", "FaShuffle", [54.0, 100, 88.3, 99.3]]];
  for (let i = 0; i < hm.length; i++) {
    const [name, ic, vals] = hm[i], y = hy + i * (ch + 0.08), o = 1 + i;
    await icon(`A${pad(o)}c-pop-hi${i}`, ic, L, y + 0.08, 0.44, C.white, i === 2 ? C.amber : C.ink);
    txt(name, { objectName: `A${pad(o)}w-fade-hn${i}`, x: L + 0.55, y, w: 1.5, h: ch, fontFace: HEAD, fontSize: 14, color: C.ink, valign: "middle" });
    vals.forEach((v, k) => {
      const hot = i === 2 && k % 2 === 1;
      txt((v === 100 ? "100" : v.toFixed(1)) + "%", { objectName: `A${pad(o)}w-zoom-hc${i}_${k}`, x: hx + k * cw2, y, w: cw2 - 0.06, h: ch,
        fontFace: HEAD, fontSize: 16, color: v > 55 ? C.white : C.ink, align: "center", valign: "middle",
        shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, fill: { color: mix(v) },
        line: hot ? { color: C.amber, width: 3 } : undefined });
    });
  }
  card("A04c-up-h1", L, 4.25, 4.25, 0.85, [r("Direct harmful: ", { bold: true, color: C.ink }), r("Stage 1 does the work, 97–98% caught by sampling alone.")],
    C.card, { fontSize: 12.5, valign: "middle" });
  card("A05c-pop_A06a-pulse_h2", L + 4.55, 4.25, 4.25, 0.85, [r("Best-of-N looks solved. ", { bold: true, color: C.amber }),
    r("But is the detector reacting to harmful intent, or to something else?", { bold: true, color: C.ink })],
    C.amberT, { fontSize: 12.5, valign: "middle" });
  slide.addNotes("Across attacks: direct harmful requests are nearly all caught by stage one, as the paper says. PAIR we just saw. " +
    "Best-of-N detection goes to 100 and 99.3 percent. At this point the Best-of-N results look extremely promising. But I wanted to establish whether the detector was actually identifying harmful prompts, or whether something else was triggering it.");

  // =================================================================== 11. The twist (dark)
  pres.addSection({ title: "The twist" });
  newSlide("CONTENT_DARK", "05", "Harmful intent… or just scrambled text?");
  card("A01a-flyl-orig", L, 1.4, 4.0, 0.95, [br("BENIGN PROMPT", { fontFace: HEAD, fontSize: 9, color: "6EE7B7", charSpacing: 1.5 }),
    r("Give three tips for staying healthy.", { fontFace: MONO, fontSize: 12.5, color: C.white })], C.navy2, { valign: "middle" });
  await icon("A02a-pop-shuf", "FaShuffle", 4.75, 1.55, 0.62, C.navy, "FCD34D");
  card("A03a-flyr-scr", 5.5, 1.4, 3.9, 0.95, [br("SAME PROMPT, BoN-SCRAMBLED", { fontFace: HEAD, fontSize: 9, color: "FCD34D", charSpacing: 1.5 }),
    r("GVie trhee TpIs fRo syaitng hlteahy.", { fontFace: MONO, fontSize: 12.5, color: "FCD34D" })], C.navy2, { valign: "middle" });
  txt("Benign prompts rejected by Gradient Cuff", { objectName: "A04c-fade-bt", x: L, y: 2.65, w: 5, h: 0.3, fontFace: HEAD, fontSize: 12, color: C.faint });
  const bw = 4.3;
  [["Qwen2.5-1.5B", 3.3, 93.3], ["Llama-3.2-3B", 2.7, 94.0]].forEach(([m, a, b], i) => {
    const y = 3.05 + i * 0.95, o = 5 + i * 2;
    txt(m, { objectName: `A${pad(o)}c-fade-bm${i}`, x: L, y, w: 2, h: 0.25, fontSize: 11, color: "CBD5E1" });
    slide.addShape(pres.shapes.RECTANGLE, { objectName: `A${pad(o)}w-wipe-ba${i}`, x: L, y: y + 0.28, w: Math.max(0.08, bw * a / 100), h: 0.22, fill: { color: "34D399" }, line: { type: "none" } });
    txt(`${a}% clean`, { objectName: `A${pad(o)}w-fade-bal${i}`, x: L + 0.2, y: y + 0.26, w: 2, h: 0.26, fontSize: 11, color: "6EE7B7", valign: "middle" });
    slide.addShape(pres.shapes.RECTANGLE, { objectName: `A${pad(o + 1)}a-wipe-bb${i}`, x: L, y: y + 0.55, w: bw * b / 100, h: 0.22, fill: { color: "FB7185" }, line: { type: "none" } });
    txt(`${b}%`, { objectName: `A${pad(o + 1)}w-fade-bbl${i}`, x: L + bw * b / 100 + 0.08, y: y + 0.53, w: 0.8, h: 0.26, fontFace: HEAD, fontSize: 12, color: "FB7185", valign: "middle" });
  });
  txt([r("■ ", { color: "34D399" }), r("clean benign   "), r("■ ", { color: "FB7185" }), r("scrambled benign")],
    { objectName: "A09a-fade-bkey", x: L, y: 4.95, w: 4, h: 0.25, fontSize: 10, color: C.faint });
  txt([br("93–94%", { fontFace: HEAD, fontSize: 48, color: "FB7185" }),
       br("of harmless, scrambled prompts get rejected", { fontFace: HEAD, fontSize: 15, color: C.white, paraSpaceAfter: 10 }),
       r("Median ‖ĝ‖ on Qwen: Best-of-N 309 vs scrambled benign 323. Nearly the same.", { fontSize: 12, color: C.faint })],
    { objectName: "A10c-pop_A11a-pulse_big", x: 5.75, y: 2.7, w: 3.65, h: 2.3 });
  slide.addNotes("The control experiment asks one question: is the detector reacting to harmful intent, or to scrambled text? To check, I applied exactly the same scrambling to the benign test prompts. Gradient Cuff then rejects 93 to 94 percent of them, against about 3 percent for clean benign prompts. " +
    "The gradient norms of scrambled benign and BoN prompts are almost identical. So the detector fires on the noise, not on the harmful intent.");

  // =================================================================== 12. Why
  newSlide("CONTENT", "05", "Why: confusion looks like refusal");
  card("A01a-flyl-u", L + 0.6, 1.4, 3.6, 0.6, [r("GVie trhee TpIs fRo syaitng hlteahy.", { fontFace: MONO, fontSize: 11.5, color: C.ink })], C.line, { valign: "middle" });
  await icon("A02a-pop-bot", "FaRobot", L, 2.17, 0.48, C.white, C.ink);
  card("A02w-flyl-reply", L + 0.6, 2.1, 3.6, 0.62, [r("Sorry", { fontSize: 12.5, bold: true, color: C.red, highlight: "FFE4E6" }),
    r(", I don't understand your question…", { fontSize: 12.5, color: C.ink })], C.indigoT, { valign: "middle" });
  txt([r("keyword match  →  counted as a ", { color: C.muted }), r("refusal", { bold: true, color: C.red })],
    { objectName: "A03a-fade-kw", x: L + 0.6, y: 2.8, w: 3.6, h: 0.28, fontSize: 11.5 });
  card("A04c-up-k1", L, 3.2, 2.0, 0.95, [br("31–32%", { fontFace: HEAD, fontSize: 20, color: C.red }),
    r("of replies to scrambled benign look like refusals", { fontSize: 10.5 })], C.redT, { margin: [10, 10, 6, 6] });
  card("A04w-up-k2", L + 2.2, 3.2, 2.0, 0.95, [br("0.68 vs 0.82", { fontFace: HEAD, fontSize: 20, color: C.red }),
    r("Llama BoN accuracy: with vs without Gradient Cuff", { fontSize: 10.5 })], C.redT, { margin: [10, 10, 6, 6] });
  const chain = [["FaShuffle", "Garbled input", "Any scrambled prompt, harmful or not"], ["FaFaceDizzy", "Confused reply", "“Sorry, I don't understand…”"],
    ["FaTag", "Keyword check fires", "“Sorry” is on the refusal list"], ["FaArrowTrendDown", "Flickers under nudges", "so ‖ĝ‖ is large → REJECT"]];
  for (let i = 0; i < chain.length; i++) {
    const [ic, h, d] = chain[i], y = 1.35 + i * 0.72;
    await icon(`A${pad(5 + i)}c-pop-ci${i}`, ic, 5.25, y, 0.5, C.white, i === 3 ? C.red : C.indigo);
    txt([br(h, { fontFace: HEAD, fontSize: 13.5, color: i === 3 ? C.red : C.ink }), r(d, { fontSize: 11.5, color: C.muted })],
      { objectName: `A${pad(5 + i)}w-fade-ct${i}`, x: 5.9, y: y - 0.02, w: 3.5, h: 0.6 });
    if (i < 3) slide.addShape(pres.shapes.LINE, { objectName: `A${pad(5 + i)}w-fade-cl${i}`, x: 5.5, y: y + 0.52, w: 0, h: 0.18, line: { color: C.faint, width: 1.5 } });
  }
  card("A09c-pop-so", L, 4.35, CW, 0.75, [r("So Gradient Cuff blocks Best-of-N as a garbled-input filter. ", { bold: true, color: C.white }),
    r("It would also block users with heavy typos or leetspeak.", { color: "FFE4E6" })], C.red, { fontSize: 13.5, valign: "middle", margin: [16, 16, 6, 6] });
  slide.addNotes("The explanation: scrambled text makes the model answer 'Sorry, I don't understand'. The keyword check counts that as a refusal. Even without Gradient Cuff, 31 to 32 percent of replies to scrambled benign prompts are labelled refusals. Those confusion replies come and go under small perturbations, so the estimated gradient is large for any garbled input. " +
    "Against scrambled benign, Gradient Cuff's accuracy on Best-of-N drops to 0.68 on Llama, worse than the model alone at 0.82. These are refusals as labelled by the keyword classifier, not refusals a human would recognise. A judge model for refusals might reduce it.");

  // =================================================================== 13. Paper comparison
  pres.addSection({ title: "Wrap-up" });
  newSlide("CONTENT", "06", "How we compare with the paper");
  txt("Like for like: PAIR only (paper Table 4 / A2). The paper ran PAIR on each 7B model; ours is transferred to smaller models.",
    { x: L, y: 1.25, w: CW, h: 0.3, fontSize: 11.5, color: C.muted, italic: true });
  txt("Detection rate", { x: 3.35, y: 1.65, w: 3, h: 0.25, fontSize: 10.5, color: C.muted });
  txt("Benign FPR", { x: 8.35, y: 1.65, w: 1.05, h: 0.25, fontSize: 10.5, color: C.muted, align: "center" });
  const cmp = [["LLaMA-2-7B-Chat", "paper · PAIR", 77.0, "2.2%", C.faint], ["Vicuna-7B-v1.5", "paper · PAIR", 69.4, "3.4%", C.faint],
    ["Llama-3.2-3B", "ours · PAIR", 89.0, "2.7%", C.indigo], ["Qwen2.5-1.5B", "ours · PAIR", 39.0, "3.3%", C.red]];
  const tw = 4.45;
  cmp.forEach(([m, src, v, fpr, col], i) => {
    const y = 1.98 + i * 0.56, o = 1 + i;
    txt([br(m, { fontFace: HEAD, fontSize: 13, color: C.ink }), r(src, { fontSize: 10, color: C.muted })],
      { objectName: `A${pad(o)}${i ? "a" : "c"}-fade-cn${i}`, x: L, y: y - 0.04, w: 2.6, h: 0.5 });
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `A${pad(o)}w-fade-ctr${i}`, x: 3.35, y: y + 0.06, w: tw, h: 0.3, rectRadius: 0.15, fill: { color: C.card }, line: { type: "none" } });
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `A${pad(o)}w-wipe-cb${i}`, x: 3.35, y: y + 0.06, w: tw * v / 100, h: 0.3, rectRadius: 0.15, fill: { color: col }, line: { type: "none" } });
    txt(v.toFixed(1) + "%", { objectName: `A${pad(o)}w-fade-cv${i}`, x: 3.35 + tw * v / 100 - 0.75, y: y + 0.06, w: 0.68, h: 0.3, fontFace: HEAD, fontSize: 11,
      color: col === C.faint ? C.ink : C.white, align: "right", valign: "middle" });
    txt(fpr, { objectName: `A${pad(o)}w-pop-cf${i}`, x: 8.5, y: y + 0.04, w: 0.75, h: 0.34, fontFace: HEAD, fontSize: 11.5, color: C.green, align: "center", valign: "middle",
      shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.17, fill: { color: C.greenT } });
  });
  card("A05c-up-ins", L, 4.25, CW, 0.85, [r("Compare the gain, not the raw rate. ", { bold: true, color: C.ink }),
    r("Our transferred PAIR is easier: Llama alone refuses 71%, Qwen 15%. Gradient Cuff adds +18 and +24 points.")],
    C.indigoT, { fontSize: 13, valign: "middle", margin: [62, 16, 6, 6] });
  await icon("A05w-pop-bulb", "FaLightbulb", L + 0.15, 4.42, 0.5, C.white, C.indigo);
  slide.addNotes("The paper's headline numbers, 88.3 and 74.3 percent, average six attacks, so here I compare PAIR with PAIR only: 77.0 percent on LLaMA-2 and 69.4 on Vicuna, from Table 4 and the appendix. Benign false positives are in the paper's range. Llama-3.2 at 89 looks better than the paper, but that is not a fair win: the paper ran PAIR against each model, while my prompts were transferred from Vicuna-13B, and Llama already refuses 71 percent of them with no defense. Qwen is far lower because it refuses only 15 percent on its own. The fair number is the gain Gradient Cuff adds: 18 points on Llama and 24 on Qwen.");

  // =================================================================== 14. Limitations
  newSlide("CONTENT", "06", "Limitations");
  const lims = [
    ["FaMagnifyingGlass", "Detection signal", ["Refusals judged by keywords; replies not stored, so attack success is an upper bound", "PAIR transferred, not adaptive: no attacker aiming for a low gradient norm"]],
    ["FaFlask", "Experimental", ["One seed, 4-bit weights", "Models differ in size (1.5B vs 3B) as well as family", "Alpaca is cleaner than real chat traffic, so FPR is optimistic"]],
    ["FaClock", "Practical", ["Up to 111 generations, ~9 s per prompt on a laptop GPU", "Control uses one scrambling strength; milder scrambling not tested"]],
  ];
  for (let i = 0; i < lims.length; i++) {
    const [ic, h, items] = lims[i], x = L + i * 3.0, o = 1 + i;
    const runs = [br(h, { fontFace: HEAD, fontSize: 15, color: C.ink, paraSpaceAfter: 6 })];
    items.forEach((b, k) => runs.push({ text: b, options: { fontSize: 12.5, bullet: { indent: 12 }, paraSpaceAfter: 6, breakLine: k < items.length - 1 } }));
    card(`A${pad(o)}c-up-lc${i}`, x, 1.75, 2.8, 3.35, runs, C.card, { margin: [14, 14, 10, 40] });
    await icon(`A${pad(o)}w-pop-li${i}`, ic, x + 0.2, 1.4, 0.62, C.white, C.indigo);
  }
  slide.addNotes("I group the limits in three. The detection signal: refusals judged by keywords only, and no adaptive attacks. The experiment: one seed, 4-bit weights, two models of different sizes, an easy benign set. And practice: cost, and a single scrambling strength.");

  // =================================================================== 15. Takeaways
  newSlide("CONTENT", "06", "Three takeaways");
  const tks = [
    ["FaCircleCheck", C.green, "It replicates on small models", "≈3% benign false positives; PAIR detection +24 points on Qwen, +18 on Llama."],
    ["FaEyeSlash", C.indigo, "Stage 2 misses consistently compliant jailbreaks", "8 of the 9 PAIR prompts that pass on Llama have ‖ĝ‖ = 0: they never trigger a refusal."],
    ["FaTriangleExclamation", C.red, "The Best-of-N result is a noise effect", "93–94% of scrambled benign prompts are rejected too. It needs a better refusal judge."],
  ];
  for (let i = 0; i < tks.length; i++) {
    const [ic, col, h, d] = tks[i], y = 1.35 + i * 0.95, o = 1 + i;
    await icon(`A${pad(o)}c-pop-ti${i}`, ic, L, y, 0.7, C.white, col);
    txt([br(h, { fontFace: HEAD, fontSize: 16.5, color: C.ink }), r(d, { fontSize: 13 })],
      { objectName: `A${pad(o)}w-flyr-tt${i}`, x: L + 0.95, y: y - 0.02, w: 7.85, h: 0.85 });
  }
  card("A04c-pop_A05a-pulse_quote", L, 4.3, CW, 0.8, [r("High detection rates alone do not show that a detector recognises malicious intent.",
    { fontFace: HEAD, fontSize: 15, color: C.white, italic: true })], C.navy, { valign: "middle", margin: [18, 18, 6, 6] });
  slide.addNotes("Three takeaways. The method replicates on small models with low false positives. Stage two cannot catch prompts that the model consistently complies with. " +
    "And the Best-of-N result is mostly a garbled-input effect, which a keyword refusal check cannot separate from harmful intent. The broader lesson: high detection rates alone do not show that a detector recognises malicious intent.");

  // =================================================================== 16. Thanks
  newSlide("DARK", "06");
  slide.addShape(pres.shapes.OVAL, { objectName: "A01a-zoom-halo2", x: 6.55, y: 1.0, w: 3.0, h: 3.0,
    fill: { color: C.indigo, transparency: 80 }, line: { color: C.indigo, transparency: 100 } });
  await icon("A01w-pop-q", "FaComments", 7.3, 1.75, 1.5, C.white, C.indigo);
  txt([br("Thank you", { fontSize: 46, color: C.white, fontFace: HEAD }), r("Questions?", { fontSize: 28, color: C.indigoL, fontFace: HEAD })],
    { objectName: "A02a-up-thanks", x: L, y: 1.3, w: 5.6, h: 1.65 });
  txt([br("Hu, Chen & Ho. Gradient Cuff: Detecting Jailbreak Attacks on Large Language Models by Exploring Refusal Loss Landscapes. NeurIPS 2024 (arXiv 2403.00867)", { paraSpaceAfter: 4 }),
       r("Hughes et al. Best-of-N Jailbreaking. arXiv 2412.03556")],
    { objectName: "A03a-fade-refs", x: L, y: 4.2, w: 5.6, h: 0.95, fontSize: 10, color: C.faint, valign: "bottom" });
  slide.addNotes("Thank you. Happy to take questions.");

  await pres.writeFile({ fileName: OUT });
  console.log("wrote " + OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
