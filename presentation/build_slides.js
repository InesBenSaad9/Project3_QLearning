// Builds presentation/Project3_QLearning_MountainCar.pptx
// Usage: npm install pptxgenjs && node presentation/build_slides.js [path/to/apply_theme.js]
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.join(__dirname, "..");
const OUT = path.join(__dirname, "Project3_QLearning_MountainCar.pptx");
const THEME = {
  name: "MountainCar", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2A2A", lt1: "FFFFFF", dk2: "17403C", lt2: "EDF4F2",
            accent1: "35736D", accent2: "F47230", accent3: "257DE0", accent4: "5B6B6A",
            accent5: "B9D2CD", accent6: "00B894", hlink: "257DE0", folHlink: "35736D" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                       // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Tabular Q-Learning for MountainCar-v0";
const C = pres.SchemeColor, S = pres.ShapeType;

// ---- layouts ---------------------------------------------------------------
const title = (color, y, h, size) => ({ placeholder: { options: {
  name: "title", type: "title", x: 0.6, y, w: 12.1, h, fontSize: size, bold: true,
  color, align: "left", valign: "middle", margin: 0 }, text: "" } });
pres.defineSlideMaster({
  title: "Content", background: { color: C.background1 },
  objects: [title(C.text2, 0.4, 0.85, 34),
    { text: { text: "Project 3 · Q-Learning on MountainCar-v0", options: {
      x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } }],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});
pres.defineSlideMaster({ title: "Dark", background: { color: C.text2 },
  objects: [title(C.background1, 0.6, 0.9, 38)] });

// ---- helpers ---------------------------------------------------------------
let n = 0;
const nm = (s) => `${s} ${++n}`;
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, fontSize: 16,
  color: C.text1, valign: "top", objectName: nm("Text"), ...o });
const card = (s, x, y, w, h, color = C.background2) => s.addShape(S.roundRect,
  { x, y, w, h, rectRadius: 0.08, fill: { color }, line: { color, width: 0 }, objectName: nm("Card") });
const bullets = (items, size = 16) => items.map((t, i) => ({ text: t, options: {
  bullet: { indent: 14 }, breakLine: i < items.length - 1, paraSpaceAfter: 8, fontSize: size } }));
const content = (section, t, notes) => {
  const s = pres.addSlide({ masterName: "Content", sectionTitle: section });
  s.addText(t, { placeholder: "title" });
  s.addNotes(notes);
  return s;
};
const cell = (t, o = {}) => ({ text: t, options: { fontSize: 14, color: C.text1, valign: "middle", ...o } });
const head = (t, o = {}) => cell(t, { bold: true, color: C.background1, fill: { color: C.accent1 }, ...o });
const border = [{ type: "none" }, { type: "none" }, { type: "solid", pt: 0.75, color: "CFDEDB" }, { type: "none" }];
const axes = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", catAxisLabelFontSize: 13, valAxisLabelFontSize: 12, dataLabelFontSize: 12,
  catAxisLabelColor: C.text1, valAxisLabelColor: C.accent4, dataLabelColor: C.text1, legendColor: C.text1,
  valGridLine: { color: "E3EBE9", size: 0.75 }, catGridLine: { style: "none" }, legendFontSize: 13 };
// Valley with the car and the flag (drawn, editable)
function valley(s, x0, y0, w, h, fill) {
  const pts = [], N = 60;
  const f = (p) => Math.sin(3 * p) * 0.45 + 0.55;
  for (let i = 0; i <= N; i++) { const p = -1.2 + 1.8 * i / N;
    pts.push({ x: w * i / N, y: h * (1 - f(p)), moveTo: i === 0 }); }
  pts.push({ x: w, y: h + 0.4 }, { x: 0, y: h + 0.4 }, { close: true });
  s.addShape(S.custGeom, { x: x0, y: y0, w, h: h + 0.4, points: pts, fill: { color: fill },
    line: { color: fill, width: 0 }, objectName: "Valley" });
  const at = (p) => [x0 + w * (p + 1.2) / 1.8, y0 + h * (1 - f(p))];
  const [cx, cy] = at(-0.52);
  s.addShape(S.roundRect, { x: cx - 0.35, y: cy - 0.42, w: 0.7, h: 0.28, rectRadius: 0.06,
    fill: { color: C.accent2 }, objectName: "Car body" });
  for (const d of [-0.2, 0.2]) s.addShape(S.ellipse, { x: cx + d - 0.09, y: cy - 0.18, w: 0.18, h: 0.18,
    fill: { color: C.text1 }, objectName: "Wheel" });
  const [fx, fy] = at(0.5);
  s.addShape(S.line, { x: fx, y: fy - 0.9, w: 0, h: 0.9, line: { color: C.accent2, width: 2.5 }, objectName: "Flag pole" });
  s.addShape(S.rtTriangle, { x: fx, y: fy - 0.9, w: 0.45, h: 0.35, fill: { color: C.accent2 }, objectName: "Flag" });
}

// ---- 1. Title --------------------------------------------------------------
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "Dark", sectionTitle: "Introduction" });
  s.addText("Tabular Q-Learning for MountainCar-v0", { placeholder: "title" });
  text(s, "Reproduction and critical analysis of Chavali et al., IEEE MysuruCon 2022",
    { x: 0.6, y: 1.55, w: 11, h: 0.4, fontSize: 20, color: C.accent5 });
  text(s, "Farouk Kbada · Med Aziz Sassi · Ines Ben Saad · Feriel Kouka · Mohamed Aziz Maghraoui · Youssef Slama",
    { x: 0.6, y: 2.2, w: 12, h: 0.35, color: C.background1 });
  text(s, "ESPRIT · Machine Learning · Project 3 · 2026–2027", { x: 0.6, y: 2.6, w: 11, h: 0.35, fontSize: 14, color: C.accent5 });
  valley(s, 0, 3.9, 13.33, 3.2, C.accent1);
  s.addNotes("Presenter: Youssef. Introduce the team and the project in one sentence: we rebuilt the agent of a 2022 paper and checked whether its results hold.");
}

// ---- 2. Problem ------------------------------------------------------------
{
  const s = content("Introduction", "The car must move away from the flag to reach it",
    "Presenter: Youssef. The engine is weaker than gravity on the slope. The car has to go back to gain momentum. The reward is -1 at each step, so nothing tells the agent that it is making progress.");
  valley(s, 0.6, 2.45, 6.6, 2.95, C.accent5);
  text(s, "The score is minus the number of steps: −120 means the flag was reached in 120 steps, −200 means failure.",
    { x: 0.6, y: 6.05, w: 6.6, h: 0.6, fontSize: 14, color: C.accent4 });
  const items = [["The engine is too weak", "Its push is 0.001 per step. Gravity can take back 0.0025."],
    ["The reward gives no hint", "It is −1 at every step, until the flag is reached."],
    ["The state is continuous", "Position and velocity are real numbers. A table needs a finite list of states."]];
  items.forEach(([h, t], i) => { const y = 1.6 + i * 1.7;
    card(s, 7.7, y, 5.03, 1.45);
    text(s, h, { x: 7.95, y: y + 0.17, w: 4.6, h: 0.35, fontSize: 18, bold: true, color: C.accent1 });
    text(s, t, { x: 7.95, y: y + 0.6, w: 4.55, h: 0.7 }); });
}

// ---- 3. Article ------------------------------------------------------------
{
  const s = content("Introduction", "The paper reports −108, apparently from one run",
    "Presenter: Youssef. Chavali et al. use a 12 by 12 grid and change one hyperparameter at a time. -108 is just above the solved threshold of -110. The number of episodes, the decay formula and the way the score is computed are not given.");
  const rows = [["Best configuration", "0.008", "0.99", "0.01", "100", "−108"], ["Faster decay", "0.008", "0.99", "0.01", "10", "−109"],
    ["More exploration", "0.008", "0.99", "0.1", "100", "−166"], ["Higher learning rate", "0.05", "0.99", "0.01", "100", "−164"],
    ["Lower discount factor", "0.008", "0.55", "0.01", "100", "−200"]];
  const changed = [-1, 4, 3, 1, 2];
  s.addTable([["Configuration", "α", "γ", "ε min", "Decay", "Score"].map((t, i) => head(t, { align: i ? "center" : "left" })),
    ...rows.map((r, k) => r.map((t, i) => cell(t, { align: i ? "center" : "left", bold: i === 5 || i === changed[k] || k === 0,
      color: i === changed[k] ? C.accent2 : C.text1, border })))],
    { x: 0.6, y: 1.65, w: 7.3, colW: [2.5, 0.95, 0.95, 0.95, 0.95, 1.0], rowH: 0.52, objectName: "Paper results" });
  text(s, "Orange: the parameter changed in each experiment. 12 × 12 grid.", { x: 0.6, y: 4.95, w: 7.3, h: 0.3, fontSize: 12, color: C.accent4 });
  card(s, 8.4, 1.65, 4.33, 3.6);
  text(s, "What the paper does not say", { x: 8.65, y: 1.85, w: 3.9, h: 0.35, fontSize: 18, bold: true, color: C.accent1 });
  text(s, bullets(["Number of training episodes", "Formula of the decay", "How the score is computed", "Random seeds, or number of runs"]),
    { x: 8.65, y: 2.45, w: 3.9, h: 2.5 });
  text(s, [{ text: "Our question: ", options: { bold: true, color: C.accent1 } }, { text: "do these results hold when training is repeated with many seeds?" }],
    { x: 0.6, y: 5.75, w: 12.1, h: 0.45, fontSize: 20 });
  text(s, "S. T. Chavali, C. T. Kandavalli, T. M. Sugash, J. Amudha, IEEE MysuruCon 2022, doi:10.1109/mysurucon55714.2022.9972352",
    { x: 0.6, y: 6.5, w: 12.1, h: 0.3, fontSize: 11, color: C.accent4 });
}

// ---- 4. Environment --------------------------------------------------------
pres.addSection({ title: "Method" });
{
  const s = content("Method", "A random agent never reaches the flag",
    "Presenter: Farouk. 1,500 episodes per policy. Even 100,000 random episodes give no success. The momentum rule is written by hand: it shows the task is possible, but it uses knowledge that the agent does not have.");
  s.addImage({ path: path.join(ROOT, "task1-environment/figures/en/fig2_trajectories.png"), x: 0.6, y: 1.55, w: 7.4, h: 4.37,
    altText: "Position of the car over time for the random, always right and momentum policies", objectName: "Trajectories" });
  text(s, "Position of the car from the same start, for three policies that do not learn.", { x: 0.6, y: 6.1, w: 7.4, h: 0.3, fontSize: 12, color: C.accent4 });
  [["−200", "Random agent: our baseline, 0% success", C.accent3], ["−200", "Always pushing right: the engine is too weak", C.accent2],
   ["−119", "Momentum rule written by hand: 100% success", C.accent1]].forEach(([v, t, c], i) => { const y = 1.55 + i * 1.55;
    card(s, 8.5, y, 4.23, 1.3);
    text(s, v, { x: 8.7, y, w: 1.55, h: 1.3, fontSize: 36, bold: true, color: c, valign: "middle" });
    text(s, t, { x: 10.3, y, w: 2.3, h: 1.3, fontSize: 15, valign: "middle" }); });
}

// ---- 5. Discretization -----------------------------------------------------
{
  const s = content("Method", "A 12 × 12 grid turns the state into a table",
    "Presenter: Med Aziz Sassi. Each variable is cut into N equal intervals. 8 is too coarse. 12 and 20 are close with 20,000 episodes, and level with 100,000. We keep 12, like the paper.");
  s.addImage({ path: path.join(ROOT, "task2-discretization/discretization_grids.png"), x: 0.6, y: 1.5, w: 12.1, h: 3.63,
    altText: "Grids of 8, 12 and 20 intervals with the states visited by a random agent", objectName: "Grids" });
  [["8 × 8", "192 Q-values", "−190", "Too coarse: one cell mixes states that need different actions"], ["12 × 12", "432 Q-values", "−155", "Our choice, same as the paper"],
   ["20 × 20", "1,200 Q-values", "−160", "More precise, but needs more training"]].forEach(([g, q, v, t], i) => { const x = 0.6 + i * 4.13, on = i === 1;
    card(s, x, 5.35, 3.84, 1.4, on ? C.accent1 : C.background2);
    const c = on ? C.background1 : C.text1;
    text(s, v, { x: x + 0.2, y: 5.35, w: 1.2, h: 1.4, fontSize: 30, bold: true, color: on ? C.background1 : C.accent1, valign: "middle" });
    text(s, [{ text: `${g}, ${q}`, options: { bold: true, breakLine: true } }, { text: t }], { x: x + 1.45, y: 5.35, w: 2.3, h: 1.4, fontSize: 14, color: c, valign: "middle" }); });
}

// ---- 6. Methodology --------------------------------------------------------
{
  const s = content("Method", "Q-Learning learns the value of each action",
    "Presenter: Ines. The new value moves towards the target by a step alpha. When the flag is reached there is no future value. When the episode is cut at 200 steps, we keep the future value. Epsilon and alpha both follow the logarithmic schedule, which is our interpretation of the decay rate of the paper.");
  card(s, 0.6, 1.55, 12.13, 1.35);
  text(s, "Q(s, a)  ←  Q(s, a) + α [ r + γ max Q(s′, ·) − Q(s, a) ]", { x: 0.6, y: 1.55, w: 12.13, h: 1.35, fontSize: 30, fontFace: "Cambria", align: "center", valign: "middle", color: C.text2 });
  [["α", "Learning rate", "How much a new observation counts"], ["γ", "Discount factor", "How much future rewards count"], ["ε", "Exploration", "Share of random actions"]].forEach(([g, h, t], i) => {
    const y = 3.3 + i * 1.15;
    s.addShape(S.ellipse, { x: 0.6, y, w: 0.8, h: 0.8, fill: { color: C.accent1 }, objectName: nm("Badge") });
    text(s, g, { x: 0.6, y, w: 0.8, h: 0.8, fontSize: 24, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, [{ text: h, options: { bold: true, breakLine: true, fontSize: 18 } }, { text: t }], { x: 1.65, y, w: 4.2, h: 0.8, valign: "middle" }); });
  s.addImage({ path: path.join(ROOT, "task5-comparison/figures/epsilon_schedules.png"), x: 6.5, y: 3.15, w: 6.0, h: 3.44, altText: "Epsilon over the episodes for three settings", objectName: "Schedules" });
}

// ---- 7. Architecture -------------------------------------------------------
{
  const s = content("Method", "One shared module runs every experiment",
    "Presenter: Ines. All experiments import the same qagent.py without changing it, so the results can be compared. For the integration we trained everything again and found the same scores.");
  const box = (x, y, w, t, sub, dark) => { card(s, x, y, w, 1.15, dark ? C.accent1 : C.background2);
    text(s, [{ text: t, options: { bold: true, fontSize: 17, breakLine: true } }, { text: sub, options: { fontSize: 13 } }],
      { x: x + 0.1, y, w: w - 0.2, h: 1.15, align: "center", valign: "middle", color: dark ? C.background1 : C.text1 }); };
  const arrow = (x, y, w, h, o = {}) => s.addShape(S.line, { x, y, w, h, line: { color: C.accent4, width: 2, endArrowType: "triangle" }, objectName: nm("Arrow"), ...o });
  text(s, "At each step", { x: 0.6, y: 1.5, w: 6, h: 0.35, fontSize: 18, bold: true, color: C.accent1 });
  box(0.6, 2.0, 2.65, "Environment", "Gymnasium"); arrow(3.25, 2.575, 0.5, 0);
  box(3.76, 2.0, 2.65, "Discretize", "observation → cell"); arrow(6.41, 2.575, 0.5, 0);
  box(6.92, 2.0, 2.65, "Choose action", "ε-greedy"); arrow(9.57, 2.575, 0.5, 0);
  box(10.08, 2.0, 2.65, "Update Q", "432 values", true);
  s.addShape(S.line, { x: 11.4, y: 3.15, w: 0, h: 0.45, line: { color: C.accent4, width: 2 }, objectName: "Loop right" });
  s.addShape(S.line, { x: 1.92, y: 3.6, w: 9.48, h: 0, line: { color: C.accent4, width: 2 }, objectName: "Loop bottom" });
  arrow(1.92, 3.15, 0, 0.45, { line: { color: C.accent4, width: 2, beginArrowType: "triangle" } });
  text(s, "next step, until the flag or 200 steps", { x: 4.2, y: 3.68, w: 5, h: 0.3, fontSize: 13, color: C.accent4, align: "center" });
  text(s, "In the repository", { x: 0.6, y: 4.3, w: 6, h: 0.35, fontSize: 18, bold: true, color: C.accent1 });
  s.addTable([["qagent.py", "train() and evaluate_greedy(), used by every experiment"], ["env_baseline.py", "Environment facts and policies that do not learn"],
    ["rerun_all.py", "Trains every configuration again, in one command"], ["check_results.py", "31 published scores compared with the rerun: all match"]]
    .map(([a, b]) => [cell(a, { bold: true, color: C.accent1, border }), cell(b, { border })]),
    { x: 0.6, y: 4.75, w: 12.13, colW: [2.9, 9.23], rowH: 0.48, objectName: "Modules" });
}

// ---- 8. Protocol -----------------------------------------------------------
pres.addSection({ title: "Results" });
{
  const s = content("Results", "We change one parameter at a time, over many seeds",
    "Presenter: Feriel. The reference is the best configuration of the paper. The score is measured without exploration. Three seeds come from the full Gymnasium runs, and 200 seeds from a compiled copy that is much faster.");
  card(s, 0.6, 1.6, 4.6, 4.9, C.accent1);
  text(s, "Reference configuration", { x: 0.9, y: 1.85, w: 4, h: 0.35, fontSize: 18, bold: true, color: C.background1 });
  s.addTable([["α", "0.008"], ["γ", "0.99"], ["ε min", "0.01"], ["Decay", "100"], ["Grid", "12 × 12"], ["Episodes", "20,000"]].map(([a, b]) =>
    [cell(a, { fontSize: 18, color: C.accent5 }), cell(b, { fontSize: 18, bold: true, color: C.background1, align: "right" })]),
    { x: 0.8, y: 2.45, w: 4.2, colW: [2.1, 2.1], rowH: 0.6, objectName: "Reference" });
  [["3", "seeds with Gymnasium", "42, 123 and 7, for every configuration"], ["500", "test episodes per run", "Without exploration (ε = 0), always from the same starts"],
   ["200", "seeds as a final check", "Compiled copy of the algorithm, 95% confidence interval"]].forEach(([v, h, t], i) => { const y = 1.6 + i * 1.7;
    card(s, 5.6, y, 7.13, 1.5);
    text(s, v, { x: 5.8, y, w: 1.7, h: 1.5, fontSize: 48, bold: true, color: C.accent2, valign: "middle", align: "center" });
    text(s, [{ text: h, options: { bold: true, fontSize: 18, breakLine: true } }, { text: t }], { x: 7.7, y, w: 4.85, h: 1.5, valign: "middle" }); });
}

// ---- 9. Results A ----------------------------------------------------------
{
  const s = content("Results", "A low γ hurts; a higher α alone does not",
    "Presenter: Feriel. Averages over 200 seeds. The confidence intervals are about plus or minus 3 points. With gamma 0.55 a reward ten steps away counts for 0.3 percent of its value. The last configuration is not in the paper.");
  s.addChart(pres.charts.BAR, [
    { name: "Ours (200 seeds)", labels: ["Reference", "α = 0.05", "γ = 0.55", "α = 0.05, γ = 0.55"], values: [-155.4, -151.9, -171.6, -187.9] },
    { name: "Paper", labels: ["Reference", "α = 0.05", "γ = 0.55", "α = 0.05, γ = 0.55"], values: [-108, -164, -200, null] }],
    { x: 0.5, y: 1.5, w: 7.9, h: 5.2, barDir: "col", barGapWidthPct: 60, chartColors: [C.accent1, C.accent5], showValue: true, dataLabelFormatCode: "0",
      dataLabelPosition: "outEnd", valAxisMinVal: -220, valAxisMaxVal: 0, valAxisMajorUnit: 50, catAxisLabelPos: "high", showLegend: true, legendPos: "b",
      showTitle: false, ...axes, altText: "Greedy score for alpha and gamma, ours against the paper", objectName: "Alpha gamma chart" });
  [["γ = 0.55: about 16 points lower", "The flag is over 80 steps away, and the agent barely sees that far. Unlike in the paper, it does not fail completely."],
   ["α = 0.05: no measurable change", "The paper reports a clear loss. We do not find it."],
   ["Together, they are worse", "Raising α only hurts when γ is low. Changing one parameter at a time hides this."]].forEach(([h, t], i) => { const y = 1.6 + i * 1.7;
    text(s, [{ text: h, options: { bold: true, fontSize: 18, color: C.accent1, breakLine: true } }, { text: t }], { x: 8.8, y, w: 3.93, h: 1.5 }); });
}

// ---- 10. Results B ---------------------------------------------------------
{
  const s = content("Results", "Decaying ε fast helps, if α decays slowly",
    "Presenter: Mohamed Aziz Maghraoui. In our code the decay drives both epsilon and alpha. Decay 10 on both is worse, but on epsilon alone it gives our best score at 20,000 episodes. The animation shows the learned policy: it plays in slideshow mode.");
  s.addImage({ path: path.join(ROOT, "task5-comparison/figures/mountaincar_greedy.gif"), x: 0.6, y: 1.6, w: 5.6, h: 3.73,
    altText: "Animation of the trained car reaching the flag", objectName: "Trained car" });
  text(s, "The trained agent: it backs up, then climbs to the flag (seed 42).", { x: 0.6, y: 5.45, w: 5.6, h: 0.3, fontSize: 12, color: C.accent4 });
  const rows = [["Reference", "−108", "−155.4 ± 3.1"], ["ε min 0.1", "−166", "−157.5 ± 2.2"], ["Decay 10 (ε and α)", "−109", "−163.2 ± 2.7"], ["Decay 10 on α only", "–", "−161.6 ± 2.5"], ["Decay 10 on ε only", "–", "−140.9 ± 3.0"]];
  s.addTable([["Configuration", "Paper", "Ours (200 seeds)"].map((t, i) => head(t, { align: i ? "center" : "left", fontSize: 15 })),
    ...rows.map((r, k) => r.map((t, i) => cell(t, { fontSize: 15, align: i ? "center" : "left", bold: k === 4, color: k === 4 ? C.accent1 : C.text1, border })))],
    { x: 6.7, y: 1.6, w: 6.03, colW: [2.6, 1.13, 2.3], rowH: 0.52, objectName: "Decay results" });
  text(s, bullets(["Keeping 10% of random actions changes nothing measurable once exploration is turned off for the test", "Decay 10 lowers α before the agent has often seen the flag"]),
    { x: 6.7, y: 5.1, w: 6.03, h: 1.5 });
}

// ---- 11. Variance ----------------------------------------------------------
{
  const s = content("Results", "A score of −108 is possible, but not typical",
    "Presenter: Mohamed Aziz Maghraoui. Same configuration, only the seed changes. With 20,000 episodes 7.5 percent of the trainings pass the -110 threshold, with 100,000 it is 21 percent. A single run can fall anywhere in this range.");
  s.addChart(pres.charts.BAR, [{ name: "Greedy score", labels: ["Seed 42", "Seed 123", "Seed 2024", "Seed 7", "Seed 99"], values: [-122.2, -183.47, -115.7, -153.3, -146.3] }],
    { x: 0.5, y: 1.95, w: 6.6, h: 4.7, barDir: "col", barGapWidthPct: 55, chartColors: [THEME.colors.accent1], showValue: true, dataLabelFormatCode: "0", dataLabelPosition: "outEnd",
      valAxisMinVal: -220, valAxisMaxVal: 0, valAxisMajorUnit: 50, catAxisLabelPos: "high", showLegend: false, showTitle: false, ...axes,
      altText: "Score of five seeds with the same configuration", objectName: "Seed chart" });
  text(s, "Same settings, five seeds (20,000 episodes)", { x: 0.6, y: 1.5, w: 6.5, h: 0.35, fontSize: 18, bold: true, color: C.accent1 });
  text(s, "Over 200 seeds", { x: 7.6, y: 1.5, w: 5, h: 0.35, fontSize: 18, bold: true, color: C.accent1 });
  const rows = [["Average score", "−155.4", "−134.6"], ["Best seed", "−101.9", "−99.8"], ["Seeds above −110", "7.5%", "21%"]];
  s.addTable([["Training episodes", "20,000", "100,000"].map((t, i) => head(t, { align: i ? "center" : "left", fontSize: 15 })),
    ...rows.map((r) => r.map((t, i) => cell(t, { fontSize: i ? 20 : 15, bold: i > 0, align: i ? "center" : "left", border })))],
    { x: 7.6, y: 2.05, w: 5.13, colW: [2.13, 1.5, 1.5], rowH: 0.68, objectName: "200 seeds" });
  text(s, bullets(["Longer training helps, but does not reach −110 on average", "The threshold of −110 means the task is solved. The paper is just above it, apparently with one run"]), { x: 7.6, y: 5.15, w: 5.13, h: 1.5 });
}

// ---- 12. Conclusion --------------------------------------------------------
pres.addSection({ title: "Conclusion" });
{
  const s = pres.addSlide({ masterName: "Dark", sectionTitle: "Conclusion" });
  s.addText("The method works, but one run proves little", { placeholder: "title" });
  s.addNotes("Presenter: Youssef. The agent finds the momentum strategy alone. The average stays below the threshold. Main lesson: always give the number of runs and the spread with a score. Then take questions.");
  [["What we found", ["The agent discovers the momentum strategy by itself", "Average score of −155, or −135 with five times more training", "Only the effect of a low γ matches the paper"]],
   ["Limits", ["The decay formula and the number of episodes are our choices", "A wide cell mixes different situations, so results vary", "SARSA was not implemented"]],
   ["Next steps", ["Tune the decay of ε and α separately", "Tile coding, to smooth the borders of cells", "Compare with SARSA and DQN on many seeds"]]].forEach(([h, items], i) => { const x = 0.6 + i * 4.13;
    card(s, x, 1.95, 3.84, 3.9, C.accent1);
    text(s, h, { x: x + 0.25, y: 2.15, w: 3.35, h: 0.4, fontSize: 22, bold: true, color: C.background1 });
    text(s, bullets(items), { x: x + 0.25, y: 2.8, w: 3.35, h: 2.9, color: C.background1 }); });
  text(s, "Thank you. Questions?", { x: 0.6, y: 6.3, w: 6, h: 0.5, fontSize: 22, color: C.accent5 });
  text(s, "github.com/InesBenSaad9/Project3_QLearning", { x: 6.7, y: 6.3, w: 6.03, h: 0.5, fontSize: 14, color: C.accent5, align: "right" });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.argv[2]) await require(path.resolve(process.argv[2])).applyTheme(OUT, THEME);
  console.log("Written:", OUT);
})();
