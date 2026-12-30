"""The text of the 3D resort page: its scripts and its HTML. resort_viewer.py writes the page.

LOGIC_JS holds functions that never touch the page, so that the tests can run them without a browser. PAGE_JS does
everything that needs the page or plotly. Nothing here reads or writes a file.

The page loads its data with script tags (<folder>/index.js, then one file per resort), because a browser lets a page
that was opened from disk load scripts but not read other files. The schema of the files is in resort_viewer.py.
"""

from __future__ import annotations

import html
import json

from jinja2 import Environment
from markupsafe import Markup

SCENE = {  # colours of the 3D view, the same in the light and the dark theme
    "sky": "#7f9ab2",           # behind the ground, so that its edge is clear
    "shade": "#d6d3cc",         # ground that lies in the shade
    "lit": "#f0eee9",           # ground that faces the light; black runs stay readable on both
    "ink": "#191919",           # text, the scale bar and the dark edge of the chosen run
    "mark": "#ffd400",          # around the chosen run; it needs the dark edge, as it is hardly darker than the ground
    "lift": "#3d5a73", "area": "#5c5953",       # lifts, and the sign for an outline in the legend
    "faint": "#a39f96"}         # runs that a filter took out

LOGIC_JS = r"""
// Everything here works without the page. Runs, areas and heights are those of a file after toMetres(). m is 0, 1 or 2: the
// candidate.
const LIFT_M = 4;                               // lines are drawn this far above the ground
const VERTEX_M = 25;                            // a line gets a vertex at least this often, so that it follows the ground
const ROUNDING = 1e-9;                          // of a cell: so far outside of the last one a place still counts as on its edge
const ROOM_M = [5, 15];                         // free height below and above everything: plotly cuts off what reaches out
const LIGHT = [-0.5, 0.5, Math.SQRT1_2];        // towards the light: from the north-west, 45 degrees high (east, north, up)
const REACH_PX = 12;                            // a line this close to the pointer is the one meant
const CLOSE = 1.6, CLOSEST = 0.25;              // distance of the camera from a run: times its size, and at least this
const MIN_LOOK = 0.02;                          // nearer to its centre, or below it, the camera gives no direction (lookFrom);
                                                // the wheel stops at 0.01, and the eye can then lie below the centre
const BARS_M = [200, 500, 1000, 2000];          // lengths of the scale bar
const AT_FIRST = { resort: null, run: null, model: null, mode: "diff", only: 0, cls: null, x: 1,
  as: null };                                   // without an address; as: the resort where the runs are rated, null for their own
const CHOICES = { model: [1, 2, 3], mode: ["diff", "official", "model"], only: [0, 1], cls: [0, 1, 2, 3],
  x: [1, 1.5, 2] };                             // what an address may say
const CLASS_GROUPS = ["c0", "c1", "c2", "c3", "none"];
const GROUPS = { diff: ["easier2", "easier1", "same", "harder1", "harder2", "none"],
  official: CLASS_GROUPS, model: CLASS_GROUPS };          // the colour groups of each mode, in the order of the legend
const NO_CLASS = { unrated: "no rating", freeride: "freeride", held_back: "rating held back",
  dropped: "left out" };                        // kind of run -> what its label says instead of a class
const FEW_FOR_SHARE = 8, FEW_FOR_RESORT = 20;   // with fewer runs there is no share in percent, and no judgement of a resort
const ONE_WAY = 0.3;                            // an average difference beyond this many classes is worth a sentence
const COARSE_M = 30;                            // spacing of heights that hides most of what makes a run steep
const EXTRAPOLATED = ["unrated", "freeride"];   // kinds with a prediction but without a rating on the scale
const RANKS = { slope_p90_grp_rank: "Steepest tenth", steepest_100m_grp_rank: "Steepest 100 m" };      // ranks beside other runs
const MAX_RATIO = 5, LINE_POINTS = 500;         // of the height profile: how much larger heights are at most; points of its line
const OSM = "https://www.openstreetmap.org";
const EVIDENCE = { dev: "development", test: "test", dev_area: "development (areas)", test_area: "test (areas)",
  moved: "rated there", moved_area: "rated there (areas)" };    // what a comparison is worth, lines and areas apart; never added
                                                // up. moved: a run as if at another resort, compared with its rating here
const COUNTED = { ...EVIDENCE, other: "without a comparison", other_area: "without a comparison (areas)" };

// ---------- one resort

function toMetres(file, kinds) {                // x and y from the south-west corner of the ground, heights above sea level
  const metres = flat => flat.map((value, i) => (i % 3 === 2 ? file.base : 0) + value / 10);
  return { key: file.key, step: file.terrain.step,
    z: file.terrain.z.map(row => row.map(value => value === null ? null : file.base + value / 10)),
    runs: file.runs.map(run => ({ ...run, evidence: kinds[run.kind].evidence, l: run.l.map(metres) })),
    areas: file.areas.map(run => ({ ...run, area: true, evidence: kinds[run.kind].evidence && `${kinds[run.kind].evidence}_area`,
      l: run.l.map(metres), path: run.path.map(metres) })),     // l: its outline, path: the way down it, empty without one
    lifts: file.lifts.map(lift => ({ ...lift, l: metres(lift.l) })) };
}

const groundSize = resort => [resort.z[0].length - 1, resort.z.length - 1].map(cells => cells * resort.step);    // width, length

function axisRanges(resort) {                   // what the axes show: the ground, and what lies beside it or beside a gap in it
  const [width, length] = groundSize(resort), ranges = [[0, width], [0, length], [Infinity, -Infinity]];
  const hold = (axis, value) => { if (value !== null)
    ranges[axis] = [Math.min(ranges[axis][0], value), Math.max(ranges[axis][1], value)]; };
  for (const row of resort.z) for (const height of row) hold(2, height);
  const parts = [...resort.runs, ...resort.areas].flatMap(way => way.l).concat(resort.lifts.map(lift => lift.l));
  for (const part of parts) part.forEach((value, i) => hold(i % 3, value));
  return { x: ranges[0], y: ranges[1], z: [ranges[2][0] - ROOM_M[0], ranges[2][1] + ROOM_M[1]] };
}

function shade(z, step) {                       // from true heights, so that it stays the same when the heights are drawn larger
  const slope = (before, here, after) => {      // from both neighbours, or from the one that has a height
    const from = before ?? here, to = after ?? here, steps = (before == null ? 0 : 1) + (after == null ? 0 : 1);
    return steps ? (to - from) / (steps * step) : 0; };
  return z.map((row, j) => row.map((here, i) => {
    if (here === null) return null;
    const east = slope(row[i - 1], here, row[i + 1]), north = slope((z[j - 1] || [])[i], here, (z[j + 1] || [])[i]);
    return Math.max(0, (LIGHT[2] - LIGHT[0] * east - LIGHT[1] * north) / Math.hypot(east, north, 1)); }));
}

// Plotly draws a cell of a large grid as two triangles, and fills a small grid with nodes between its own (bilinear). The
// higher of the two heights is taken, so that no line sinks into the ground.
function surfaceAt(resort, x, y) {
  const { z, step } = resort, columns = z[0].length, rows = z.length;
  const i = Math.min(Math.floor(x / step), columns - 2), j = Math.min(Math.floor(y / step), rows - 2);
  const u = x / step - i, v = y / step - j;     // the place inside the cell, from 0 to 1
  if (i < 0 || j < 0 || u > 1 + ROUNDING || v > 1 + ROUNDING) return null;
  const [sw, se, nw, ne] = [z[j][i], z[j][i + 1], z[j + 1][i], z[j + 1][i + 1]];
  if (sw === null || se === null || nw === null || ne === null) return null;
  const bilinear = (1 - v) * (sw + u * (se - sw)) + v * (nw + u * (ne - nw));
  const triangle = u + v <= 1 ? sw + u * (se - sw) + v * (nw - sw) : ne + (1 - u) * (nw - ne) + (1 - v) * (se - ne);
  return Math.max(bilinear, triangle);
}

// The height of a mark that reaches from one x to another, or stands at one place: that of the highest drawn ground below it,
// looked up every metre. Without any ground there, as is usual at the edges, that of the nearest node that has a height, and of
// several equally near ones the highest.
function markHeight(resort, from, to, y) {
  const under = Array.from({ length: Math.floor(to - from) + 1 }, (_, i) => surfaceAt(resort, from + i, y));
  const known = under.filter(height => height !== null);
  if (known.length) return Math.max(...known);
  let best = null, nearest = Infinity;
  resort.z.forEach((row, j) => row.forEach((height, i) => {
    const x = i * resort.step, away = Math.hypot(Math.max(from - x, 0, x - to), j * resort.step - y);
    if (height !== null && (away < nearest || (away === nearest && height > best))) { best = height; nearest = away; } }));
  return best;
}

// ---------- lines: {x, y, z}, with null between two parts and after the last

function drape(resort, parts) {                 // lays the parts of a way on the drawn ground; a part is x,y,z,x,y,z,...
  const line = { x: [], y: [], z: [] };
  const add = (x, y, z) => {
    line.x.push(x); line.y.push(y); line.z.push(Math.max(z, surfaceAt(resort, x, y) ?? z) + LIFT_M); };
  for (const part of parts) {
    add(part[0], part[1], part[2]);
    for (let i = 3; i < part.length; i += 3) {
      const from = part.slice(i - 3, i), by = from.map((value, axis) => part[i + axis] - value);
      const pieces = Math.max(1, Math.ceil(Math.hypot(by[0], by[1]) / VERTEX_M));
      for (let k = 1; k <= pieces; k += 1) add(...from.map((value, axis) => value + by[axis] * k / pieces));
    }
    line.x.push(null); line.y.push(null); line.z.push(null);
  }
  return line;
}

const raised = (line, by) => ({ x: line.x, y: line.y, z: line.z.map(height => height === null ? null : height + by) });

function joined(lines) {
  const all = { x: [], y: [], z: [] };
  for (const line of lines) for (let i = 0; i < line.x.length; i += 1) {
    all.x.push(line.x[i]); all.y.push(line.y[i]); all.z.push(line.z[i]); }
  return all;
}

const barLength = width => BARS_M.reduce((best, own) =>         // of the scale bar: about a quarter of the ground's width
  Math.abs(own - width / 4) < Math.abs(best - width / 4) ? own : best);

// ---------- a run as if it lay at another resort. The definition is that of run_groups.context_features, after this one run was
// added to the group there. rules: what as_if.js holds (what_if.shared); own: slope, steepest 100 m, length and vertical of the
// run, and how high its top is above the lowest run of its own group; group: an entry of rules.groups.

function quantile(values, share) {              // of sorted values, linear between two of them, as pandas has it
  const at = (values.length - 1) * share, low = Math.floor(at), next = Math.min(low + 1, values.length - 1);
  return values[low] + (values[next] - values[low]) * (at - low);
}

function rankAmong(values, own) {               // of own among the values and itself: 1 = the highest; equal ones share theirs
  if (own === null) return null;
  const below = values.filter(value => value < own).length, equal = 1 + values.filter(value => value === own).length;
  return (below + (equal + 1) / 2) / (values.length + 1);
}

function groupFigures(own, group, rules) {      // the resort-related predictors there: block G of model_config.py
  const [slope, steepest, length, vertical, top] = own, n = group.n + 1, small = n < rules.min_runs;
  const slopes = [...group.s, ...(slope === null ? [] : [slope])].sort((a, b) => a - b);
  const median = quantile(slopes, 0.5), iqr = quantile(slopes, 0.75) - quantile(slopes, 0.25);
  const high = Math.max(group.high, top);       // a run that rises above everything there makes that mountain higher
  const z = (slope - median) / (iqr / rules.iqr_per_sd);        // endless where the quartiles are equal, hence the limit
  const figures = { grp_n_runs: n, grp_vertical_m: high, grp_slope_p90_median: median, grp_slope_p90_iqr: iqr,
    slope_p90_grp_rank: rankAmong(group.s, slope),
    slope_p90_grp_z: slope === null ? null : slope === median ? 0 : Math.max(-rules.z_limit, Math.min(rules.z_limit, z)),
    steepest_100m_grp_rank: rankAmong(group.t, steepest), length_grp_rank: rankAmong(group.l, length),
    vertical_grp_rank: rankAmong(group.v, vertical), ele_top_rel: high ? top / high : null };
  if (small) for (const column of Object.keys(figures)) figures[column] = null;
  return { ...figures, ctx_missing: Number(small) };
}

const sigmoid = value => 1 / (1 + Math.exp(-value));
const plusFloor = (proba, floor) => proba.map(own => (own + floor) / (1 + proba.length * floor));
const steps = limits => [...limits, 1].map((limit, k) => limit - (k ? limits[k - 1] : 0));     // P(y <= k) of each k -> P(y = k)

function softmax(values) {
  const most = Math.max(...values), powers = values.map(value => Math.exp(value - most));
  return powers.map(power => power / powers.reduce((a, b) => a + b));
}

function leafOf(tree, values) {                 // values: 32-bit numbers, as the splits are; null: missing
  let node = 0;
  while (tree.f[node] >= 0) {
    const value = values[tree.f[node]], left = value === null ? tree.d[node] === 1 : value < tree.t[node];
    node = left ? tree.l[node] : tree.r[node];
  }
  return tree.t[node];
}

function firstSums(inputs, fixed, figures) {    // of a logit or a network: what the other predictors add, and what these add
  const sums = [...fixed];
  for (const [column, step] of Object.entries(inputs)) {
    let value = figures[column];
    if (value !== null && step.clip) value = Math.max(step.clip[0], Math.min(step.clip[1], value));
    if (value === null && step.fill !== null) value = step.fill;
    if (step.log) value = Math.log1p(value);
    if (step.share) value /= 100;
    if (step.indicator) value = Number(value > 0);
    step.weights.forEach((weight, unit) => { sums[unit] += weight * (value - step.mean) / step.scale; });
  }
  return sums;
}

function modelAs(model, values, fixed, figures) {       // the probabilities of one exported model, before its temperature
  if (model.kind === "trees") {
    const row = model.columns.map(column => values[column] === null ? null : Math.fround(values[column]));
    const harder = model.thresholds.map(({ base, trees }) =>
      sigmoid(trees.reduce((sum, tree) => sum + leafOf(tree, row), base)));
    for (let k = 1; k < harder.length; k += 1) harder[k] = Math.min(harder[k], harder[k - 1]);
    return plusFloor(steps(harder.map(share => 1 - share)), model.floor);
  }
  const sums = firstSums(model.inputs, fixed, figures);
  if (model.kind === "logit") return plusFloor(steps(model.cuts.map(cut => sigmoid(cut - sums[0]))), model.floor);
  return softmax(model.layers.reduce((before, { weights, bias }) => {
    const units = before.map(value => Math.max(0, value));      // what a layer hands on to the next
    return bias.map((start, to) => units.reduce((sum, value, from) => sum + value * weights[from][to], start)); }, sums));
}

function probabilitiesAs(inputs, figures, rules) {      // inputs: the field wi of a run; per candidate, null without an export
  const values = { ...figures };
  rules.columns.forEach((column, i) => { values[column] = inputs.x[i]; });
  return rules.models.map((model, m) => {
    if (!model) return null;
    const proba = modelAs(model, values, inputs.fixed[m], figures);
    return model.temperature === null ? proba
      : softmax(proba.map(own => Math.log(Math.max(own, rules.logit_clip)) / model.temperature)); });
}

function ratedAs(run, group, rules) {           // c, p: as in the file of a resort, null for a model without an export
  const figures = groupFigures(run.wi.own, group, rules), all = probabilitiesAs(run.wi, figures, rules);
  return { figures, c: all.map(proba => proba && proba.indexOf(Math.max(...proba))),
    p: all.map(proba => proba && proba.map(own => Math.round(1000 * own))) };
}

const GROUP_COLUMNS = ["grp_n_runs", "grp_vertical_m", "grp_slope_p90_median", "grp_slope_p90_iqr", "slope_p90_grp_rank",
  "slope_p90_grp_z", "steepest_100m_grp_rank", "length_grp_rank", "vertical_grp_rank", "ele_top_rel",
  "ctx_missing"];                               // in the order of the field here.g

// The run with its ratings there, and in `here` those at its own resort, by the same models. group: null when the run is compared
// with the same runs there. Never give its own group: the run would count twice. A run without a prediction gets none.
function movedWay(run, group, rules) {
  if (!run.wi) return { ...run, evidence: "" };
  const { c, p, g } = run.wi.here, atHome = Object.fromEntries(GROUP_COLUMNS.map((column, i) => [column, g[i]]));
  const there = group ? ratedAs(run, group, rules) : { c, p, figures: atHome };
  return { ...run, ...there, here: { c, p }, evidence: run.area ? "moved_area" : "moved",
    w: [...(there.figures.ctx_missing ? ["tiny_group"] : []), ...run.w.filter(code => code !== "tiny_group")] };
}

// ---------- colours, counts and filters

const reference = (run, m) => run.here ? run.here.c[m] : run.y;         // what a model's class is compared with

function difference(run, m) {
  const model = run.c ? run.c[m] : null, other = reference(run, m);
  return other === null || model === null ? null : model - other;
}

function groupOf(run, mode, m) {
  if (run.kind === "dropped") return "none";
  if (mode === "diff") {
    const by = difference(run, m);
    return by === null ? "none" : by === 0 ? "same" : (by > 0 ? "harder" : "easier") + Math.min(Math.abs(by), 2);
  }
  const level = mode === "official" ? run.y : run.c ? run.c[m] : null;
  return level === null ? "none" : "c" + level;
}

// Whether the filters leave a run in. only: those the model rates differently (see difference); cls: those of this official
// class, or null.
function isKept(run, only, cls, m) {
  return (!only || Boolean(difference(run, m))) && (cls === null || groupOf(run, "official", m) === "c" + cls);
}

function evidenceCounts(runs) {
  const counts = Object.fromEntries(Object.keys(COUNTED).map(which => [which, 0]));
  for (const run of runs) counts[run.evidence || (run.area ? "other_area" : "other")] += 1;
  return counts;
}

const legendCounts = (runs, mode, m) => Object.fromEntries(
  GROUPS[mode].map(group => [group, evidenceCounts(runs.filter(run => groupOf(run, mode, m) === group))]));
const thousands = number => String(Math.round(number)).replace(/\B(?=(\d{3})+$)/g, ",");
const howMany = (n, one = "run") => n === 1 ? `1 ${one}` : `${thousands(n)} ${one}s`;
const countWords = counts => Object.entries(COUNTED)
  .filter(([evidence]) => counts[evidence])
  .map(([evidence, words]) => `${thousands(counts[evidence])} ${words}`).join(", ") || "no runs";

// ---------- how often a model gives the official rating. evidence: a key of EVIDENCE; two of them are never added up

const compared = (runs, m, evidence) => runs.filter(run => run.evidence === evidence && difference(run, m) !== null);

function counts(runs, m, evidence) {            // numbers of runs, by the rules of model_metrics.match_shares
  const off = compared(runs, m, evidence).map(run => difference(run, m)), which = test => off.filter(test).length;
  return { n: off.length, same: which(by => by === 0), harder: which(by => by > 0), easier: which(by => by < 0),
    within_one: which(by => Math.abs(by) <= 1), within_two: which(by => Math.abs(by) <= 2) };
}

function crossTable(runs, m, evidence) {        // a row per class of reference(), in it a number of runs per class of the model
  const table = [0, 1, 2, 3].map(() => [0, 0, 0, 0]);
  for (const run of compared(runs, m, evidence)) table[reference(run, m)][run.c[m]] += 1;
  return table;
}

function averageDifference(runs, m, evidence) { // in classes, above 0 if the model rates harder; null if there is no run
  const off = compared(runs, m, evidence).map(run => difference(run, m));
  return off.length ? off.reduce((a, b) => a + b) / off.length : null;
}

const shareText = (k, n) => n < FEW_FOR_SHARE ? `${k} of ${howMany(n)}`
  : `${Math.round(100 * k / n)}% (${thousands(k)} of ${howMany(n)})`;

function signed(value) {
  const text = Math.abs(value).toFixed(2);
  return Number(text) === 0 ? text : (value > 0 ? "+" : "\u2212") + text;
}

function judgement(n, average) {                // what to make of the shares of a resort; "" if there is nothing to say
  if (!n) return "There is nothing to compare here: no such run has both an official rating and a prediction.";
  if (n < FEW_FOR_RESORT) return "There are too few runs to judge this resort.";
  if (Math.abs(average) <= ONE_WAY) return "";
  return `Most differences here go one way. The resort may simply rate ${average > 0 ? "softer" : "harder"} than others.`;
}

function disagreements(runs, m, evidence) {     // keys; first those most classes apart, then the least sure of reference()
  const far = run => Math.abs(difference(run, m)), given = run => run.p[m][reference(run, m)];
  return compared(runs, m, evidence).filter(run => difference(run, m)).sort((a, b) => far(b) - far(a) || given(a) - given(b))
    .map(run => run.k);
}

function listRows(runs, m, evidence, figures) { // what the list of disagreements() shows; by: classes, given: thousandths
  const own = new Map(runs.map(run => [run.k, run]));
  return disagreements(runs, m, evidence).map(key => {
    const run = own.get(key);
    const official = reference(run, m);         // of a moved run its rating here
    return { key, name: run.n, official, model: run.c[m], by: difference(run, m), given: run.p[m][official],
      steepest: figureOf(run, "p90_grade_pct", figures) }; });
}

function sorted(rows, sort) {                   // sort: [column, 1 or -1], or null for no change; empty cells come last
  if (!sort) return rows;
  const [column, way] = sort, words = new Intl.Collator("en", { numeric: true }).compare;
  const order = (a, b) => typeof a === "string" ? words(a, b) : a - b;
  return [...rows].sort((a, b) => a[column] === null || b[column] === null ? (a[column] === null) - (b[column] === null)
    : way * order(a[column], b[column]));
}

function stepped(keys, key, by) {               // the next key (by = 1) or the one before (-1); it stops at both ends
  const at = keys.indexOf(key);
  if (at < 0) return (by > 0 ? keys[0] : keys[keys.length - 1]) ?? null;
  return keys[Math.min(keys.length - 1, Math.max(0, at + by))];
}

// ---------- what the panel says about a run

const figureOf = (run, column, figures) => run.f ? run.f[figures.findIndex(figure => figure.column === column)] ?? null : null;
const capital = text => text[0].toUpperCase() + text.slice(1);
const byWords = by => by === 0 ? "the same rating"
  : `${["one class", "two classes", "three classes"][Math.abs(by) - 1]} ${by > 0 ? "harder" : "easier"}`;

function percent(thousandths) {                 // a probability; it says 0% and 100% only where the file does
  if (thousandths > 0 && thousandths < 5) return "under 1%";
  return thousandths < 1000 && thousandths >= 995 ? "over 99%" : `${Math.round(thousandths / 10)}%`;
}

function linksOf(run) {                         // own: its page, its history and the map; pieces: the ways it was joined from
  const page = key => `${OSM}/${key[0] === "w" ? "way" : "relation"}/${key.slice(1)}`, [lat, lon] = run.at;
  return { own: [{ text: "OpenStreetMap", href: page(run.k) }, { text: "history", href: `${page(run.k)}/history` },
    { text: "map", href: `${OSM}/?mlat=${lat}&mlon=${lon}#map=16/${lat}/${lon}` }],
    pieces: (run.m || []).map(key => ({ text: key, href: page(key) })) };
}

function kindText(run, kinds, drops) {          // what the prediction for a run is worth, or why it has none
  const { text } = kinds[run.kind];
  if (run.kind === "dropped") return `${text} ${drops[run.drop]}.`;
  if (run.here) return "Rated by the finished model, as while the field is empty. "
    + (run.kind === "dev" ? "It was trained on this run." : "It was not trained on this run.");
  if (!EXTRAPOLATED.includes(run.kind)) return text;
  return `${text} ${run.seen ? "The model trained on other runs of this resort." : "The model never saw this resort."}`;
}

// The official rating beside that of the model; "" where neither is shown. Of a moved run its rating there beside that here.
// there: the label of the other resort; title: the name of the candidate. Both are for moved runs only.
function verdict(run, classes, m, there = null, title = "") {
  if (run.kind === "held_back") return "";
  const mapped = run.y !== null && run.raw && run.raw.trim().toLowerCase() !== classes[run.y] ? ` (mapped as ${run.raw})` : "";
  const official = run.y !== null ? capital(classes[run.y]) + mapped : run.raw || (run.kind === "unrated" ? "none"
    : run.twin ? "not shown, because a run or run area in or around this resort is held back for the final test, and "
      + "this one may be a second drawing of it" : null);       // twin: a run that was left out; the file has no rating of it
  const parts = official ? [`Official: ${official}.`] : [];
  if (!run.c) return [...parts, "No prediction."].join(" ");
  const by = difference(run, m);
  if (run.here) return [...parts, `${title} at ${there}: ${capital(classes[run.c[m]])}, ${byWords(by)}`
    + (by ? ` than here (${capital(classes[run.here.c[m]])}).` : " as here.")].join(" ");
  const model = `Model: ${capital(classes[run.c[m]])}`;
  if (by === null) return [...parts, `${model}.`].join(" ");
  const given = `The model gave ${capital(classes[run.y])} ${percent(run.p[m][run.y])}.`;
  return [...parts, `${model}, ${byWords(by)}.`, given].join(" ");
}

function betweenModels(run, classes) {          // whether the candidates that rate a run give it the same class
  const rated = (run.c || []).filter(own => own !== null).length;
  if (rated < 2) return "";
  const times = classes.map((name, level) => [run.c.filter(own => own === level).length, capital(name)])
    .filter(([n]) => n).sort((a, b) => b[0] - a[0]);
  if (times.length === 1) return `${rated === 2 ? "Both" : "All three"} models say ${times[0][1]}.`;
  return "The models disagree with each other: "
    + (rated === 2 ? `one says ${times[0][1]}, one says ${times[1][1]}.` : times.length === 2
      ? `two say ${times[0][1]}, one says ${times[1][1]}.` : "each gives another rating.");
}

const isStraight = run => run.w.includes("path_straight");      // an area without a way down, measured in one direction

function areaNote(run) {                        // what the figures of a run area are about
  const along = isStraight(run) ? "The length and what is measured along the run are about the straight direction from its top "
    + "to its bottom." : "The length, the steepest 100 m and what is measured along the run are about one way down it, which "
    + "need not be the way it is skied.";
  return "Mapped only as an area, so it is drawn as an outline. The steepest tenth and the shares of the ground slope, the "
    + `vertical and the surroundings are about the whole area. ${along}`;
}

// What a moved run is compared with, and how it compares, at its own resort and there. figures: INDEX.group_figures.
function changeRows(run, figures) {
  const here = Object.fromEntries(GROUP_COLUMNS.map((column, at) => [column, run.wi.here.g[at]]));
  const text = (own, figure) => {               // a rank counts the run itself, which is not steeper or longer than itself
    const value = own[figure.column], isShare = figure.column.endsWith("_grp_rank") && value !== null;
    return figureText(isShare ? 100 * Math.max(0, value - 1 / own.grp_n_runs) : value, figure); };
  return figures.map(figure => ({ label: figure.label.replace(" (1 = yes)", ""), here: text(here, figure),
    there: text(run.figures, figure) }));
}

const mappedAs = run => run.area ? "area" : "line";     // the key of what the index says about lines and areas apart

// How often development runs as sure as this one got their official rating. there: as for verdict().
function trustText(trust, m, run, there = null) {
  if (!run.p) return "";
  if (run.here) return `Nobody rated this run at ${there}, so this cannot be checked.`;
  if (EXTRAPOLATED.includes(run.kind)) return "This prediction cannot be checked: the run has no rating on the scale, and such "
    + "runs may differ from the rated ones the models learned from.";
  const sure = Math.max(...run.p[m]) / 1000, bands = trust[mappedAs(run)][m];
  const { n, same } = bands.filter(band => band.from <= sure).pop() || bands[0];
  if (!n) return "";
  const share = n < FEW_FOR_SHARE ? `${same}` : `${Math.round(100 * same / n)}%`;
  return `At resorts a model had not learned from, predictions this sure matched the official rating in ${share} of `
    + `${howMany(n)} mapped ${run.area ? "only as areas" : "as lines"}.`;
}

const TINY_THERE = "No comparison with other runs: too few runs there.";
const warningTexts = (run, warnings) => run.w.map(code => (run.here && code === "tiny_group" ? TINY_THERE : warnings[code])
  + (code === "mixed_rating" && run.also ? ` Ratings of the pieces: ${run.also.split(";").join(", ")}.` : ""));

function figureText(value, { column, unit, digits }) {
  if (value === null) return "not available";
  if (column === "gladed" || column === "ctx_missing") return value ? "yes" : "no";
  if (digits === null) return value === "untagged" ? "no tag (unknown)" : value;        // not the same as "not groomed"
  if (column === "p90_grade_pct")               // with its angle: 45% alone reads like a share of the run
    return `${thousands(value)}% grade (${Math.round(Math.atan(value / 100) * 180 / Math.PI)}\u00B0)`;
  return (digits ? value.toFixed(digits) : thousands(value)) + (unit === "m" ? " m" : unit);
}

// The figures of a run: {column, label, value, strip, usual}. usual: the middle 80% of the development runs of each class that
// are mapped like this one, as text. strip: the same as {from, to} in percent of the width, and `at`, the place of this run.
// Both are null if there are none. ranges: the part of INDEX.ranges for lines or for areas.
function figureRows(run, figures, ranges) {
  const around = figureOf(run, "grp_n_runs", figures);
  return figures.filter(({ column }) => column !== "grp_n_runs").map(figure => {        // that number is in the ranks
    const { column } = figure, own = figureOf(run, column, figures);
    const isRank = RANKS[column] && own !== null && around;     // a rank counts the run itself, which is not steeper than itself
    const value = isRank ? Math.max(0, own - 1 / around) : own;
    const row = { column, value: figureText(value, figure), strip: null, usual: null };
    row.label = figure.label.replace(" (1 = yes)", "");
    if (run.area && column === "length_m") row.label = `Length of the ${isStraight(run) ? "straight line" : "way"} down`;
    if (isRank) {
      row.value = `${Math.round(100 * value)}%`;
      row.label = `${RANKS[column]}: steeper than ${row.value} of the ${howMany(around)} and run areas in and around `
        + "this resort";
    }
    const stored = column === "dem_res_m" ? null : ranges[column];      // the spacing says nothing about a run
    if (!stored || value === null) return row;
    const usual = stored.map(range => range.includes(null) ? null : range);     // [null, null]: a class without runs
    const ends = usual.filter(Boolean).flat().concat(value, 0), low = Math.min(...ends), wide = Math.max(...ends) - low;
    if (!wide) return row;
    const place = at => 100 * (at - low) / wide;
    row.strip = { at: place(value), bars: usual.map(range => range && { from: place(range[0]), to: place(range[1]) }) };
    const show = end => RANKS[column] ? percent(1000 * end) : figureText(end, figure);
    row.usual = usual.map(range => range ? range.map(show).join(" to ") : "not available");
    return row; });
}

// ---------- what to know about a resort before judging the model by it: a list of {text, banner}

// ways: lines and areas, which are counted apart. other: the entry of the resort at which the runs are rated, null for their own.
// other: the entry of the resort they are rated at, or null. few: whether there are too few runs there to compare with.
function notesOf(entry, ways, figures, other = null, few = false) {
  const runs = ways.filter(way => !way.area), areas = ways.filter(way => way.area), notes = [];
  const add = (text, banner = false) => notes.push({ text, banner });
  const count = (which, one, many) => { for (const [own, name] of [[runs, "run"], [areas, "run area"]]) {
    const n = own.filter(which).length;
    if (n) add(`${howMany(n, name)} ${n === 1 ? one : many}`); } };
  const isKind = kind => way => way.kind === kind;
  const isTested = way => ["test_out", "test_in"].includes(way.kind) || way.kind === "held_back" && !way.seen;
  const tested = [howMany(runs.filter(isTested).length), howMany(areas.filter(isTested).length, "run area")]
    .filter(words => !words.startsWith("0 "));  // or held back at a resort that no model saw
  const isOne = tested.length === 1 && tested[0].startsWith("1 ");
  if (tested.length) add(`${tested.join(" and ")} here ${isOne ? "belongs" : "belong"} to the final test. `
    + "Look, but do not tune the model from what you see here.", true);
  if (2 * runs.filter(run => figureOf(run, "dem_res_m", figures) >= COARSE_M).length > runs.length)
    add(`Most runs here rest at least partly on heights that are ${COARSE_M} m apart: short steep pitches are missing.`, true);
  add("Where the ground is cut away, no heights were fetched; it is not flat.");
  count(isKind("held_back"), "is kept for the final test: its rating and predictions are held back.",
    "are kept for the final test: their ratings and predictions are held back.");
  const around = other ? [other.label, ...other.others] : ["this resort", ...entry.others];
  if (!few && around.length > 1)
    add(`The model compares a run with all runs and run areas of these resorts together: ${around.join("; ")}.`);
  else if (!few && other) add(`The model compares a run with all runs and run areas of ${around[0]}.`);
  if (!entry.named) add("No resort name in OpenStreetMap; called after "
    + `${entry.label.startsWith("Runs near") ? "its position" : "a mapped place nearby"}.`);
  count(isKind("unrated"), "has no official rating.", "have no official rating.");
  count(isKind("freeride"), "is mapped as freeride, which is not a step on the scale.",
    "are mapped as freeride, which is not a step on the scale.");
  count(isKind("dropped"), "is left out of the modeling; choose it to see why.",
    "are left out of the modeling; choose one to see why.");
  if (areas.length) add(`${howMany(areas.length)} ${areas.length === 1
    ? "is mapped only as an area. It is drawn as an outline and counted apart from the lines."
    : "are mapped only as areas. They are drawn as outlines and counted apart from the lines."}`);
  count(way => way.w.includes("nearby"),
    "has no resort name in OpenStreetMap and is shown here because this is the nearest resort.",
    "have no resort name in OpenStreetMap and are shown here because this is the nearest resort.");
  return notes;
}

// ---------- the height profile: per part of the run, or of the way down an area, its stretches {from, to, z0, z1, degrees}. The
// parts follow each other.

function profileOf(run) {                       // from, to: metres along the run; degrees: how steep it goes down (below 0: up)
  let along = 0;
  return (run.area ? run.path : run.l).map(part => {
    const stretches = [];
    for (let i = 3; i < part.length; i += 3) {
      const far = Math.hypot(part[i] - part[i - 3], part[i + 1] - part[i - 2]), z0 = part[i - 1], z1 = part[i + 2];
      stretches.push({ from: along, to: along + far, z0, z1, degrees: Math.atan2(z0 - z1, far) * 180 / Math.PI });
      along += far;
    }
    return stretches; });
}

const bandOf = degrees => degrees < 0 ? -1 : Math.min(4, Math.floor(degrees / 10));
const steepText = degrees => degrees < 0 ? (degrees > -1 ? "climbs under 1 degree" : `climbs ${Math.round(-degrees)}\u00B0`)
  : Math.round(degrees) === 0 ? "level" : `${Math.round(degrees)}\u00B0 down`;

function bandLengths(profile) {                 // metres of each band, and last those that climb
  const metres = [0, 0, 0, 0, 0, 0];
  for (const { from, to, degrees } of profile.flat()) metres[bandOf(degrees) < 0 ? 5 : bandOf(degrees)] += to - from;
  return metres;
}

function profileSize(profile) {
  const all = profile.flat(), heights = all.flatMap(({ z0, z1 }) => [z0, z1]);
  return { length: all.length ? all[all.length - 1].to : 0, low: Math.min(...heights), high: Math.max(...heights) };
}

function distances(length) {                    // round distances for the axis, at most six
  const least = Math.max(1, length / 5), power = 10 ** Math.floor(Math.log10(least));
  const step = [1, 2, 5, 10].map(times => times * power).find(own => own >= least);
  return Array.from({ length: Math.floor(length / step) + 1 }, (_, i) => i * step);
}

// How much larger than distances the heights are drawn: as much as a picture of width x height pixels has room for, in halves.
function profileRatio({ length, low, high }, width, height) {
  const room = high > low ? (height / (high - low)) / (width / length) : MAX_RATIO;
  return Math.max(1, Math.min(MAX_RATIO, Math.floor(2 * room) / 2));
}

const scaleText = ratio => ratio === 1 ? "Heights and distances are drawn to the same scale."
  : `Heights are drawn ${ratio} times as large as distances.`;

// What is drawn: areas: per band the outline of all its stretches down to the height `floor`; line: the profile with a point
// about every metre and the stretch it lies on, so that the pointer finds the steepness anywhere. Both have null between two
// pieces. Two parts stand `gap` metres apart, so ticks says where on the drawing a distance is, and end where it stops.
function profileShapes(profile, gap, floor) {
  const areas = new Map(), line = { x: [], y: [], steps: [] }, { length } = profileSize(profile);
  const spacing = Math.max(1, length / LINE_POINTS);
  profile.forEach((part, i) => {
    let last = null;                            // the band of the stretch before this one
    for (const step of part.filter(own => own.to > own.from)) {
      const band = bandOf(step.degrees), from = step.from + i * gap, to = step.to + i * gap;
      const area = areas.get(band) || areas.set(band, { band, x: [], y: [] }).get(band);
      if (band === last) { area.x.splice(-2); area.y.splice(-2); }              // goes on with the shape instead of closing it
      else { area.x.push(from, from); area.y.push(floor, step.z0); }
      area.x.push(to, to, null); area.y.push(step.z1, floor, null);
      const pieces = Math.ceil((to - from) / spacing);
      for (let k = last === null ? 0 : 1; k <= pieces; k += 1) {
        line.x.push(from + (to - from) * k / pieces); line.y.push(step.z0 + (step.z1 - step.z0) * k / pieces);
        line.steps.push(step); }
      last = band;
    }
    line.x.push(null); line.y.push(null); line.steps.push(null); });
  const shift = along => gap * Math.max(0, profile.findIndex(part => part.length && part[part.length - 1].to >= along));
  const marks = distances(length);
  return { areas: [...areas.values()], line, end: length + gap * (profile.length - 1),
    ticks: { at: marks.map(along => along + shift(along)), text: marks.map(along => `${thousands(along)} m`) } };
}

// ---------- the view. Plotly draws the ground in a box: its middle is 0, its sides are aspect(), and the camera is given in it.

function aspect(ranges, factor) {
  const size = axis => ranges[axis][1] - ranges[axis][0], longer = Math.max(size("x"), size("y"));
  return { x: 2 * size("x") / longer, y: 2 * size("y") / longer, z: 2 * factor * size("z") / longer };
}

const everyAxis = act => ({ x: act("x"), y: act("y"), z: act("z") });

function centreOn(point, ranges, factor) {
  const side = aspect(ranges, factor);
  return everyAxis(axis => ((point[axis] - ranges[axis][0]) / (ranges[axis][1] - ranges[axis][0]) - 0.5) * side[axis]);
}

function pointAt(place, ranges, factor) {       // the way back: a place in plotly's box in metres
  const side = aspect(ranges, factor);
  return everyAxis(axis => ranges[axis][0] + (place[axis] / side[axis] + 0.5) * (ranges[axis][1] - ranges[axis][0]));
}

const home = () => ({ eye: { x: 0.2, y: -1.5, z: 1.3 }, center: { x: 0, y: 0, z: 0 }, up: { x: 0, y: 0, z: 1 } });
                                                // the camera for a whole resort: from the south, and from above
const lengthOf = by => Math.hypot(by.x, by.y, by.z);
const asLong = (by, length) => everyAxis(axis => by[axis] * length / lengthOf(by));     // the same direction, another length

// The way from the centre of a camera to its eye. Of an eye nearer than MIN_LOOK, or below the centre, only the distance counts,
// and at least MIN_LOOK: its direction is that of home(). Otherwise the next run could be seen from under the ground.
function lookFrom(camera) {
  const way = own => everyAxis(axis => own.eye[axis] - own.center[axis]), now = way(camera), far = lengthOf(now);
  return far >= MIN_LOOK && now.z >= 0 ? now : asLong(way(home()), Math.max(far, MIN_LOOK));
}

const setAt = (camera, centre, away) => ({ up: camera.up, center: centre, eye: everyAxis(axis => centre[axis] + away[axis]) });
const moved = (camera, centre) => setAt(camera, centre, lookFrom(camera));      // looks at another place in the same way

function lineBox(line) {                        // the middle of a line and its corners, in metres
  const ends = everyAxis(axis => { const values = line[axis].filter(value => value !== null);
    return [values.reduce((a, b) => Math.min(a, b)), values.reduce((a, b) => Math.max(a, b))]; });
  return { low: everyAxis(axis => ends[axis][0]), high: everyAxis(axis => ends[axis][1]),
    middle: everyAxis(axis => (ends[axis][0] + ends[axis][1]) / 2) };
}

function closeUp(camera, line, ranges, factor) {        // looks at a line from the same side, so close that it fills the view
  const box = lineBox(line), centre = centreOn(box.middle, ranges, factor);
  const low = centreOn(box.low, ranges, factor), high = centreOn(box.high, ranges, factor);
  const distance = Math.max(CLOSEST, CLOSE * Math.max(high.x - low.x, high.y - low.y, high.z - low.z));
  return setAt(camera, centre, asLong(lookFrom(camera), distance));
}

const exaggerationNote = factor => `Heights ${factor}x: ${factor === 1 ? "true to scale" : "slopes look steeper than they are"}`;

// ---------- picking: which line is under the pointer

function screenMatrix(params, scale) {          // from metres to the screen (-1 to 1), of plotly's matrices, column by column
  const times = (a, b) => Array.from(b, (_, i) => [0, 1, 2, 3].reduce((sum, k) => sum + a[i % 4 + 4 * k] * b[i - i % 4 + k], 0));
  const whole = times(times(params.projection, params.view), params.model);
  return whole.map((value, i) => value * [...scale, 1][Math.floor(i / 4)]);
}

function onScreen(matrix, box, x, y, z) {       // the pixel of a point, or null if it is behind the camera
  const row = i => matrix[i] * x + matrix[4 + i] * y + matrix[8 + i] * z + matrix[12 + i], depth = row(3);
  if (depth <= 0) return null;
  return [box.left + (row(0) / depth + 1) / 2 * box.width, box.top + (1 - row(1) / depth) / 2 * box.height];
}

function isHidden(resort, point, eye) {         // whether the ground lies between a point and the eye, both in metres
  const [dx, dy, dz] = [eye.x - point.x, eye.y - point.y, eye.z - point.z], far = Math.hypot(dx, dy);
  const [width, length] = groundSize(resort);
  for (let gone = resort.step; gone < far; gone += resort.step) {
    const x = point.x + dx * gone / far, y = point.y + dy * gone / far;
    if (x < 0 || y < 0 || x > width || y > length) return false;
    if ((surfaceAt(resort, x, y) ?? -Infinity) > point.z + dz * gone / far + LIFT_M) return true;
  }
  return false;
}

// The key of the line nearest to the pointer, or null. sets: lists of [key, line]; a line of a later set counts only where no
// line of an earlier one is near. eye: where the camera is, in metres.
function nearestLine(sets, resort, matrix, box, eye, px, py) {
  for (const lines of sets) {
    const near = [];
    for (const [key, line] of lines) {
      let last = null;                          // the vertex before this one, if they are joined
      for (let i = 0; i < line.x.length; i += 1) {
        const here = line.x[i] === null ? null : onScreen(matrix, box, line.x[i], line.y[i], line.z[i]);
        if (here && last) {
          const dx = here[0] - last[0], dy = here[1] - last[1], square = dx * dx + dy * dy;
          const part = square ? Math.min(1, Math.max(0, ((px - last[0]) * dx + (py - last[1]) * dy) / square)) : 0;
          const distance = Math.hypot(last[0] + part * dx - px, last[1] + part * dy - py);
          if (distance <= REACH_PX) near.push({ key, distance,
            point: everyAxis(axis => line[axis][i - 1] + part * (line[axis][i] - line[axis][i - 1])) });
        }
        last = here;
      }
    }
    const seen = near.sort((a, b) => a.distance - b.distance).find(spot => !isHidden(resort, spot.point, eye));
    if (seen) return seen.key;
  }
  return null;
}

// ---------- the two boxes. An item is {key, label} or {key, label, words}: with words it is found by them, not by its label.

const plain = text => text.normalize("NFD").replace(/[\p{M}'’]/gu, "").toLowerCase();
const wordsOf = text => plain(text).split(/[^\p{L}\p{N}]+/u).filter(Boolean);

function matches(text, items) {
  const wanted = wordsOf(text), start = wanted.join(" ");
  const nameOf = item => wordsOf(item.label.split(",")[0]).join(" ");
  // 0: its name is the text, 1: it starts with the text, 2: it has its words, 3: it has them inside other words, 4: it lacks one
  const rank = item => {
    const words = wordsOf(item.words ?? item.label), whole = words.join(" ");
    if (start && nameOf(item) === start) return 0;
    if (whole.startsWith(start)) return 1;
    return wanted.every(word => words.includes(word)) ? 2 : wanted.every(word => whole.includes(word)) ? 3 : 4; };
  const ranked = items.map(item => [rank(item), item]);
  return [0, 1, 2, 3].flatMap(wantedRank => ranked.filter(([own]) => own === wantedRank).map(([, item]) => item));
}

function pick(text, items) {
  const typed = text.trim().toLowerCase(), only = found => found.length === 1 ? found[0] : null;
  if (!typed) return null;
  return only(items.filter(item => item.key === typed)) || only(items.filter(item => item.key.slice(1) === typed))
    || only(items.filter(item => plain(item.label) === plain(typed))) || only(matches(text, items));
}

// The item that Return chooses in either box: of several the first in the list. A text without a letter or a digit, for which the
// list has every item, means none.
function meantItem(text, items) {
  return wordsOf(text).length ? pick(text, items) || matches(text, items)[0] || null : null;
}

// The key of a run: an id of any resort (known.has), else a run of this resort.
function runMeant(text, items, known) {
  const typed = text.trim().toLowerCase(), item = meantItem(text, items);
  return [typed, "w" + typed, "r" + typed].find(key => known.has(key)) || (item ? item.key : null);
}

function runLabels(runs, figures, classes) {     // a run is found by its name and its id, not by its length or its rating
  const times = new Map();
  for (const run of runs) if (run.n) times.set(plain(run.n), (times.get(plain(run.n)) || 0) + 1);
  return runs.map(run => {
    const parts = [run.n || "Unnamed"], length = figureOf(run, "length_m", figures), top = figureOf(run, "ele_max", figures);
    if (!run.n || times.get(plain(run.n)) > 1) {    // the name alone does not tell which run it is
      if (length !== null) parts.push(`${thousands(length)} m`);
      if (top !== null) parts.push(`top ${thousands(top)} m`);
    }
    if (run.area) parts.push("area");
    return { key: run.k, words: `${parts[0]} ${run.k}`,
      label: `${[...parts, NO_CLASS[run.kind] || classes[run.y]].join(", ")} [${run.k}]` };
  });
}

function inOrder(labels) {                      // by name, those without a name last
  const compare = new Intl.Collator("en", { numeric: true }).compare, unnamed = item => item.label.startsWith("Unnamed,");
  return [...labels].sort((a, b) => unnamed(a) - unnamed(b) || compare(a.label, b.label));
}

// The index holds the resorts by name; sort() keeps that order where the rest is equal.
const resortOrder = entries => [...entries].sort((a, b) => b.named - a.named || (b.dev > 0) - (a.dev > 0));

function openingResort(entries) {               // the named one with the most development runs
  const named = entries.filter(entry => entry.named);
  return (named.length ? named : entries).reduce((best, entry) => entry.dev > best.dev ? entry : best);
}

// The lines beside the pointer. model: the name of the candidate; there: as for verdict().
function aboutRun(run, classes, m, model, there = null) {
  const lines = [run.n || "Unnamed", ...(run.area ? ["Mapped as an area"] : [])];
  if (run.kind === "dropped") return [...lines, "Left out of the modeling"];
  const official = { held_back: "held back", unrated: "none", freeride: "freeride" }[run.kind] || classes[run.y];
  const own = !run.c ? [] : !run.here ? [`${model}: ${classes[run.c[m]]}`]
    : [`${model} at ${there}: ${classes[run.c[m]]}`, `Here: ${classes[run.here.c[m]]}`];
  return [...lines, `Official rating: ${official}`, ...own];
}

// ---------- the address: #resort=w1&run=w9&model=2&mode=diff&only=1&cls=3&x=1.5&as=w5

function readHash(text) {
  const parts = new Map(text.replace(/^#/, "").split("&").map(part => part.split("=")));
  const free = name => {                        // the page looks up whether there is such a resort or run
    try { return decodeURIComponent(parts.get(name) || "") || null; } catch (error) { return parts.get(name); } };
  const known = Object.entries(CHOICES).map(([name, values]) =>
    [name, values.find(value => String(value) === parts.get(name)) ?? AT_FIRST[name]]);
  return { resort: free("resort"), run: free("run"), as: free("as"), ...Object.fromEntries(known) };
}

const writeHash = state => "#" + Object.keys(AT_FIRST).filter(name => state[name] !== AT_FIRST[name])
  .map(name => `${name}=${encodeURIComponent(state[name])}`).join("&");
"""      # functions without any access to the page, in the plain language only

PAGE_JS = r"""
const byId = name => document.getElementById(name);
const INDEX = window.RESORT_INDEX, plotBox = byId("plot"), tip = byId("tip");
const NAMES = { easier2: "Rated easier by two or more", easier1: "Rated easier by one", same: "Same rating",
  harder1: "Rated harder by one", harder2: "Rated harder by two or more" };     // of the groups of the mode "diff"
const NO_GROUP = { diff: "Nothing to compare", official: "No official rating shown", model: "No prediction" };
const SIGNS = { easier2: "\u25BC\u25BC", easier1: "\u25BC", same: "=", harder1: "\u25B2", harder2: "\u25B2\u25B2" };
const HINT = "Click a run, or choose one by name.";
const keysText = () => `The keys n and p step through the runs ${placeOf() ? "rated differently there"
  : "that the model rates differently"}, Esc clears the choice.`;
const OWN_WORDS = {};                           // the texts of THERE_WORDS as the page has them while no other resort is chosen
const THERE_WORDS = {                           // id -> what it says while the runs are rated as if at another resort
  "mode-diff": "rating there beside rating here", "mode-model": "rating by the model there",
  "only-text": "Only runs rated differently there", "tiles-head": "The rating there beside the rating here",
  "cross-title": "Every rating here against every rating there",
  "tiles-note": "Harder (higher) = the most probable class there is above that here; easier (lower) = below it. Within 1 and "
    + "within 2 include the runs rated the same.",
  "counted-note": "This shows how far the model goes by the runs around. It does not show how often it is right: nobody rated "
    + "these runs there. Runs mapped as lines and runs mapped only as areas are counted apart: choose above which of them.",
  "list-title": "Runs rated differently there" };
const TILES = { same: "Same rating", harder: "Rated harder", easier: "Rated easier", within_one: "Within 1",
  within_two: "Within 2" };                     // of counts(), in the order of the tiles
const COLUMNS = { name: ["Run", 1], official: ["Official", 1], model: ["Model", 1], by: ["Difference", -1],
  given: ["Given to the official rating", 1],
  steepest: ["Steepest tenth (grade)", -1] };   // of the list: heading, first direction
const THERE_COLUMNS = { official: "Here", model: "There", given: "Given there to the rating here" };   // other headings then
const BANDS = ["Under 10\u00B0", "10\u00B0 to 20\u00B0", "20\u00B0 to 30\u00B0", "30\u00B0 to 40\u00B0", "40\u00B0 or more",
  "Climbs"];                                    // of the profile, in the order of bandLengths()
const CLIMB = "#8f8c86";                        // grey in both themes, and striped: some eyes see one of the bands as this grey
const PROFILE = { height: 170, width: 340, margin: { l: 58, r: 22, t: 6, b: 24 } };     // pixels; width: before there is a page
const STILL_MS = 200;                           // the window has its new size when it did not change for this long
const DARKEST = 0.3;                            // shade that gets the darkest colour; level ground has 0.7

const holders = new Map();                      // key of a run -> the resort that holds it
let view = null;                                // the resort on the screen: its file in metres, and what prepare() adds
let state = null;                               // what the screen and the address show, like readHash()
let wanted = null;                              // what was asked for last; differs from state while a file is loading
let ticket = 0;                                 // number of the last request; an answer to an earlier one is dropped
let moves = 0;                                  // how often the page itself moved the camera
let handled = null;                             // the address that was dealt with last
let evidence = "dev";                           // the runs that the tiles, the table and the list are about: a key of EVIDENCE
let sorting = null;                             // how the list is sorted, for sorted()
let asIf = null;                                // the promise of as_if.js, once it was asked for
let rules = null;                               // what it holds, once it is there
let listed = { what: "", keys: [], tags: new Map() };   // the list on the page: what it is of, and its rows by key

function make(tag, text = "", kind = "") {
  const made = document.createElement(tag);
  made.textContent = text; made.className = kind;
  return made;
}

function option(value, text, disabled = false) {
  const made = make("option", text);
  made.value = value; made.disabled = disabled;
  return made;
}

function tableRow(cells, tag = "td") {          // a cell is a text, or a tag that goes into the cell
  const row = make("tr");
  row.append(...cells.map(cell => {
    const made = make(tag, typeof cell === "string" ? cell : "");
    if (typeof cell !== "string") made.append(cell);
    return made; }));
  return row;
}

function say(text, problem = false) {
  byId("message").textContent = text;
  byId("message").className = problem ? "problem" : "small";
}

// ---------- the data

// A promise of what a data file holds, which fails with a message for the reader. take(): finds what the file stored.
function loadScript(name, take) {
  const file = `${FOLDER}/${name}.js`;
  return new Promise((resolve, reject) => {
    const tag = make("script");
    const failed = () => reject(new Error(`${file} could not be loaded. The folder ${FOLDER} must lie beside this page.`));
    tag.onload = () => {
      const loaded = take();
      if (!loaded) return failed();
      tag.remove(); resolve(loaded); };
    tag.onerror = failed;
    tag.src = file;
    document.head.append(tag);
  });
}

const loadFile = key => loadScript(key, () => {         // the raw file of a resort
  const loaded = (window.RESORTS || {})[key];
  if (loaded) delete window.RESORTS[key];       // it is kept in metres; loading it again takes no time
  return loaded; });

function loadRules() {                          // as_if.js, only when it is needed and only once; after a failure again
  asIf = asIf || loadScript("as_if", () => window.AS_IF).then(loaded => { rules = loaded; return loaded; })
    .catch(error => { asIf = null; throw error; });
  return asIf;
}

function prepare(entry, file) {                 // everything about a resort that no choice changes
  const resort = toMetres(file, INDEX.kinds), ways = [...resort.runs, ...resort.areas];
  const nodes = count => Array.from({ length: count }, (_, i) => i * resort.step), ranges = axisRanges(resort);
  return { ...resort, entry, ranges, all: ways, ways: new Map(ways.map(way => [way.k, way])), as: null,
    base: { runs: resort.runs, areas: resort.areas },           // with the ratings of the file, whatever place() does
    lines: new Map(ways.map(way => [way.k, drape(resort, way.l)])),
    paths: new Map(resort.areas.map(way => [way.k, drape(resort, way.path)])),
    items: inOrder(runLabels(ways, INDEX.figures, INDEX.classes)),
    fixed: {                                    // traces that are always the same
      ground: { type: "surface", name: "Ground", x: nodes(resort.z[0].length), y: nodes(resort.z.length), z: resort.z,
        surfacecolor: shade(resort.z, resort.step), cmin: DARKEST, cmax: 1, colorscale: [[0, SCENE.shade], [1, SCENE.lit]],
        showscale: false, hoverinfo: "skip", lighting: { ambient: 1, diffuse: 0, specular: 0, fresnel: 0 },
        contours: everyAxis(() => ({ highlight: false })) },
      lifts: lineTrace("Lifts", joined(resort.lifts.map(lift => drape(resort, [lift.l]))), LIFT_LINE) } };
}

// Rates the runs of a resort as if they lay at another one, or at their own again (other: its entry, or null). Only the ways
// change: their lines, the ground and the camera stay.
function place(resort, other) {
  if (resort.as === (other && other.key)) return;
  const group = other && other.group !== resort.entry.group ? rules.groups[other.group] : null;
  const move = ways => other ? ways.map(way => movedWay(way, group, rules)) : ways;
  resort.as = other && other.key;
  resort.runs = move(resort.base.runs); resort.areas = move(resort.base.areas);
  resort.all = [...resort.runs, ...resort.areas];
  resort.ways = new Map(resort.all.map(way => [way.k, way]));
}

const placeOf = () => state && state.as !== null ? holders.get(state.as) : null;       // the entry of the other resort, or null
const placeName = () => placeOf() ? placeOf().label : null;

// ---------- the drawing

const AREA_LINE = { color: SCENE.area, width: 3.5, dash: "solid" }, LIFT_LINE = { color: SCENE.lift, width: 3, dash: "dash" };
const FAINT_LINE = { color: SCENE.faint, width: 1, dash: "solid" }, BAR_LINE = { color: SCENE.ink, width: 6, dash: "solid" };

function lineOf(group) {                        // colour, width and dash of the runs of one group
  if (group === "none") return { color: COLORS.differences.none, width: 2, dash: "dot" };
  const level = CLASS_GROUPS.indexOf(group);
  if (level >= 0) return { color: COLORS.classes[level], width: level === 3 ? 6 : 5, dash: "solid" };
  return { color: COLORS.differences[group], width: { same: 2, easier1: 5, harder1: 5 }[group] || 8, dash: "solid" };
}

function lineTrace(name, line, style) {
  return { type: "scatter3d", mode: "lines", name, ...line, line: style, hoverinfo: "skip", showlegend: false };
}

const candidate = () => state.model - 1;
const groupName = group => group === "none" ? NO_GROUP[state.mode]
  : NAMES[group] || INDEX.classes[CLASS_GROUPS.indexOf(group)];
const kept = (ways, keep) => ways.filter(way => isKept(way, state.only, state.cls, candidate()) === keep);
const colorOf = way => lineOf(groupOf(way, state.mode, candidate())).color;

function areaTrace(ways) {                      // outlines in the colours of the lines, but all of one width: one trace for all
  const lines = ways.map(way => view.lines.get(way.k));
  return lineTrace("Runs mapped as areas", joined(lines),
    { ...AREA_LINE, color: ways.flatMap((way, i) => lines[i].x.map(() => colorOf(way))) });      // a colour per vertex
}

function chosenTraces() {                       // the chosen run in its own colour, on yellow, with a dark edge
  if (state.run === null) return [];
  const way = view.ways.get(state.run), outline = view.lines.get(state.run);
  const line = way.area ? joined([outline, view.paths.get(way.k)]) : outline;   // of an area also the way down it
  const own = way.area ? { ...AREA_LINE, color: colorOf(way) } : lineOf(groupOf(way, state.mode, candidate()));
  const width = Math.max(4, own.width);
  const styles = { "Chosen run: edge": { color: SCENE.ink, width: width + 10 },
    "Chosen run: mark": { color: SCENE.mark, width: width + 6 }, "Chosen run": { ...own, width } };
  return Object.entries(styles).map(([name, style], i) => lineTrace(name, raised(line, i + 1), style));
}

function scaleBar() {                           // on the south edge of the ground: a level line, and its length above it
  const [width] = groundSize(view), length = barLength(width), start = (width - length) / 2, south = view.step / 2;
  const height = markHeight(view, start, start + length, south) + LIFT_M;       // not laid on the ground: it must stay straight
  const line = { x: [start, start + length], y: [south, south], z: [height, height] };
  return { trace: lineTrace("Scale bar", line, BAR_LINE),
    text: { x: width / 2, y: south, z: height, text: length < 1000 ? `${length} m` : `${length / 1000} km` } };
}

function draw(camera) {                         // a promise that fails when plotly does
  const { fixed, ranges, lines } = view, runs = kept(view.runs, true), areas = kept(view.areas, true);
  const hidden = kept(view.all, false), bar = scaleBar();
  const own = way => [way.k, lines.get(way.k)], line = way => lines.get(way.k);
  view.sets = [runs, areas, hidden].map(ways => ways.map(own));         // what can be picked: a line comes before an outline
  const groups = GROUPS[state.mode].map(group => [group, runs.filter(run => groupOf(run, state.mode, candidate()) === group)])
    .filter(([, members]) => members.length);
  const traces = [fixed.ground, ...(areas.length ? [areaTrace(areas)] : []), ...(view.lifts.length ? [fixed.lifts] : []),
    ...(hidden.length ? [lineTrace("Filtered out", joined(hidden.map(line)), FAINT_LINE)] : []),
    ...groups.map(([group, members]) => lineTrace(groupName(group), joined(members.map(line)), lineOf(group))),
    ...chosenTraces(), bar.trace];              // never more than 14
  const axis = range => ({ visible: false, showspikes: false, range });
  const label = (place, size) => ({ showarrow: false, yshift: 14, font: { color: SCENE.ink, size }, ...place });
  const [width, north] = groundSize(view), middle = width / 2;
  return Plotly.react(plotBox, traces, {
    margin: { l: 0, r: 0, t: 0, b: 0 }, paper_bgcolor: SCENE.sky, showlegend: false, hovermode: false,
    uirevision: `${view.key} ${moves}`,         // while it stays the same, plotly keeps the reader's camera; else it takes ours
    scene: { bgcolor: SCENE.sky, dragmode: "turntable", hovermode: false, camera,
      xaxis: axis(ranges.x), yaxis: axis(ranges.y), zaxis: axis(ranges.z),
      aspectmode: "manual", aspectratio: aspect(ranges, state.x),
      annotations: [label({ x: middle, y: north, z: markHeight(view, middle, middle, north), text: "N" }, 18),
        label(bar.text, 13)] }
  }, { responsive: true, displayModeBar: false }).then(() => {
    if (!sceneNow()) throw new Error("this browser shows no 3D pictures (WebGL is missing or switched off)"); });
}

function fillLegend() {                         // under the view, on the colour of the ground
  const shown = kept(view.all, true), hidden = kept(view.all, false), outlines = kept(view.areas, true);
  const items = [], counts = legendCounts(shown, state.mode, candidate());
  const add = (style, sign, name, count) => {
    const item = make("span", "", "item"), swatch = make("span", "", "swatch");
    const dash = { dash: "dashed", dot: "dotted" }[style.dash] || "solid";
    swatch.style.borderTop = `${Math.max(2, style.width)}px ${dash} ${style.color}`;
    item.append(swatch, make("span", sign, "sign"), make("span", name), make("span", count, "count"));
    items.push(item); };
  for (const group of GROUPS[state.mode]) {
    const sign = SIGNS[group] || COLORS.signs[CLASS_GROUPS.indexOf(group)] || "";
    add(lineOf(group), sign, groupName(group), countWords(counts[group])); }
  if (hidden.length) add(FAINT_LINE, "", "Filtered out", countWords(evidenceCounts(hidden)));
  if (view.lifts.length) add(LIFT_LINE, "", "Lifts", thousands(view.lifts.length));
  if (outlines.length)
    add(AREA_LINE, "", "Outlines: runs mapped only as areas, in the colours above", thousands(outlines.length));
  const title = INDEX.models[candidate()].title;
  const at = placeOf() ? ` at ${placeName()}` : "";
  const heading = { diff: `${title}${at} beside ${at ? "its rating here" : "the official rating"}`, official: "Official rating",
    model: `Rating by ${title}${at}` };
  byId("legend").replaceChildren(make("strong", heading[state.mode]), ...items);
}

function fill() {                               // sets every control to what is shown
  if (!state) return;
  const chosen = view.items.find(item => item.key === state.run);
  resortBox.set(view.entry.label); runBox.set(chosen ? chosen.label : ""); asBox.set(placeName() || "");
  for (const [id, text] of Object.entries(THERE_WORDS)) byId(id).textContent = placeOf() ? text : OWN_WORDS[id];
  INDEX.models.forEach((model, i) => { byId("model").children[i].disabled = Boolean(placeOf()) && !model.movable; });
  byId("as-note").hidden = !placeOf(); byId("as-note").textContent = placeOf() ? placeText(placeOf()) : "";
  byId("mode").value = state.mode; byId("model").value = String(state.model); byId("only").checked = Boolean(state.only);
  byId("official-class").value = state.cls === null ? "" : String(state.cls); byId("exaggeration").value = String(state.x);
  byId("exaggeration-note").textContent = exaggerationNote(state.x);
  byId("ground-note").textContent = `Ground drawn every ${Math.round(view.step * 10) / 10} m; `
    + "shorter steep pitches are smoothed. The height profile of a chosen run shows where it is steep.";
  fillLegend(); fillPanel(); fillNotes(); fillTiles(); fillList();
}

const tooFew = other => rules.groups[other.group].n + 1 < rules.min_runs;       // with the run that is rated there

function placeText(other) {                     // what it means that the runs are rated as if at another resort
  const { n } = rules.groups[other.group], start = `Every run with a prediction is rated as if it lay at ${other.label}`;
  const end = "The same finished model rates them as while the field is empty. Clear the field to go back.";
  if (other.group === view.entry.group) return `${start}. The models compare the runs of both resorts with the same runs, so `
    + `none is rated differently there than here. ${end}`;
  return `${start} (${other.others.length ? "with its neighbours: " : ""}${howMany(n)} and run areas). Only what it is compared `
    + "with changes, not the run and not how strict that resort is. " + (tooFew(other)
      ? "There are too few runs there to compare with; the model then rates without a comparison. " : "") + end;
}

// ---------- the panel of the chosen run

function fillPanel() {
  const run = state.run === null ? null : view.ways.get(state.run);
  const parts = !run ? [make("h2", "No run is chosen"), make("p", `${HINT} ${keysText()}`, "small")]
    : [make("h2", run.n || "Unnamed run"), linkLine(run), kindLine(run),
      ...(run.area ? [make("p", areaNote(run), "small")] : []), ...ratings(run), ...looks(run)];
  byId("panel-run").replaceChildren(...parts);
  byId("panel-warnings").replaceChildren(...(run ? warningTexts(run, INDEX.warnings) : [])
    .map(text => make("p", `\u26A0 ${text}`, "warn")));
  fillProfile();
}

function linkLine(run) {
  const { own, pieces } = linksOf(run), line = make("p", "", "small links");
  const link = ({ text, href }) => Object.assign(make("a", text), { href, target: "_blank", rel: "noopener" });
  line.append(...own.map(link), ...(pieces.length ? [make("span", "joined from"), ...pieces.map(link)] : []));
  return line;
}

function kindLine(run) {
  const line = make("p", "", "kind");
  line.append(make("span", run.here ? "As if at another resort" : INDEX.kinds[run.kind].badge, "badge"));
  line.append(make("span", ` ${kindText(run, INDEX.kinds, INDEX.drops)}`));
  return line;
}

function ratings(run) {                         // the verdict, and what each candidate says; on the colour of the ground, where
  const parts = [], there = placeName();        // every class colour is clear in both themes
  const said = verdict(run, INDEX.classes, candidate(), there, INDEX.models[candidate()].title);
  if (said) parts.push(make("p", said, "verdict"));
  if (!run.c) return parts;
  const box = make("div", "", "lit");
  INDEX.models.forEach((model, i) => {
    if (run.c[i] === null) return;              // it can't rate a run at another resort
    const bar = make("div", "", "odds"), numbers = make("div", "", "numbers");
    const name = make("div", `${model.title}${run.here ? ` at ${there}` : ""}: `);
    name.append(make("strong", capital(INDEX.classes[run.c[i]])),
      make("span", run.here ? `. Here: ${capital(INDEX.classes[run.here.c[i]])}` : ""),
      make("span", i === candidate() ? " (shown in the view)" : ""));
    run.p[i].forEach((share, level) => {
      const part = make("span", "", level === run.y ? "official" : ""), chip = make("span", "", "chip"), item = make("span");
      part.style.flexGrow = String(share); part.style.background = chip.style.background = COLORS.classes[level];
      item.append(chip, make("span", `${INDEX.classes[level]} ${percent(share)}`));
      bar.append(part); numbers.append(item); });
    box.append(name, bar, numbers); });
  if (run.y !== null) box.append(make("div", "Outlined: the official rating.", "outlined"));
  const trust = trustText(INDEX.trust, candidate(), run, there);
  return [...parts, box, make("p", betweenModels(run, INDEX.classes)), ...(trust ? [make("p", trust)] : [])];
}

function looks(run) {                           // the figures, each beside what is usual for the runs of every class
  const table = make("table", "", "figures"), rows = figureRows(run, INDEX.figures, INDEX.ranges[mappedAs(run)])
    .filter(({ column }) => !run.here || !RANKS[column]);       // of a moved run the ranks are in the second table
  table.append(tableRow(["Figure", "This run", "Usual"], "th"), ...rows.map(({ label, value, strip, usual }) =>
    tableRow([label, value, strip ? stripOf(strip, usual) : ""])));
  return [make("h3", "What this run looks like"), table, make("p", "Usual: the middle 80% of the development runs of each class "
    + `that are mapped ${run.area ? "only as areas" : "as lines"}, from top to bottom ${INDEX.classes.join(", ")}. The upright `
    + "line is this run.", "small"), ...(run.here ? changes(run) : [])];
}

function changes(run) {                         // of a moved run: what the models compare it with, here and there
  const table = make("table", "", "changes");
  table.append(tableRow(["Compared with other runs", "Here", "There"], "th"),
    ...changeRows(run, INDEX.group_figures).map(({ label, here, there }) => tableRow([label, here, there])));
  return [make("h3", "What changes"), table];
}

function stripOf({ at, bars }, usual) {
  const strip = make("div", "", "strip"), mark = make("span", "", "mark");
  const text = INDEX.classes.map((name, level) => `${name}: ${usual[level]}`).join("; ");
  strip.title = text; strip.setAttribute("role", "img"); strip.setAttribute("aria-label", `Usual for ${text}`);
  bars.forEach((bar, level) => {
    if (!bar) return;
    const part = make("span");
    Object.assign(part.style, { left: `${bar.from}%`, width: `${bar.to - bar.from}%`, top: `${4 + 5 * level}px`,
      background: COLORS.classes[level] });
    strip.append(part); });
  mark.style.left = `${at}%`;
  strip.append(mark);
  return strip;
}

// Drawn again when the theme changes, as its colours are those of the theme, and when the window has a new size. Plotly gets
// both sides of the picture from here: when it fits a picture into its place by itself, it forgets the height.
async function fillProfile() {
  const run = state.run === null ? null : view.ways.get(state.run), profile = run ? profileOf(run) : [];
  const size = profileSize(profile), box = byId("profile"), { height, margin } = PROFILE;
  byId("profile-part").hidden = !size.length;
  if (!size.length) return;
  const metres = bandLengths(profile), colors = COLORS.bands[isDark() ? "dark" : "light"];
  const room = Math.max(1, 0.06 * (size.high - size.low)), gap = 0.03 * size.length, floor = size.low - room;
  const { areas, line, end, ticks } = profileShapes(profile, gap, floor), high = size.high + room;
  const across = box.clientWidth || PROFILE.width, width = across - margin.l - margin.r, plot = height - margin.t - margin.b;
  const ratio = profileRatio({ length: end, low: floor, high }, width, plot);
  byId("profile-note").textContent = (run.area ? "Of one way down the area, from its highest to its lowest part. " : "")
    + `Downhill to the right. ${scaleText(ratio)} `
    + "The 3D view smooths short steep pitches; the profile shows where the run is steep. The table below is measured on the "
    + "simplified line of this picture. The shares in the table above are measured on every height sample and are what the "
    + "models use; the two can differ by several points.";
  byId("profile-bands").replaceChildren(tableRow(["Steepness of the line as drawn", "Length", "Share"], "th"),
    ...metres.map((own, band) => {
      const name = make("span"), chip = make("span", "", "chip");
      chip.style.background = colors[band] || `repeating-linear-gradient(-45deg, ${CLIMB} 0 2px, transparent 2px 4px)`;
      name.append(chip, make("span", BANDS[band]));
      const share = Math.round(1e6 * own / size.length) / 1000;         // a sum can miss the whole length by a rounding error
      return tableRow([name, `${thousands(own)} m`, percent(share)]); }));
  const css = getComputedStyle(document.documentElement), color = name => css.getPropertyValue(name).trim();
  const axis = more => ({ fixedrange: true, constrain: "domain", zeroline: false, gridcolor: color("--grid"), ...more });
  const stripes = { shape: "/", fgcolor: CLIMB, bgcolor: "rgba(0,0,0,0)", size: 5, solidity: 0.45 };
  const traces = areas.map(({ band, x, y }) => ({ type: "scatter", mode: "lines", x, y, fill: "toself", hoverinfo: "skip",
    line: { width: 0 }, ...(band < 0 ? { fillcolor: CLIMB, fillpattern: stripes } : { fillcolor: colors[band] }) }));
  const about = (step, i) => step ? `${thousands(line.y[i])} m high<br>${steepText(step.degrees)}` : "";
  traces.push({ type: "scatter", mode: "lines", x: line.x, y: line.y, line: { color: color("--ink"), width: 2 },
    hoverinfo: "text", text: line.steps.map(about) });
  try {
    await Plotly.react(box, traces, { margin, showlegend: false, hovermode: "x", paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)", font: { size: 12, color: color("--ink-2") },
      width: across, height: margin.t + margin.b + Math.min(plot, Math.max(40, Math.round((high - floor) * ratio * width / end))),
      hoverlabel: { bgcolor: color("--surface"), bordercolor: color("--axis"), font: { color: color("--ink") } },
      xaxis: axis({ range: [0, end], tickvals: ticks.at, ticktext: ticks.text, showgrid: false, constraintoward: "left" }),
      yaxis: axis({ range: [floor, high], nticks: 4, ticksuffix: " m", tickformat: ",.0f", scaleanchor: "x", scaleratio: ratio,
        constraintoward: "bottom" })            // one scale for both: a narrower window shrinks the picture, not its slopes
    }, { displayModeBar: false });
  } catch (error) { byId("profile-note").textContent = `The profile could not be drawn: ${error.message}`; }
}

// ---------- the resort: what to know about it, how often the model gives the official rating, and where it does not

function fillNotes() {
  const other = placeOf(), list = make("ul", "", "small");
  const notes = notesOf(view.entry, view.all, INDEX.figures, other, other !== null && tooFew(other));
  list.append(...notes.filter(note => !note.banner).map(note => make("li", note.text)));
  byId("note").replaceChildren(...notes.filter(note => note.banner).map(note => {
    const banner = make("div", "", "banner");
    banner.setAttribute("role", "note"); banner.append(make("p", note.text));
    return banner; }), list);
}

function fillTiles() {                          // of the chosen model and one kind of evidence
  const m = candidate(), own = counts(view.all, m, evidence), average = averageDifference(view.all, m, evidence);
  const tests = INDEX.quick ? "Test runs (pretend)" : "Test runs";
  const usual = { dev: "Development runs mapped as lines", test: `${tests} mapped as lines`,
    dev_area: "Development runs mapped only as areas", test_area: `${tests} mapped only as areas` };
  const moved = { moved: "Runs mapped as lines", moved_area: "Runs mapped only as areas" }, names = placeOf() ? moved : usual;
  byId("evidence").replaceChildren(...Object.entries(names).map(([which, name]) => {
    const { n } = counts(view.all, m, which);
    return option(which, `${name}: ${thousands(n)}`, !n); }));
  byId("evidence").value = evidence;
  byId("learned-note").hidden = !["dev", "dev_area"].includes(evidence);
  byId("tiles-title").textContent = `${INDEX.models[m].title}` + (placeOf()
    ? `: the runs of ${view.entry.label} as if at ${placeName()}. Counted: ` : ` at ${view.entry.label}, counted here: `)
    + `${names[evidence].toLowerCase()}.`;
  const tiles = Object.entries(TILES).map(([part, name]) => [name, shareText(own[part], own.n)]);
  byId("tiles").replaceChildren(...(own.n ? [...tiles, ["Average difference", `${signed(average)} classes`]] : [])
    .map(([name, text]) => {
      const tile = make("div", "", "tile");
      tile.append(make("div", name, "small"), make("strong", text));
      return tile; }));
  byId("judgement").textContent = !placeOf() ? judgement(own.n, average)          // there nobody rated them, so no judgement
    : own.n ? "" : "No run here has a prediction, so none can be rated there.";
  const [here, there] = placeOf() ? ["Rating here", "There"] : ["Official rating", "Model"];
  byId("cross").replaceChildren(tableRow([here, ...INDEX.classes.map(name => `${there}: ${name}`)], "th"),
    ...crossTable(view.all, m, evidence).map((row, level) => tableRow([INDEX.classes[level], ...row.map(thousands)])));
}

function fillList() {                           // its rows stay when only the choice changes, so that the focus stays as well
  const m = candidate(), what = [view.key, m, evidence, sorting, state.as].join(" ");
  if (listed.what !== what) {
    const rows = sorted(listRows(view.all, m, evidence, INDEX.figures), sorting);
    const steepest = INDEX.figures.find(figure => figure.column === "p90_grade_pct");
    listed = { what, keys: rows.map(row => row.key), tags: new Map(rows.map(row => {
      const tag = tableRow([row.name || "Unnamed", INDEX.classes[row.official], INDEX.classes[row.model], byWords(row.by),
        percent(row.given), figureText(row.steepest, steepest)]), choose = () => show({ ...wanted, run: row.key }, "close");
      tag.tabIndex = 0;
      tag.addEventListener("click", choose);
      tag.addEventListener("keydown", event => { if (event.key === "Enter") choose(); });
      return [row.key, tag]; })) };
    byId("list").replaceChildren(...listed.tags.values());
    byId("list-note").textContent = !rows.length ? "There is none."
      : `${howMany(rows.length)}. Click one to go there. ${keysText()}`;
    for (const head of byId("list-head").children) {
      const { column } = head.dataset;
      head.setAttribute("aria-sort", !sorting || column !== sorting[0] ? "none" : sorting[1] > 0 ? "ascending" : "descending");
      head.children[0].textContent = placeOf() && THERE_COLUMNS[column] || COLUMNS[column][0]; }
  }
  for (const [key, tag] of listed.tags) {
    const chosen = key === state.run, box = byId("list-box");
    tag.setAttribute("aria-current", String(chosen));
    if (!chosen) continue;                      // scrolls the list only, never the page: the reader looks at the view
    if (tag.offsetTop < box.scrollTop + 40) box.scrollTop = tag.offsetTop - 40;         // 40: the heading, which stays on top
    else if (tag.offsetTop + tag.offsetHeight > box.scrollTop + box.clientHeight)
      box.scrollTop = tag.offsetTop + tag.offsetHeight - box.clientHeight;
  }
}

function listHead() {                           // a click sorts, a second one the other way round, a third one not at all
  byId("list-head").replaceChildren(...Object.entries(COLUMNS).map(([column, [name, way]]) => {
    const head = make("th"), button = make("button", name);
    button.type = "button"; head.dataset.column = column;
    button.addEventListener("click", () => {
      const now = sorting && sorting[0] === column ? sorting[1] : 0;
      sorting = !now ? [column, way] : now === way ? [column, -way] : null;
      if (state) fillList(); });
    head.append(button);
    return head; }));
}

function pressed(event) {                       // n, p and Esc, unless someone is typing or a file is on its way
  const typing = event.target.tagName === "INPUT" && event.target.type !== "checkbox";
  const loading = !state || wanted.resort !== state.resort || wanted.as !== state.as;
  if (typing || event.ctrlKey || event.metaKey || event.altKey || loading) return;
  if (event.key === "Escape" && state.run !== null) show({ ...wanted, run: null });
  const by = { n: 1, p: -1 }[event.key], key = by ? stepped(listed.keys, state.run, by) : null;
  if (key !== null && key !== state.run) show({ ...wanted, run: key }, "close", true);
}

// ---------- the camera, through plotly's own scene: a private field, so the page brings its version of plotly along

function sceneNow() {
  const layout = plotBox._fullLayout, scene = layout && layout.scene && layout.scene._scene;
  return scene && scene.glplot ? scene : null;
}

const cameraNow = () => sceneNow() ? sceneNow().getCamera() : home();

function cameraFor(now, next, asked, aim) {     // returns `now` itself when the camera stays
  if (aim === "whole") return home();
  const stays = next === view;
  let camera = stays ? now : home();
  if (stays && asked.x !== state.x)             // what is in the middle stays there when the heights change
    camera = moved(camera, centreOn(pointAt(camera.center, next.ranges, state.x), next.ranges, asked.x));
  if (asked.run === null || (stays && asked.run === state.run && !aim)) return camera;
  const line = next.lines.get(asked.run);
  return aim === "shift" ? moved(camera, centreOn(lineBox(line).middle, next.ranges, asked.x))
    : closeUp(camera, line, next.ranges, asked.x);
}

// ---------- one way for every change: the boxes, the controls, a click and the address

// aim: "shift" (a click: the view only moves sideways), "close" (go up to the run, even if it is the chosen one already),
// "whole", or nothing: go up to the run if it is another one. sameStep: Back passes over it, even if the run is another one.
// Screen and address stay as they are until the file is there.
async function show(asked, aim = "", sameStep = false) {
  const mine = ++ticket, problems = [], remarks = [];           // both are said; a problem is a mistake in what was asked for
  const first = asked;
  let entry = holders.get(asked.run);
  if (asked.run !== null && !entry) problems.push(`No resort holds the run ${asked.run}.`);
  if (!entry) asked = { ...asked, run: null };
  entry = entry || holders.get(asked.resort);
  if (!entry && asked.resort !== null && !problems.length) problems.push(`There is no resort ${asked.resort}.`);
  entry = entry || (view ? view.entry : openingResort(INDEX.resorts));
  let model = asked.model ?? INDEX.models.findIndex(own => own.recommended) + 1, other = null;
  if (asked.as !== null) {
    const { found, problem, remark } = otherResort(asked.as, entry);
    other = found;
    if (problem) problems.push(problem);
    if (remark) remarks.push(remark);
  }
  if (other && !INDEX.models[model - 1].movable) {
    const next = INDEX.models.findIndex(own => own.movable) + 1;
    remarks.push(`${INDEX.models[model - 1].title} can't rate runs at another resort, `
      + `so ${INDEX.models[next - 1].title} is shown.`);
    model = next;
  }
  asked = wanted = { ...asked, resort: entry.key, model, as: other && other.key };
  let next = view;
  if (!view || view.entry !== entry || (other && !rules)) {
    say(view && view.entry === entry ? "Loading what other resorts are like ..." : `Loading ${entry.label} ...`);
    try {
      const [file] = await Promise.all([view && view.entry === entry ? null : loadFile(entry.key), other && loadRules()]);
      if (mine !== ticket) return;
      if (file) next = prepare(entry, file);
    } catch (error) {
      if (mine !== ticket) return;
      if (!state && other) await show({ ...first, as: null }, aim, sameStep);           // the resort alone may still be there
      else { wanted = state || wanted; fill(); }
      if (ticket <= mine + 1) say(error.message, true);
      return;
    }
  }
  const now = cameraNow(), camera = cameraFor(now, next, asked, aim);
  if (camera !== now) moves += 1;
  const another = !state || ["resort", "run", "as"].some(name => state[name] !== asked[name]);
  const others = next !== view || next.as !== asked.as;         // other runs, or runs that are compared with something else
  place(next, other);
  if (others) evidence = Object.keys(EVIDENCE).find(which => next.all.some(run => run.evidence === which))
    || (other ? "moved" : "test");
  view = next; state = asked;
  saveAddress(another && !sameStep);
  fill();
  tip.hidden = true;
  try { await draw(camera); } catch (error) {
    if (mine === ticket) say(`The 3D view could not be drawn: ${error.message}`, true);
    return;
  }
  const note = [...problems, ...remarks].join(" ");
  if (mine === ticket) say(note || (state.run === null ? HINT : `${aboutWay(state.run).join(". ")}.`), problems.length > 0);
}

function otherResort(key, entry) {              // the resort to rate the runs at, or why there is none; entry: the one shown
  const found = holders.get(key);
  if (!found) return { found: null, problem: `There is no resort ${key}.` };
  if (found === entry) return { found: null, remark: "This is the resort itself, so nothing is compared." };
  if (!canMove) return { found: null, problem: "None of these models can rate runs at another resort." };
  return found.comparable ? { found } : { found: null,
    problem: `All runs of ${found.label} were left out of the modeling, so there is nothing to compare with.` };
}

const aboutWay = key =>
  aboutRun(view.ways.get(key), INDEX.classes, candidate(), INDEX.models[candidate()].title, placeName());

function saveAddress(another) {                 // another resort, run or place is a new step for Back; everything else is not
  const address = writeHash(state);
  try { if (address !== location.hash) history[another ? "pushState" : "replaceState"](null, "", address); } catch (error) {}
  handled = location.hash;                      // a browser may refuse too many steps; then the address stays behind
}

function readAddress() {                        // Back, Forward and a new address; browsers tell of them in one way or in two
  if (location.hash === handled) return;
  handled = location.hash;
  show(readHash(location.hash), "", true);
}

// ---------- a text field with a list of its own. items(): what the list holds; meant(text): the key that Enter chooses, or null;
// emptied(): what to do when the reader takes the text out

function combobox(name, items, meant, choose, emptied = () => {}) {
  const input = byId(name), list = byId(`${name}-list`);
  let found = [], tags = [], active = -1, label = "", fresh = false;    // active: the option the arrow keys are on
  const point = to => {
    if (tags[active]) tags[active].setAttribute("aria-selected", "false");
    active = to;
    if (!tags[active]) return input.removeAttribute("aria-activedescendant");
    tags[active].setAttribute("aria-selected", "true");
    tags[active].scrollIntoView({ block: "nearest" });
    input.setAttribute("aria-activedescendant", tags[active].id); };
  const fold = () => { point(-1); list.hidden = true; input.setAttribute("aria-expanded", "false"); };
  const unfold = text => {
    point(-1);
    found = matches(text, items());
    tags = found.map((item, i) => {
      const tag = make("li", item.label);
      tag.id = `${name}-${i}`; tag.setAttribute("role", "option"); tag.setAttribute("aria-selected", "false");
      tag.addEventListener("click", () => take(item.key, item.label));
      return tag; });
    list.replaceChildren(...(tags.length ? tags : [make("li", "Nothing matches", "small")]));
    list.scrollTop = 0; list.hidden = false; input.setAttribute("aria-expanded", "true"); };
  const take = (key, text) => { label = text; input.value = text; fold(); choose(key); };
  const leave = () => { fold(); input.value = label; };
  input.addEventListener("focus", () => { fresh = true; input.select(); unfold(""); });
  input.addEventListener("click", () => {       // a second click may set the cursor; the one that gave the focus must not
    if (list.hidden) { fresh = true; unfold(""); }
    if (fresh) input.select();
    fresh = false; });
  input.addEventListener("input", () => { fresh = false; unfold(input.value); if (!input.value.trim()) emptied(); });
  input.addEventListener("blur", leave);
  input.addEventListener("keydown", event => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key], count = found.length;
    if (step) {
      event.preventDefault();
      if (list.hidden) unfold("");
      else if (count) point(active < 0 ? (step > 0 ? 0 : count - 1) : (active + step + count) % count);
    } else if (event.key === "Escape") leave();
    else if (event.key === "Enter") {
      event.preventDefault();
      const chosen = list.hidden ? null : found[active], key = chosen ? chosen.key : meant(input.value);
      if (key) take(key, chosen ? chosen.label : input.value); else unfold(input.value);
    } });
  list.addEventListener("mousedown", event => event.preventDefault());         // the field keeps the focus, so the list stays
  return { set(text) {                          // what the field says while nobody types in it
    label = text;
    if (!list.hidden) return;
    input.value = text;
    if (document.activeElement === input) input.select(); } };           // so that typing goes on with the next search
}

const resorts = INDEX ? resortOrder(INDEX.resorts) : [];
const comparable = resorts.filter(entry => entry.comparable);           // with runs that others can be compared with
const canMove = INDEX ? INDEX.models.some(model => model.movable) : false;      // whether a model can rate runs elsewhere
const keyOf = item => item ? item.key : null;
const runItems = () => view ? view.items : [];
const resortBox = combobox("resort", () => resorts, text => keyOf(meantItem(text, resorts)),
  key => show({ ...wanted, resort: key, run: null }));
const asBox = combobox("as", () => comparable, text => keyOf(meantItem(text, comparable)),
  key => show({ ...wanted, as: key }), () => { if (wanted && wanted.as !== null) show({ ...wanted, as: null }); });
const runBox = combobox("run", runItems, text => runMeant(text, runItems(), holders), key => {
  plotBox.focus({ preventScroll: true });       // in the field, n and p would be letters
  show({ ...wanted, run: key }, "close"); },
  () => { if (wanted && wanted.run !== null) show({ ...wanted, run: null }); });

// ---------- the pointer. Plotly's own events are not used: the ground takes many of them.

function wayAt(x, y) {
  const scene = sceneNow();
  if (!view || !view.sets || !scene || !scene.glplot.cameraParams.view) return null;
  return nearestLine(view.sets, view, screenMatrix(scene.glplot.cameraParams, scene.dataScale),
    plotBox.querySelector("canvas").getBoundingClientRect(), pointAt(scene.getCamera().eye, view.ranges, state.x), x, y);
}

function showTip(event) {
  const key = event.buttons ? null : wayAt(event.clientX, event.clientY), box = plotBox.getBoundingClientRect();
  tip.hidden = key === null;
  plotBox.style.cursor = key === null ? "" : "pointer";
  if (key === null) return;
  const x = event.clientX - box.left, y = event.clientY - box.top, right = x > box.width / 2;
  tip.replaceChildren(...aboutWay(key).map(text => make("div", text)));
  tip.style.left = `${x + (right ? -14 : 14)}px`; tip.style.top = `${y + 14}px`;
  tip.style.transform = right ? "translateX(-100%)" : "none";           // so that it is not cut off at the edge
}

function watchPointer() {
  let down = null, waiting = null;              // where the button went down; the last move that is not dealt with yet
  let zooms = false;                            // whether the wheel is the view's: from a click into it until the pointer leaves
  plotBox.addEventListener("mousedown", event => { down = event.button === 0 ? [event.clientX, event.clientY] : null; }, true);
  window.addEventListener("mouseup", event => {
    const still = down && Math.hypot(event.clientX - down[0], event.clientY - down[1]) < 4;      // otherwise the view was turned
    down = null;
    if (!still) return;
    zooms = plotBox.contains(event.target);
    if (!view) return;
    const key = wayAt(event.clientX, event.clientY);            // null on the ground: that click only gives the view the wheel
    if (key !== null && key !== wanted.run) show({ ...wanted, run: key }, "shift"); }, true);
  plotBox.addEventListener("mousemove", event => {      // at most once per picture of the screen
    const first = !waiting;
    waiting = event;
    if (first) requestAnimationFrame(() => { const last = waiting; waiting = null; if (last) showTip(last); }); }, true);
  plotBox.addEventListener("mouseleave", () => { waiting = null; tip.hidden = true; zooms = false; });
  plotBox.addEventListener("wheel", event => { if (!zooms) event.stopPropagation(); }, { capture: true, passive: true });
                                                // plotly listens further down; without it the browser scrolls the page as usual
}

// ---------- the start

function start() {
  for (const entry of INDEX.resorts) for (const key of entry.runs.split(" ")) holders.set(key, entry);
  byId("model").replaceChildren(...INDEX.models.map((model, i) =>
    option(String(i + 1), model.title + (model.recommended ? ", recommended" : ""))));
  byId("official-class").replaceChildren(option("", "all"), ...INDEX.classes.map((name, i) => option(String(i), name)));
  const day = time => (time || "unknown date").slice(0, 10);
  byId("credits").replaceChildren(
    ...INDEX.credits.map(text => make("div", text)),
    make("div", `Built on ${day(INDEX.built)} from the map of ${day(INDEX.snapshot)}.`
      + (INDEX.part ? ` This page holds only ${INDEX.resorts.length} chosen resorts.` : "")));
  const onChange = (name, part) => byId(name).addEventListener("change", () => show({ ...wanted, ...part(byId(name)) }));
  onChange("mode", box => ({ mode: box.value }));
  onChange("model", box => ({ model: Number(box.value) }));
  onChange("only", box => ({ only: box.checked ? 1 : 0 }));
  onChange("official-class", box => ({ cls: box.value === "" ? null : Number(box.value) }));
  onChange("exaggeration", box => ({ x: Number(box.value) }));
  byId("reset").addEventListener("click", () => show({ ...wanted, run: null }, "whole"));
  byId("evidence").addEventListener("change", () => { evidence = byId("evidence").value; fillTiles(); fillList(); });
  listHead();
  for (const id of Object.keys(THERE_WORDS)) OWN_WORDS[id] = byId(id).textContent;
  byId("as").disabled = !canMove;
  if (!canMove) byId("as").placeholder = "not possible with these models";
  watchPointer();
  window.addEventListener("keydown", pressed);
  const drawProfile = () => { if (state) fillProfile(); };
  document.addEventListener("themechange", drawProfile);
  let resized = null;
  window.addEventListener("resize", () => { clearTimeout(resized); resized = setTimeout(drawProfile, STILL_MS); });
  window.addEventListener("popstate", readAddress);
  window.addEventListener("hashchange", readAddress);
  show(readHash(location.hash), "", true);
}

if (INDEX) start();
else say(`${FOLDER}/index.js could not be loaded. The folder ${FOLDER} must lie beside this page.`, true);
"""         # everything that touches the page or plotly; needs COLORS, SCENE and FOLDER, and LOGIC_JS before it

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D resorts</title>
<style>
{{ css }}
main { max-width: 1640px; margin: 0 auto; padding: 20px 24px 60px; }
.banner { margin: 12px 0 0; }
.controls { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: end; margin: 16px 0 8px; }
.field { position: relative; display: flex; flex-direction: column; gap: 3px; font-size: 13px; color: var(--ink-2); }
.field input, .field select, .controls button { font: inherit; font-size: 14px; color: var(--ink); background: var(--surface);
  border: 1px solid var(--axis); border-radius: 6px; padding: 6px 10px; height: 34px; }
.field input { width: 330px; max-width: 86vw; }
.controls button { cursor: pointer; }
.tick { display: flex; gap: 6px; align-items: center; height: 34px; font-size: 14px; }
.field ul { position: absolute; top: 100%; left: 0; z-index: 20; min-width: 100%; width: max-content; max-width: min(560px, 90vw);
  max-height: 330px; overflow-y: auto; margin: 2px 0 0; padding: 4px 0; list-style: none; font-size: 14px; color: var(--ink);
  background: var(--surface); border: 1px solid var(--axis); border-radius: 6px; box-shadow: 0 6px 20px rgba(0, 0, 0, .25); }
.field li { padding: 5px 12px; cursor: pointer; }
.field li:hover { background: var(--page); }
.field li[aria-selected="true"] { background: var(--ink); color: var(--surface); }
#message { min-height: 1.5em; margin: 0 0 8px; }
.problem { color: var(--critical); font-weight: 600; }
.view { position: relative; height: clamp(420px, 68vh, 900px); background: {{ scene.sky }}; border-radius: 8px 8px 0 0; }
#plot { width: 100%; height: 100%; overflow: hidden; border-radius: inherit; }
#plot:focus-visible { outline: 3px solid {{ scene.lit }}; outline-offset: 3px; box-shadow: 0 0 0 3px {{ scene.ink }}; }
#exaggeration-note, #tip { position: absolute; z-index: 5; padding: 4px 9px; border-radius: 6px; font-size: 13px;
  pointer-events: none; }
#exaggeration-note { top: 10px; left: 10px; color: {{ scene.ink }}; background: {{ scene.lit }}; }
#tip { color: var(--ink); background: var(--surface); border: 1px solid var(--axis); max-width: 320px; }
#tip div:first-child { font-weight: 600; }
#legend { display: flex; flex-wrap: wrap; gap: 6px 22px; align-items: center; padding: 10px 14px; font-size: 13px;
  color: {{ scene.ink }}; background: {{ scene.lit }}; border-radius: 0 0 8px 8px; }
.item { display: inline-flex; gap: 6px; align-items: center; }
.swatch { flex: none; width: 26px; }
.count { color: {{ scene.area }}; }
.count::before { content: "("; }
.count::after { content: ")"; }
.under { margin: 10px 0 0; }
.columns { display: grid; grid-template: "stage panel" auto "resort panel" 1fr / minmax(0, 1fr) 420px; gap: 16px; }
.stage { grid-area: stage; }
#panel { grid-area: panel; align-self: start; min-width: 0; margin: 0; }
.resort { grid-area: resort; min-width: 0; }
@media (max-width: 1100px) { .columns { grid-template: "stage" "panel" "resort" / minmax(0, 1fr); } }
#panel h2 { overflow-wrap: anywhere; }
#panel h3 { margin: 18px 0 6px; }
.links { display: flex; flex-wrap: wrap; gap: 0 10px; margin: 4px 0 10px; }
.kind .badge { margin-left: 0; }
.verdict { font-weight: 600; }
.lit { margin: 0 0 10px; padding: 10px 12px; border-radius: 6px; font-size: 13px; color: {{ scene.ink }};
  background: {{ scene.lit }}; }
.odds { display: flex; gap: 2px; height: 14px; margin: 6px 0 5px; }
.odds span { flex: 0 1 0; }
.odds .official { min-width: 4px; margin: 0 3px; outline: 2px solid {{ scene.ink }}; outline-offset: 1px; }
.numbers { display: flex; flex-wrap: wrap; gap: 0 12px; margin: 0 0 12px; font-size: 12px; font-variant-numeric: tabular-nums; }
.numbers .chip { margin-right: 5px; }
.outlined { font-size: 12px; }
#panel th, #panel td { padding: 4px 6px 4px 0; }
#panel th { position: static; }
.figures td:nth-child(2) { white-space: nowrap; font-variant-numeric: tabular-nums; }
.changes td:nth-child(n + 2) { white-space: nowrap; font-variant-numeric: tabular-nums; }
.strip { position: relative; width: 110px; height: 26px; background: {{ scene.lit }}; border-radius: 3px; overflow: hidden; }
.strip span { position: absolute; height: 3px; min-width: 2px; }
.strip .mark { top: 0; width: 2px; height: 100%; margin-left: -1px; background: {{ scene.ink }}; }
.warn { margin: 10px 0 0; }
#note { margin: 0 0 16px; }
#note ul { margin: 0; padding-left: 18px; }
.resort h2 { margin: 0 0 6px; }
.resort .field { display: inline-flex; margin: 0 0 8px; }
#tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; margin: 0 0 10px; }
.tile { padding: 8px 12px; border: 1px solid var(--border); border-radius: 6px; background: var(--page); }
#judgement:empty { display: none; }
#judgement { font-weight: 600; }
summary { cursor: pointer; margin: 0 0 8px; }
.scroll { position: relative; max-height: 440px; overflow: auto; }
#list-head button { padding: 0; border: 0; background: none; font-weight: 500; text-align: left; cursor: pointer; }
#list-head [aria-sort="ascending"] button::after { content: " \\25B2"; }
#list-head [aria-sort="descending"] button::after { content: " \\25BC"; }
#list tr { cursor: pointer; }
#list tr:hover { background: var(--page); }
#list tr[aria-current="true"] { background: var(--page); box-shadow: inset 4px 0 0 var(--ink); }
footer { margin-top: 28px; padding-top: 12px; border-top: 1px solid var(--grid); }
</style>
<script>
{{ theme_js }}
</script>
</head>
<body>
{{ bar }}
<main>
<h1>3D resorts</h1>
<div class="small">{{ freeze }}</div>
{% if quick %}
<div class="banner" role="note"><p><strong>&#9888; This page shows a smoke test, not results.</strong>
 The models behind it were trained for a few minutes on part of the runs, to try the scripts.</p></div>
{% endif %}
<div class="controls">
<div class="field"><label for="resort">Resort</label>
<input type="text" id="resort" role="combobox" aria-expanded="false" aria-controls="resort-list" aria-autocomplete="list"
 autocomplete="off" spellcheck="false" placeholder="type a name">
<ul id="resort-list" role="listbox" aria-label="Resorts" hidden></ul></div>
<div class="field"><label for="as">Rate as if at</label>
<input type="text" id="as" role="combobox" aria-expanded="false" aria-controls="as-list" aria-autocomplete="list"
 autocomplete="off" spellcheck="false" placeholder="its own place; type another resort">
<ul id="as-list" role="listbox" aria-label="Resorts to rate the runs at" hidden></ul></div>
<div class="field"><label for="run">Run</label>
<input type="text" id="run" role="combobox" aria-expanded="false" aria-controls="run-list" aria-autocomplete="list"
 autocomplete="off" spellcheck="false" placeholder="type a name, or the id of any run">
<ul id="run-list" role="listbox" aria-label="Runs" hidden></ul></div>
<div class="field"><label for="mode">Colour by</label><select id="mode" autocomplete="off">
<option value="diff" id="mode-diff" selected>model beside official rating</option>
<option value="official">official rating</option>
<option value="model" id="mode-model">rating by the model</option></select></div>
<div class="field"><label for="model">Model</label><select id="model" autocomplete="off"></select></div>
<div class="field"><label for="official-class">Official rating</label>
<select id="official-class" autocomplete="off"></select></div>
<label class="tick"><input type="checkbox" id="only" autocomplete="off"><span
 id="only-text">Only runs the model rates differently</span></label>
<div class="field"><label for="exaggeration">Heights</label><select id="exaggeration" autocomplete="off">
<option value="1" selected>1x</option>
<option value="1.5">1.5x</option>
<option value="2">2x</option></select></div>
<button type="button" id="reset">Whole resort</button>
</div>
<div id="as-note" class="banner" role="note" hidden></div>
<p id="message" class="small" role="status">Loading ...</p>
<div class="columns">
<section class="stage" aria-label="3D view">
<div class="view"><div id="plot" tabindex="0" role="img" aria-label="3D view of the resort: its ground, runs and lifts"></div>
<div id="exaggeration-note"></div><div id="tip" hidden></div></div>
<div id="legend"></div>
<p class="small under"><span id="ground-note"></span> Drag to turn the view, drag with the right button to move it; click the
 view first, then scroll to zoom. Esc clears the choice.</p>
</section>
<section id="panel" class="box" aria-label="The chosen run">
<div id="panel-run"></div>
<div id="profile-part" hidden>
<h3>Height profile</h3>
<div id="profile" role="img" aria-label="Height over the distance along the run; the table below has its steepness"></div>
<p id="profile-note" class="small"></p>
<table id="profile-bands"></table>
</div>
<div id="panel-warnings"></div>
</section>
<section class="resort" aria-label="The resort">
<div id="note"></div>
<div class="box">
<h2 id="tiles-head">The model beside the official rating</h2>
<div class="field"><label for="evidence">Counted here</label><select id="evidence" autocomplete="off"></select></div>
<p id="tiles-title" class="small"></p>
<div id="tiles"></div>
<p id="learned-note" class="small">The model learned the ratings of these runs, so these shares are higher than at a resort
 it never saw. Only the final test shows how accurate it is.</p>
<p id="judgement"></p>
<details><summary id="cross-title">Every official rating against every rating by the model</summary>
<div class="scroll"><table id="cross"></table></div></details>
<p id="tiles-note" class="small">Harder (higher) = the most probable class of the model is above the official rating; easier
 (lower) = below it.
 Within 1 and within 2 include the runs rated the same.</p>
<p id="counted-note" class="small">Runs mapped as lines and runs mapped only as areas are counted apart: choose above which of
 them the shares, the
 table and the list below are about. An area with a run line inside is not on this page, nor is one far from every run line. The
 dashboard counts all lines and areas together, so its shares differ from these.</p>
</div>
<div class="box">
<h2 id="list-title">Runs that the model rates differently</h2>
<p id="list-note" class="small"></p>
<div class="scroll" id="list-box"><table><thead><tr id="list-head"></tr></thead><tbody id="list"></tbody></table></div>
</div>
</section>
</div>
<footer class="small" id="credits"></footer>
</main>
<script>{{ plotly }}</script>
<script src="{{ folder }}/index.js"></script>
<script>
const COLORS = {{ colors }};
const SCENE = {{ scene_json }};
const FOLDER = {{ folder_json }};
</script>
<script>{{ logic_js }}</script>
<script>{{ page_js }}</script>
</body>
</html>
"""         # the plotly script comes after the page, so that the page is there while the 5 MB are read


def for_script(value: object) -> Markup:
    """Write a value as JSON that can stand inside a <script>.

    Args:
        value: Anything that json can write.

    Returns:
        The JSON, in which nothing can end the script.
    """
    return Markup(json.dumps(value).replace("</", "<\\/"))


def page_html(plotly_js: str, css: str, theme_js: str, bar: str, freeze: str, colors: dict, folder: str, quick: bool) -> str:
    """Put the 3D page together.

    Args:
        plotly_js: The plotly library. The page uses private fields of it, so it brings its own version along.
        css: The style that all pages share (model_dashboard.PAGE_CSS).
        theme_js: The script of the light and the dark theme (model_dashboard.THEME_JS).
        bar: The bar at the top (model_dashboard.top_bar).
        freeze: The sentence on the models and their final test (model_dashboard.freeze_line).
        colors: classes (one per class), differences (group -> colour), bands (theme -> colours of the steepness bands) and
            signs (one per class, as HTML).
        folder: The folder of the data files beside the page: "resorts" or "resorts_part".
        quick: Whether the results are those of a quick run, which mean nothing. The page then says so.

    Returns:
        The page as one HTML text.
    """
    colors = colors | {"signs": [html.unescape(sign) for sign in colors["signs"]]}
    page = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True).from_string(PAGE)
    return page.render(css=Markup(css), theme_js=Markup(theme_js), bar=Markup(bar), freeze=freeze, quick=quick, folder=folder,
                       scene=SCENE, plotly=Markup(plotly_js), colors=for_script(colors), scene_json=for_script(SCENE),
                       folder_json=for_script(folder), logic_js=Markup(LOGIC_JS), page_js=Markup(PAGE_JS))
