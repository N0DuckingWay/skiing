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
    "lift": "#3d5a73", "area": "#5c5953",       # lifts, and the outlines of runs that are mapped only as areas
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
const BARS_M = [200, 500, 1000, 2000];          // lengths of the scale bar
const AT_FIRST = { resort: null, run: null, model: null, mode: "diff", only: 0, cls: null, x: 1 };     // without an address
const CHOICES = { model: [1, 2, 3], mode: ["diff", "official", "model"], only: [0, 1], cls: [0, 1, 2, 3],
  x: [1, 1.5, 2] };                             // what an address may say
const CLASS_GROUPS = ["c0", "c1", "c2", "c3", "none"];
const GROUPS = { diff: ["easier2", "easier1", "same", "harder1", "harder2", "none"],
  official: CLASS_GROUPS, model: CLASS_GROUPS };          // the colour groups of each mode, in the order of the legend
const NO_CLASS = { unrated: "no rating", freeride: "freeride", held_back: "rating held back", dropped: "left out",
  area: "mapped as an area" };                  // kind of run -> what its label says instead of a class

// ---------- one resort

function toMetres(file, kinds) {                // x and y from the south-west corner of the ground, heights above sea level
  const metres = flat => flat.map((value, i) => (i % 3 === 2 ? file.base : 0) + value / 10);
  return { key: file.key, step: file.terrain.step,
    z: file.terrain.z.map(row => row.map(value => value === null ? null : file.base + value / 10)),
    runs: file.runs.map(run => ({ ...run, evidence: kinds[run.kind].evidence, l: run.l.map(metres) })),
    areas: file.areas.map(area => ({ ...area, kind: "area", evidence: "", y: null, c: null, p: null, f: null,
      l: area.l.map(metres) })),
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

// ---------- colours, counts and filters

function difference(run, m) {
  const model = run.c ? run.c[m] : null;
  return run.y === null || model === null ? null : model - run.y;
}

function groupOf(run, mode, m) {
  if (run.kind === "dropped" || run.kind === "area") return "none";
  if (mode === "diff") {
    const by = difference(run, m);
    return by === null ? "none" : by === 0 ? "same" : (by > 0 ? "harder" : "easier") + Math.min(Math.abs(by), 2);
  }
  const level = mode === "official" ? run.y : run.c ? run.c[m] : null;
  return level === null ? "none" : "c" + level;
}

// Whether the filters leave a run in. only: those the model rates differently; cls: those of this official class, or null.
function isKept(run, only, cls, m) {
  return (!only || Boolean(difference(run, m))) && (cls === null || groupOf(run, "official", m) === "c" + cls);
}

function evidenceCounts(runs) {
  const counts = { dev: 0, test: 0, other: 0 };
  for (const run of runs) counts[run.evidence || "other"] += 1;
  return counts;
}

const legendCounts = (runs, mode, m) => Object.fromEntries(
  GROUPS[mode].map(group => [group, evidenceCounts(runs.filter(run => groupOf(run, mode, m) === group))]));
const thousands = number => String(Math.round(number)).replace(/\B(?=(\d{3})+$)/g, ",");
const countWords = counts => [["dev", "development"], ["test", "test"], ["other", "without a comparison"]]
  .filter(([evidence]) => counts[evidence])
  .map(([evidence, words]) => `${thousands(counts[evidence])} ${words}`).join(", ") || "no runs";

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

const moved = (camera, centre) => ({ up: camera.up, center: centre,       // looks at another place in the same way
  eye: everyAxis(axis => camera.eye[axis] - camera.center[axis] + centre[axis]) });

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
  const away = everyAxis(axis => camera.eye[axis] - camera.center[axis]), now = Math.hypot(away.x, away.y, away.z);
  return { up: camera.up, center: centre, eye: everyAxis(axis => centre[axis] + away[axis] * distance / now) };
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

// ---------- the two boxes. An item is {key, label}.

const plain = text => text.normalize("NFD").replace(/[\p{M}'’]/gu, "").toLowerCase();
const wordsOf = text => plain(text).split(/[^\p{L}\p{N}]+/u).filter(Boolean);

function matches(text, items) {
  const wanted = wordsOf(text), start = wanted.join(" ");
  const rank = item => {                        // 0 starts with the text, 1 has its words, 2 has them inside others, 3 lacks one
    const words = wordsOf(item.label), label = words.join(" ");
    if (label.startsWith(start)) return 0;
    return wanted.every(word => words.includes(word)) ? 1 : wanted.every(word => label.includes(word)) ? 2 : 3; };
  const ranked = items.map(item => [rank(item), item]);
  return [0, 1, 2].flatMap(wantedRank => ranked.filter(([own]) => own === wantedRank).map(([, item]) => item));
}

function pick(text, items) {
  const typed = text.trim().toLowerCase(), only = found => found.length === 1 ? found[0] : null;
  if (!typed) return null;
  return only(items.filter(item => item.key === typed)) || only(items.filter(item => item.key.slice(1) === typed))
    || only(items.filter(item => plain(item.label) === plain(typed))) || only(matches(text, items));
}

function runMeant(text, items, known) {         // the key of a run: an id of any resort (known.has), else a run of this resort
  const typed = text.trim().toLowerCase(), item = pick(text, items);
  return [typed, "w" + typed, "r" + typed].find(key => known.has(key)) || (item ? item.key : null);
}

function runLabels(runs, figures, classes) {
  const place = column => figures.findIndex(figure => figure.column === column), times = new Map();
  for (const run of runs) if (run.n) times.set(plain(run.n), (times.get(plain(run.n)) || 0) + 1);
  const figure = (run, column) => run.f ? run.f[place(column)] ?? null : null;
  return runs.map(run => {
    const parts = [run.n || "Unnamed"], length = figure(run, "length_m"), top = figure(run, "ele_max");
    if (!run.n || times.get(plain(run.n)) > 1) {    // the name alone does not tell which run it is
      if (length !== null) parts.push(`${thousands(length)} m`);
      if (top !== null) parts.push(`top ${thousands(top)} m`);
    }
    return { key: run.k, label: `${[...parts, NO_CLASS[run.kind] || classes[run.y]].join(", ")} [${run.k}]` };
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

function aboutRun(run, classes, m, model) {     // the lines beside the pointer; model: the name of the candidate
  const lines = [run.n || "Unnamed"];
  if (run.kind === "dropped") return [...lines, "Left out of the modeling"];
  if (run.kind === "area") return [...lines, "Mapped as an area: no prediction"];
  const official = { held_back: "held back", unrated: "none", freeride: "freeride" }[run.kind] || classes[run.y];
  return [...lines, `Official rating: ${official}`, ...(run.c ? [`${model}: ${classes[run.c[m]]}`] : [])];
}

// ---------- the address: #resort=w1&run=w9&model=2&mode=diff&only=1&cls=3&x=1.5

function readHash(text) {
  const parts = new Map(text.replace(/^#/, "").split("&").map(part => part.split("=")));
  const free = name => {                        // the page looks up whether there is such a resort or run
    try { return decodeURIComponent(parts.get(name) || "") || null; } catch (error) { return parts.get(name); } };
  const known = Object.entries(CHOICES).map(([name, values]) =>
    [name, values.find(value => String(value) === parts.get(name)) ?? AT_FIRST[name]]);
  return { resort: free("resort"), run: free("run"), ...Object.fromEntries(known) };
}

const writeHash = state => "#" + Object.keys(AT_FIRST).filter(name => state[name] !== AT_FIRST[name])
  .map(name => `${name}=${encodeURIComponent(state[name])}`).join("&");
"""      # functions without any access to the page, in the plain language only

PAGE_JS = r"""
const byId = name => document.getElementById(name);
const INDEX = window.RESORT_INDEX, plotBox = byId("plot"), tip = byId("tip");
const home = () => ({ eye: { x: 0.2, y: -1.5, z: 1.3 }, center: { x: 0, y: 0, z: 0 }, up: { x: 0, y: 0, z: 1 } });
                                                // the camera for a whole resort: from the south, and from above
const NAMES = { easier2: "Rated easier by two or more", easier1: "Rated easier by one", same: "Same rating",
  harder1: "Rated harder by one", harder2: "Rated harder by two or more" };     // of the groups of the mode "diff"
const NO_GROUP = { diff: "Nothing to compare", official: "No official rating shown", model: "No prediction" };
const SIGNS = { easier2: "\u25BC\u25BC", easier1: "\u25BC", same: "=", harder1: "\u25B2", harder2: "\u25B2\u25B2" };
const HINT = "Click a run, or choose one by name.";
const DARKEST = 0.3;                            // shade that gets the darkest colour; level ground has 0.7

const holders = new Map();                      // key of a run -> the resort that holds it
let view = null;                                // the resort on the screen: its file in metres, and what prepare() adds
let state = null;                               // what the screen and the address show, like readHash()
let wanted = null;                              // what was asked for last; differs from state while a file is loading
let ticket = 0;                                 // number of the last request; an answer to an earlier one is dropped
let moves = 0;                                  // how often the page itself moved the camera
let handled = null;                             // the address that was dealt with last

function make(tag, text = "", kind = "") {
  const made = document.createElement(tag);
  made.textContent = text; made.className = kind;
  return made;
}

function say(text, problem = false) {
  byId("message").textContent = text;
  byId("message").className = problem ? "problem" : "small";
}

// ---------- the data

function loadFile(key) {                        // the raw file of a resort; a promise that fails with a message for the reader
  const file = `${FOLDER}/${key}.js`;
  return new Promise((resolve, reject) => {
    const tag = make("script");
    const failed = () => reject(new Error(`${file} could not be loaded. The folder ${FOLDER} must lie beside this page.`));
    tag.onload = () => {
      const loaded = (window.RESORTS || {})[key];
      if (!loaded) return failed();
      delete window.RESORTS[key]; tag.remove();         // it is kept in metres; loading it again takes no time
      resolve(loaded); };
    tag.onerror = failed;
    tag.src = file;
    document.head.append(tag);
  });
}

function prepare(entry, file) {                 // everything about a resort that no choice changes
  const resort = toMetres(file, INDEX.kinds), ways = [...resort.runs, ...resort.areas];
  const nodes = count => Array.from({ length: count }, (_, i) => i * resort.step), ranges = axisRanges(resort);
  return { ...resort, entry, ranges, ways: new Map(ways.map(way => [way.k, way])),
    lines: new Map(ways.map(way => [way.k, drape(resort, way.l)])),
    items: inOrder(runLabels(ways, INDEX.figures, INDEX.classes)),
    fixed: {                                    // traces that are always the same
      ground: { type: "surface", name: "Ground", x: nodes(resort.z[0].length), y: nodes(resort.z.length), z: resort.z,
        surfacecolor: shade(resort.z, resort.step), cmin: DARKEST, cmax: 1, colorscale: [[0, SCENE.shade], [1, SCENE.lit]],
        showscale: false, hoverinfo: "skip", lighting: { ambient: 1, diffuse: 0, specular: 0, fresnel: 0 },
        contours: everyAxis(() => ({ highlight: false })) },
      areas: lineTrace("Runs mapped as areas", joined(resort.areas.map(area => drape(resort, area.l))), AREA_LINE),
      lifts: lineTrace("Lifts", joined(resort.lifts.map(lift => drape(resort, [lift.l]))), LIFT_LINE) } };
}

// ---------- the drawing

const AREA_LINE = { color: SCENE.area, width: 1.5, dash: "solid" }, LIFT_LINE = { color: SCENE.lift, width: 3, dash: "dash" };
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
const keptRuns = keep => view.runs.filter(run => isKept(run, state.only, state.cls, candidate()) === keep);

function chosenTraces() {                       // the chosen run in its own colour, on yellow, with a dark edge
  if (state.run === null) return [];
  const way = view.ways.get(state.run), line = view.lines.get(state.run);
  const own = way.kind === "area" ? AREA_LINE : lineOf(groupOf(way, state.mode, candidate())), width = Math.max(4, own.width);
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
  const { fixed, ranges, lines } = view, runs = keptRuns(true), hidden = keptRuns(false), bar = scaleBar();
  const own = way => [way.k, lines.get(way.k)], line = way => lines.get(way.k);
  view.sets = [runs.map(own), [...hidden, ...view.areas].map(own)];             // what can be picked: a kept run comes first
  const groups = GROUPS[state.mode].map(group => [group, runs.filter(run => groupOf(run, state.mode, candidate()) === group)])
    .filter(([, members]) => members.length);
  const traces = [fixed.ground, ...(view.areas.length ? [fixed.areas] : []), ...(view.lifts.length ? [fixed.lifts] : []),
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
  const items = [], counts = legendCounts(keptRuns(true), state.mode, candidate()), hidden = keptRuns(false);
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
  if (view.areas.length) add(AREA_LINE, "", "Runs mapped as areas", thousands(view.areas.length));
  const title = INDEX.models[candidate()].title;
  const heading = { diff: `${title} beside the official rating`, official: "Official rating", model: `Rating by ${title}` };
  byId("legend").replaceChildren(make("strong", heading[state.mode]), ...items);
}

function fill() {                               // sets every control to what is shown
  if (!state) return;
  const chosen = view.items.find(item => item.key === state.run);
  resortBox.set(view.entry.label); runBox.set(chosen ? chosen.label : "");
  byId("mode").value = state.mode; byId("model").value = String(state.model); byId("only").checked = Boolean(state.only);
  byId("official-class").value = state.cls === null ? "" : String(state.cls); byId("exaggeration").value = String(state.x);
  byId("exaggeration-note").textContent = exaggerationNote(state.x);
  byId("ground-note").textContent = `Ground drawn every ${Math.round(view.step * 10) / 10} m; `
    + "shorter steep pitches are smoothed. Judge steepness by the profile.";
  fillLegend();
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
// "whole", or nothing: go up to the run if it is another one. Screen and address stay as they are until the file is there.
async function show(asked, aim = "", fromAddress = false) {
  const mine = ++ticket;
  let note = "", entry = holders.get(asked.run);
  if (asked.run !== null && !entry) note = `No resort holds the run ${asked.run}.`;
  if (!entry) asked = { ...asked, run: null };
  entry = entry || holders.get(asked.resort);
  if (!entry && asked.resort !== null) note = note || `There is no resort ${asked.resort}.`;
  entry = entry || (view ? view.entry : openingResort(INDEX.resorts));
  wanted = { ...asked, resort: entry.key, model: asked.model ?? INDEX.models.findIndex(model => model.recommended) + 1 };
  asked = wanted;
  let next = view;
  if (!view || view.entry !== entry) {
    say(`Loading ${entry.label} ...`);
    try {
      const file = await loadFile(entry.key);
      if (mine !== ticket) return;
      next = prepare(entry, file);
    } catch (error) {
      if (mine === ticket) { wanted = state || wanted; fill(); say(error.message, true); }
      return;
    }
  }
  const now = cameraNow(), camera = cameraFor(now, next, asked, aim);
  if (camera !== now) moves += 1;
  const another = !state || state.resort !== asked.resort || state.run !== asked.run;
  view = next; state = asked;
  saveAddress(another && !fromAddress);
  fill();
  tip.hidden = true;
  try { await draw(camera); } catch (error) {
    if (mine === ticket) say(`The 3D view could not be drawn: ${error.message}`, true);
    return;
  }
  if (mine === ticket) say(note || (state.run === null ? HINT : `${aboutWay(state.run).join(". ")}.`), Boolean(note));
}

const aboutWay = key => aboutRun(view.ways.get(key), INDEX.classes, candidate(), INDEX.models[candidate()].title);

function saveAddress(another) {                 // another resort or run is a new step for Back; everything else is not
  const address = writeHash(state);
  try { if (address !== location.hash) history[another ? "pushState" : "replaceState"](null, "", address); } catch (error) {}
  handled = location.hash;                      // a browser may refuse too many steps; then the address stays behind
}

function readAddress() {                        // Back, Forward and a new address; browsers tell of them in one way or in two
  if (location.hash === handled) return;
  handled = location.hash;
  show(readHash(location.hash), "", true);
}

// ---------- a text field with a list of its own. items(): what the list holds; meant(text): the key that Enter chooses, or null

function combobox(name, items, meant, choose) {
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
  input.addEventListener("input", () => { fresh = false; unfold(input.value); });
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
const keyOf = item => item ? item.key : null;
const runItems = () => view ? view.items : [];
const resortBox = combobox("resort", () => resorts, text => keyOf(pick(text, resorts)),
  key => show({ ...wanted, resort: key, run: null }));
const runBox = combobox("run", runItems, text => runMeant(text, runItems(), holders),
  key => show({ ...wanted, run: key }, "close"));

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
  plotBox.addEventListener("mousedown", event => { down = event.button === 0 ? [event.clientX, event.clientY] : null; }, true);
  window.addEventListener("mouseup", event => {
    const still = down && Math.hypot(event.clientX - down[0], event.clientY - down[1]) < 4;      // otherwise the view was turned
    down = null;
    if (!still || !view) return;
    const key = wayAt(event.clientX, event.clientY);
    if (key !== wanted.run) show({ ...wanted, run: key }, "shift"); }, true);
  plotBox.addEventListener("mousemove", event => {      // at most once per picture of the screen
    const first = !waiting;
    waiting = event;
    if (first) requestAnimationFrame(() => { const last = waiting; waiting = null; if (last) showTip(last); }); }, true);
  plotBox.addEventListener("mouseleave", () => { waiting = null; tip.hidden = true; });
}

// ---------- the start

function start() {
  for (const entry of INDEX.resorts) for (const key of entry.runs.split(" ")) holders.set(key, entry);
  const option = (value, text) => { const made = make("option", text); made.value = value; return made; };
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
  watchPointer();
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
main { max-width: 1440px; margin: 0 auto; padding: 20px 24px 60px; }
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
<div class="field"><label for="run">Run</label>
<input type="text" id="run" role="combobox" aria-expanded="false" aria-controls="run-list" aria-autocomplete="list"
 autocomplete="off" spellcheck="false" placeholder="type a name, or the id of any run">
<ul id="run-list" role="listbox" aria-label="Runs" hidden></ul></div>
<div class="field"><label for="mode">Colour by</label><select id="mode" autocomplete="off">
<option value="diff" selected>model beside official rating</option>
<option value="official">official rating</option>
<option value="model">rating by the model</option></select></div>
<div class="field"><label for="model">Model</label><select id="model" autocomplete="off"></select></div>
<div class="field"><label for="official-class">Official rating</label>
<select id="official-class" autocomplete="off"></select></div>
<label class="tick"><input type="checkbox" id="only" autocomplete="off">Only runs the model rates differently</label>
<div class="field"><label for="exaggeration">Heights</label><select id="exaggeration" autocomplete="off">
<option value="1" selected>1x</option>
<option value="1.5">1.5x</option>
<option value="2">2x</option></select></div>
<button type="button" id="reset">Whole resort</button>
</div>
<p id="message" class="small" role="status">Loading ...</p>
<div class="view"><div id="plot" role="img" aria-label="3D view of the resort: its ground, runs and lifts"></div>
<div id="exaggeration-note"></div><div id="tip" hidden></div></div>
<div id="legend"></div>
<p class="small under"><span id="ground-note"></span> Drag to turn the view, drag with the right button to move it, scroll to
 zoom.</p>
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
