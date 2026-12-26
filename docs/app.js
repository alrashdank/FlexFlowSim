// The page of the FlexFlowSim benchmark. It draws what data.js holds (instances,
// reference results, one example run) and asks worker.js to run the simulator.
import { DATA } from "./data.js";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};
const fmt = (x, digits = 2) => x.toLocaleString("en-GB", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;

// Where Python and its packages come from. For a test without the CDN:
// index.html?pyodide=<folder with pyodide.mjs>&wheels=<folder with the wheel files>
const query = new URLSearchParams(location.search);
const PYODIDE = new URL(query.get("pyodide") || "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/", location.href).href;
const PYPI = "https://files.pythonhosted.org/packages/";
const PACKAGES = query.get("wheels")
  ? ["numpy-2.6.0rc1-cp314-cp314-pyemscripten_2026_0_wasm32.whl", "cloudpickle-3.1.3-py3-none-any.whl",
     "typing_extensions-4.16.0-py3-none-any.whl", "farama_notifications-0.0.6-py3-none-any.whl",
     "simpy-4.1.2-py3-none-any.whl", "gymnasium-1.4.0-py3-none-any.whl", "deap-1.4.4-py3-none-any.whl"]
      .map((f) => new URL(query.get("wheels") + f, location.href).href)
  : ["numpy", "cloudpickle", "typing-extensions",
     PYPI + "7c/f0/21f81892e4ed10f4ec3ef2e7cf8635fb76e7c0907c55d0da66be50094760/farama_notifications-0.0.6-py3-none-any.whl",
     PYPI + "ee/ed/07a1e054922c16b2c18ca3598771936c344d52337b8aaf0f1e3ed8b223dc/simpy-4.1.2-py3-none-any.whl",
     PYPI + "38/4e/6a51be94ae8e9dc8eaddd6ea74a6dde754448c4c746b51a232681f81e41c/gymnasium-1.4.0-py3-none-any.whl",
     PYPI + "7d/6e/4ba2e2e45fde8483b67e7bee7401a7f132e02c4058d31b6db301f546089a/deap-1.4.4-py3-none-any.whl"];

// ── what can be chosen ──────────────────────────────────────────────────────
const LINES = [
  { key: "bakery_2x2", name: "Bakery" },
  { key: "electronics_2x3x2", name: "Electronics" },
  { key: "cn_j10c5c1", name: "j10c5c1" },
  { key: "cn_j10c5d1", name: "j10c5d1" },
  { key: "cn_j15c5c1", name: "j15c5c1" },
];
const LOADS = ["070", "085", "095"];
const POLICIES = [
  { group: "Rules", items: [
    ["ShortestExpectedDelay", "Shortest expected delay", "Joins the machine with the smallest (n + 1) × mean service time, where n is the number of jobs at the machine."],
    ["ShortestQueue", "Shortest queue", "Joins the machine with the fewest jobs."],
    ["LeastUtilised", "Least utilised", "Joins the machine with the smallest n × mean service time."],
    ["ProportionalRandom", "Capacity-proportional random", "Ignores the state. Each machine receives jobs in proportion to its speed."],
  ] },
  { group: "Rules found by search", items: [
    ["NoisyExpectedDelay", "Randomised rule", "Shortest expected delay plus noise that grows along the line. Its one parameter was tuned for each line, load and information level."],
    ["TunedComposite", "Composite rule", "Weighs waiting, service time and processing cost. Its two weights were tuned by an evolution strategy."],
    ["GeneticProgramming", "Evolved rule", "A priority function found by genetic programming for each line, load and information level."],
  ] },
  { group: "Reference, not a policy of the benchmark", items: [
    ["PerStageShortestQueue", "Machine chosen at each stage, shortest queue", "The machine is chosen when the job reaches each stage, not when it enters. It shows what fixing the route at entry costs."],
    ["PerStageShortestExpectedDelay", "Machine chosen at each stage, shortest expected delay", "The machine is chosen when the job reaches each stage, not when it enters."],
  ] },
  { group: "Rules of the earlier version", items: [
    ["RoundRobin", "Round robin", "Gives every machine of a stage the same number of jobs, whatever its speed."],
    ["Random", "Uniform random", "Chooses a machine at random, whatever its speed."],
    ["FastServerFirst", "Fastest server", "Sends every job of a stage to the same machine."],
    ["SPT", "Shortest processing time", "Sends every job of a stage to the same machine."],
    ["LPT", "Longest processing time", "Sends every job of a stage to the same machine."],
    ["CostMinimising", "Lowest cost", "Sends every job of a stage to the same machine."],
  ] },
  { group: "Your own", items: [["own", "A rule you type", "Test a rule of your own against the reference results."]] },
];
const NAME = Object.fromEntries(POLICIES.flatMap((g) => g.items.map(([id, name]) => [id, name])));
Object.assign(NAME, { "PPO flat": "PPO, flat encoding", "PPO factorised": "PPO, factorised encoding", "DQN flat": "DQN" });
const HINT = Object.fromEntries(POLICIES.flatMap((g) => g.items.map(([id, , hint]) => [id, hint])));
const KIND = { rule: "rule", searched: "rule found by search", learned: "learned", earlier: "rule of the earlier version",
               reference: "reference, not a policy of the benchmark" };
const T975 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262];   // t quantile by degrees of freedom

const CELLS = Object.fromEntries(DATA.cells.map((c) => [c.cell, c]));
const REF = DATA.reference.map(([cell, information, policy, kind, runs, stable, load, cost, hw, lead, done]) =>
  ({ cell, information, policy, kind, runs, stable, load, cost, hw, lead, done }));

// ── state ───────────────────────────────────────────────────────────────────
const state = { line: "electronics_2x3x2", load: "085", information: "committed", policy: "ShortestExpectedDelay" };
const latest = new Map();          // "cell|information|spec" -> the last run of that choice
const replay = { frames: [], index: 0, playing: false, timer: 0, machines: [], run: null };
let engine = "loading";
let pending = null;
let counter = 0;

const cellName = () => `${state.line}_load${state.load}`;
const specOf = (policy, cell, information) => {
  if (policy === "own") return "own:" + $("own").value.trim();
  const found = (DATA.searched[cell] || {})[information] || {};
  return found[policy] || policy;
};
const keyOf = (cell, information, spec) => `${cell}|${information}|${spec}`;

function summarise(rows) {
  const stat = (name) => {
    const v = rows.map((r) => r[name]);
    const m = mean(v);
    if (v.length < 2) return { mean: m, hw: null };
    const sd = Math.sqrt(v.reduce((a, x) => a + (x - m) ** 2, 0) / (v.length - 1));
    return { mean: m, hw: T975[v.length - 1] * sd / Math.sqrt(v.length) };
  };
  return { cost: stat("total_cost_rate"), lead: stat("lead_time"), wip: stat("time_avg_wip"), done: stat("completion_fraction") };
}

// The example of data.js is shown until the visitor runs something.
{
  const e = DATA.example;
  latest.set(keyOf(e.cell, e.information, e.spec), { ...e, policy: e.spec, reps: e.rows.length, example: true });
}

// ── set-up form ─────────────────────────────────────────────────────────────
function buildForm() {
  for (const line of LINES) {
    const option = el("option", "", line.name);
    option.value = line.key;
    $("line").append(option);
  }
  for (const load of LOADS) {
    const label = el("label");
    const input = el("input");
    Object.assign(input, { type: "radio", name: "load", id: "load-" + load, value: load });
    label.append(input, el("span", "", "0." + load.slice(1)));
    $("load").append(label);
  }
  for (const group of POLICIES) {
    const og = el("optgroup");
    og.label = group.group;
    for (const [id, name] of group.items) {
      const option = el("option", "", name);
      option.value = id;
      og.append(option);
    }
    $("policy").append(og);
  }
  $("line").value = state.line;
  $("policy").value = state.policy;
  $("load-" + state.load).checked = true;

  $("setup").addEventListener("change", () => {
    state.line = $("line").value;
    state.policy = $("policy").value;
    state.information = document.querySelector('input[name="information"]:checked').value;
    const load = document.querySelector('input[name="load"]:checked');
    state.load = load ? load.value : "085";
    syncForm();
    render();
  });
  $("own").addEventListener("input", () => render());
  $("setup").addEventListener("submit", (event) => { event.preventDefault(); startRun(); });
  syncForm();
}

function syncForm() {
  for (const load of LOADS) {
    const there = Boolean(CELLS[`${state.line}_load${load}`]);
    $("load-" + load).disabled = !there;
    if (!there && state.load === load) { state.load = "085"; $("load-085").checked = true; }
  }
  const c = CELLS[cellName()];
  const machines = c.stages.reduce((a, s) => a + s.length, 0);
  const routes = c.stages.reduce((a, s) => a * s.length, 1);
  $("line-hint").textContent = `${c.stages.length} stages, ${machines} machines, ${routes} routes for a job. `
    + `A job arrives every ${fmt(c.arrival_mean, 1)} minutes on average.`;
  $("policy-hint").textContent = HINT[state.policy];
  $("own-field").hidden = state.policy !== "own";
  const p = c.protocol;
  $("minutes").textContent = (p.warmup + p.window + p.cooldown).toLocaleString("en-GB");
}

// ── the line ────────────────────────────────────────────────────────────────
function buildLine(cell) {
  const view = $("line-view");
  view.replaceChildren();
  replay.machines = [];
  cell.stages.forEach((stage, si) => {
    const column = el("div", "stage");
    column.append(el("b", "", "Stage " + (si + 1)));
    stage.forEach((machine, mi) => {
      const box = el("div", "machine");
      const plate = el("div", "plate");
      plate.append(el("b", "", "M" + (mi + 1)), el("span", "", fmt(machine.mean, 1) + " min"),
                   el("span", "cost", "cost " + fmt(machine.cost, 2)));
      const jobs = el("div", "jobs");
      const pips = el("div", "pips");
      const count = el("span", "count", "");
      jobs.append(pips, count);
      box.append(plate, jobs);
      box.title = `Mean service time ${fmt(machine.mean, 1)} minutes, processing cost ${fmt(machine.cost, 2)} per minute`;
      column.append(box);
      replay.machines.push({ pips, count });
    });
    view.append(column);
  });
}

function drawFrame() {
  const n = replay.machines.length;
  const frame = replay.frames[replay.index];
  const seesCommitted = replay.run && replay.run.information === "committed";
  replay.machines.forEach((m, i) => {
    if (!frame) { m.pips.replaceChildren(); m.count.textContent = ""; return; }
    const waiting = frame[1 + i], serving = frame[1 + n + i], coming = seesCommitted ? frame[1 + 2 * n + i] : 0;
    const shown = [];
    for (let k = 0; k < serving; k++) shown.push("pip serving");
    for (let k = 0; k < waiting; k++) shown.push("pip");
    for (let k = 0; k < coming; k++) shown.push("pip coming");
    m.pips.replaceChildren(...shown.slice(0, 16).map((cls) => el("i", cls)));
    m.count.textContent = String(waiting + serving);
  });
  if (frame) {
    const p = replay.run.protocol;
    const t = frame[0];
    const phase = t < p.warmup ? "warm-up" : t < p.warmup + p.window ? "measured window" : "cool-down";
    $("clock").textContent = `Minute ${Math.round(t).toLocaleString("en-GB")} of `
      + `${(p.warmup + p.window + p.cooldown).toLocaleString("en-GB")}, ${phase}. Numbers are the jobs at each machine.`;
    $("scrub").value = replay.index;
  }
  moveCursor();
}

function setReplay(run) {
  stop();
  replay.run = run || null;
  replay.frames = (run && run.frames) || [];
  $("replay").hidden = replay.frames.length === 0;
  $("scrub").max = Math.max(replay.frames.length - 1, 0);
  replay.index = Math.floor(replay.frames.length * 0.55);
  drawFrame();
}

function stop() {
  replay.playing = false;
  cancelAnimationFrame(replay.timer);
  $("play").textContent = "Play";
}

function play() {
  if (!replay.frames.length) return;
  if (replay.index >= replay.frames.length - 1) replay.index = 0;
  replay.playing = true;
  $("play").textContent = "Pause";
  let last = 0;
  const step = (now) => {
    if (!replay.playing) return;
    if (now - last > 33) {
      last = now;
      replay.index += 1;
      drawFrame();
      if (replay.index >= replay.frames.length - 1) { stop(); return; }
    }
    replay.timer = requestAnimationFrame(step);
  };
  replay.timer = requestAnimationFrame(step);
}

// ── jobs in the line over the run ───────────────────────────────────────────
const CHART = { w: 760, h: 220, l: 40, r: 10, t: 22, b: 26, x: null, total: 0, run: null };
const svg = (tag, attrs, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};

function drawChart(run) {
  const chart = $("wip");
  chart.replaceChildren();
  CHART.run = run;
  $("wip-section").hidden = !(run && run.frames && run.frames.length);
  if ($("wip-section").hidden) return;
  CHART.w = Math.max(280, Math.round(chart.parentElement.clientWidth - 24));
  CHART.h = CHART.w < 480 ? 190 : 220;
  chart.setAttribute("viewBox", `0 0 ${CHART.w} ${CHART.h}`);
  const n = replay.machines.length;
  const p = run.protocol;
  const total = p.warmup + p.window + p.cooldown;
  const points = run.frames.map((f) => [f[0], f.slice(1, 1 + 2 * n).reduce((a, b) => a + b, 0)]);
  const top = Math.max(...points.map((q) => q[1]), 4);
  const stepY = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000].find((s) => top / s <= 4);
  const maxY = Math.ceil(top / stepY) * stepY;
  const x = (t) => CHART.l + (t / total) * (CHART.w - CHART.l - CHART.r);
  const y = (v) => CHART.h - CHART.b - (v / maxY) * (CHART.h - CHART.t - CHART.b);
  CHART.x = x; CHART.total = total;
  chart.append(svg("rect", { class: "band", x: x(0), y: CHART.t, width: x(p.warmup) - x(0), height: CHART.h - CHART.t - CHART.b }));
  chart.append(svg("rect", { class: "band", x: x(p.warmup + p.window), y: CHART.t, width: x(total) - x(p.warmup + p.window), height: CHART.h - CHART.t - CHART.b }));
  for (let v = 0; v <= maxY; v += stepY) {
    chart.append(svg("line", { class: "grid", x1: CHART.l, x2: CHART.w - CHART.r, y1: y(v), y2: y(v) }));
    chart.append(svg("text", { x: CHART.l - 6, y: y(v) + 4, "text-anchor": "end" }, String(v)));
  }
  const wide = x(p.warmup) - x(0) > 70;
  chart.append(svg("text", { x: x(0) + 4, y: CHART.t - 7 }, wide ? "warm-up" : ""));
  chart.append(svg("text", { x: x(p.warmup) + 4, y: CHART.t - 7 }, "measured window"));
  chart.append(svg("text", { x: x(total), y: CHART.t - 7, "text-anchor": "end" }, "cool-down"));
  // the end of the run is labelled only where the cool-down is wide enough for two labels
  const roomy = x(total) - x(p.warmup + p.window) > 110;
  const ticks = [[0, "start", ""], [p.warmup, "middle", ""], [p.warmup + p.window, roomy ? "middle" : "end", roomy ? "" : " min"]];
  if (roomy) ticks.push([total, "end", " min"]);
  for (const [t, anchor, unit] of ticks) {
    chart.append(svg("text", { x: x(t), y: CHART.h - 8, "text-anchor": anchor }, t.toLocaleString("en-GB") + unit));
  }
  chart.append(svg("path", { class: "path", d: points.map((q, i) => (i ? "L" : "M") + x(q[0]).toFixed(1) + " " + y(q[1]).toFixed(1)).join("") }));
  chart.append(svg("line", { class: "cursor-bg", id: "cursor-bg", y1: CHART.t, y2: CHART.h - CHART.b }));
  chart.append(svg("line", { class: "cursor", id: "cursor", y1: CHART.t, y2: CHART.h - CHART.b }));
  moveCursor();
}

function moveCursor() {
  const frame = replay.frames[replay.index];
  for (const id of ["cursor", "cursor-bg"]) {
    const line = $(id);
    if (!line || !frame || !CHART.x) continue;
    line.setAttribute("x1", CHART.x(frame[0]));
    line.setAttribute("x2", CHART.x(frame[0]));
  }
}

function chartPointer(event) {
  if (!replay.frames.length || !CHART.x) return;
  const box = $("wip").getBoundingClientRect();
  const px = ((event.clientX - box.left) / box.width) * CHART.w;
  const t = ((px - CHART.l) / (CHART.w - CHART.l - CHART.r)) * CHART.total;
  let best = 0;
  replay.frames.forEach((f, i) => { if (Math.abs(f[0] - t) < Math.abs(replay.frames[best][0] - t)) best = i; });
  stop();
  replay.index = best;
  drawFrame();
}

// ── result, ranking, session ────────────────────────────────────────────────
const TICK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2.5 8.5l3.5 3.5 7.5-8" fill="none" stroke="currentColor" stroke-width="2.4"/></svg>';
const CROSS = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 3l10 10M13 3L3 13" fill="none" stroke="currentColor" stroke-width="2.4"/></svg>';

function figure(id, value, digits, hw, unit = "") {
  const dd = $(id);
  dd.replaceChildren();
  if (value === null || value === undefined) { dd.textContent = "–"; return; }
  dd.append(fmt(value, digits) + unit);
  if (hw !== null && hw !== undefined) dd.append(el("small", "", "± " + fmt(hw, digits)));
}

function verdict(stable, load, done) {
  const box = $("verdict");
  box.replaceChildren();
  const chip = el("span", "chip");
  chip.dataset.state = stable ? "stable" : "unstable";
  chip.innerHTML = (stable ? TICK : CROSS) + (stable ? "Steady state" : "No steady state");
  box.append(chip);
  if (!stable) {
    const why = load !== null && load >= 1
      ? `One machine is offered more work than it can do (load ${fmt(load, 2)}), so jobs pile up for as long as the run lasts and a mean has no meaning.`
      : `Only ${fmt(100 * done, 1)}% of the jobs that arrived in the window were completed.`;
    box.append(el("span", "small", why));
  }
  return box;
}

function renderResult(cell, information, run, ref) {
  const caption = $("result-caption");
  caption.replaceChildren();
  if (run) {
    const s = summarise(run.rows);
    figure("f-cost", s.cost.mean, 2, s.cost.hw);
    figure("f-lead", s.lead.mean, 1, s.lead.hw);
    figure("f-wip", s.wip.mean, 2, null);
    figure("f-done", 100 * s.done.mean, 1, null, "%");
    const reps = run.rows.length + (run.rows.length === 1 ? " replication" : " replications");
    const label = run.example ? "Example, computed in advance" : run.partial ? "Running" : "Your run";
    caption.append(el("span", "shown", label), ` ${reps}` + (run.seconds ? `, computed here in ${fmt(run.seconds, 1)} s` : ""));
    const stable = run.partial ? s.done.mean >= 0.995 : run.stable;
    const box = verdict(stable, run.partial ? null : run.largest_machine_load, s.done.mean);
    if (ref && ref.cost !== null && !run.partial) {
      const same = Math.abs(s.cost.mean - ref.cost) < 0.00051;
      box.append(el("span", "small", run.rows.length === 10
        ? (same ? `Equal to the stored reference result (${fmt(ref.cost, 3)}).`
                : `The stored reference result is ${fmt(ref.cost, 3)}. This run gives ${fmt(s.cost.mean, 3)}.`)
        : `The stored reference result, with 10 replications, is ${fmt(ref.cost, 2)}.`));
    }
  } else if (ref) {
    figure("f-cost", ref.cost, 2, ref.cost === null ? null : ref.hw);
    figure("f-lead", ref.lead, 1, null);
    figure("f-wip", null);
    figure("f-done", 100 * ref.done, 1, null, "%");
    caption.append("Stored reference result, 10 replications. Press Run to compute it in your browser.");
    verdict(ref.stable, ref.load, ref.done);
  } else {
    for (const id of ["f-cost", "f-lead", "f-wip", "f-done"]) figure(id, null);
    caption.append("No stored result for this choice. Press Run to compute one.");
    $("verdict").replaceChildren();
  }
}

function renderRank(cell, information, run) {
  const all = REF.filter((r) => r.cell === cell && r.information === information);
  if (!all.length && !run) { $("rank").replaceChildren(); $("axis").replaceChildren(); $("rank-note").textContent = ""; return; }
  const rows = all.filter((r) => r.cost !== null).map((r) => ({
    name: NAME[r.policy] || r.policy, small: KIND[r.kind] + (r.kind === "learned" ? ", " + r.runs : ""),
    cost: r.cost, hw: r.hw, own: false }));
  if (run && run.rows.length) {
    const s = summarise(run.rows);
    const who = run.policy === "own" ? "your rule" : (NAME[run.policy] || run.policy).toLowerCase();
    rows.push({ name: (run.example ? "Example run: " : "Your run: ") + who,
                small: run.rows.length + (run.rows.length === 1 ? " replication" : " replications")
                  + (run.partial ? ", still running" : ""),
                cost: s.cost.mean, hw: s.cost.hw, own: true, unranked: run.stable === false });
  }
  rows.sort((a, b) => (a.unranked ? 1 : 0) - (b.unranked ? 1 : 0) || a.cost - b.cost);
  const ranked = rows.filter((r) => !r.unranked);
  const lo = Math.min(...ranked.map((r) => r.cost - (r.hw || 0)));
  const hi = Math.max(...ranked.map((r) => r.cost + (r.hw || 0)));
  const pad = (hi - lo) * 0.03 || 1;
  const pos = (v) => Math.min(100, Math.max(0, ((v - (lo - pad)) / (hi - lo + 2 * pad)) * 100));
  const rank = $("rank");
  rank.replaceChildren();
  for (const r of rows) {
    const row = el("div", "row" + (r.own ? " own" : ""));
    const name = el("div", "name", r.name);
    name.append(el("small", r.own ? "quiet" : "", r.small));
    if (r.unranked) {
      row.append(name, el("div", "unranked", "No steady state, so it has no mean cost and is not ranked."));
      rank.append(row);
      continue;
    }
    const track = el("div", "track");
    if (r.hw) {
      const whisker = el("i", "whisker");
      whisker.style.left = pos(r.cost - r.hw) + "%";
      whisker.style.width = (pos(r.cost + r.hw) - pos(r.cost - r.hw)) + "%";
      track.append(whisker);
    }
    const dot = el("i", "dot");
    dot.style.left = pos(r.cost) + "%";
    track.append(dot);
    const value = el("div", "value num", fmt(r.cost, 2));
    if (r.hw) value.append(el("small", "", " ± " + fmt(r.hw, 2)));
    row.append(name, track, value);
    rank.append(row);
  }
  const axis = el("div");
  if (ranked.length) axis.append(el("span", "", fmt(lo - pad, 1)), el("span", "", fmt(hi + pad, 1)));
  $("axis").replaceChildren(axis);
  const none = all.filter((r) => r.cost === null).map((r) => (NAME[r.policy] || r.policy).toLowerCase());
  $("rank-note").textContent = none.length
    ? `No steady state on this line at this load: ${none.join(", ")}. Their jobs pile up for as long as the run lasts, so they have no mean cost.`
    : "";
}

function addToSession(run) {
  const s = summarise(run.rows);
  const tr = el("tr");
  const line = LINES.find((l) => run.cell.startsWith(l.key));
  const cells = [line.name, "0." + run.cell.slice(-2), run.information === "committed" ? "queues and committed jobs" : "queues only",
                 run.policy === "own" ? "Your rule: " + run.spec.slice(4) : NAME[run.policy]];
  for (const text of cells) tr.append(el("td", "", text));
  tr.append(el("td", "n", String(run.rows.length)),
            el("td", "n", fmt(s.cost.mean, 2) + (s.cost.hw ? " ± " + fmt(s.cost.hw, 2) : "")),
            el("td", "n", fmt(s.lead.mean, 1)), el("td", "", run.stable ? "yes" : "no"));
  $("session").prepend(tr);
  $("session-section").hidden = false;
}

// ── drawing everything for the present choice ───────────────────────────────
let drawn = { cell: null, run: null };

function render() {
  const cell = cellName();
  const spec = specOf(state.policy, cell, state.information);
  const key = keyOf(cell, state.information, spec);
  const run = pending && pending.key === key && pending.rows.length
    ? { ...pending, partial: true }
    : latest.get(key) || null;
  const ref = REF.find((r) => r.cell === cell && r.information === state.information && r.policy === state.policy) || null;
  const c = CELLS[cell];
  const line = LINES.find((l) => l.key === state.line);
  $("line-caption").textContent = `${line.name} at a load of 0.${state.load.slice(1)}. `
    + (run && run.frames && run.frames.length ? "State of the line in the first replication." : "Run a policy to see the queues.");
  $("key-coming").hidden = state.information !== "committed";
  if (drawn.cell !== cell) buildLine(c);
  const framesOwner = run && run.frames && run.frames.length ? run : null;
  if (drawn.cell !== cell || drawn.run !== (framesOwner && framesOwner.frames)) {
    setReplay(framesOwner);
    drawChart(framesOwner);
  }
  drawn = { cell, run: framesOwner && framesOwner.frames };
  renderResult(cell, state.information, run, ref);
  renderRank(cell, state.information, run);
  $("run").disabled = engine !== "ready" || Boolean(pending) || (state.policy === "own" && !$("own").value.trim());
}

// ── the simulator ───────────────────────────────────────────────────────────
function setEngine(text, kind) {
  engine = kind;
  $("engine").textContent = text;
  $("engine").dataset.state = kind;
}

function message(text, kind = "") {
  $("message").textContent = text;
  $("message").dataset.kind = kind;
}

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.onerror = (event) => {
  setEngine("Python could not be loaded in this browser, so runs are not possible here. The reference results still work.", "failed");
  message(event.message || "", "error");
  pending = null;
  render();
};
worker.onmessage = (event) => {
  const m = event.data;
  if (m.type === "status") {
    setEngine(`${m.text} (step ${m.step} of 3). The reference results below are ready now.`, "loading");
  } else if (m.type === "ready") {
    setEngine("Ready to run in this browser.", "ready");
    $("versions").textContent = `Python ${m.versions.python}, NumPy ${m.versions.numpy}, SimPy ${m.versions.simpy}, `
      + `Gymnasium ${m.versions.gymnasium}, Pyodide ${m.pyodide}`;
    render();
  } else if (m.type === "progress" && pending && m.id === pending.id) {
    pending.rows.push(m.row);
    if (m.frames) pending.frames = m.frames;
    $("progress").firstElementChild.style.width = (100 * m.done / m.of) + "%";
    message(`Replication ${m.done} of ${m.of} done.`);
    render();
  } else if (m.type === "result" && pending && m.id === pending.id) {
    const run = { ...m.result, policy: pending.policy, reps: m.result.rows.length };
    latest.set(pending.key, run);
    pending = null;
    $("progress").hidden = true;
    message(`Done in ${fmt(run.seconds, 1)} seconds.`);
    addToSession(run);
    render();
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches && replay.frames === run.frames) { replay.index = 0; play(); }
  } else if (m.type === "error") {
    const init = engine !== "ready";
    if (init) setEngine("Python could not be loaded, so runs are not possible here. The reference results still work.", "failed");
    message(init ? m.message : (pending && pending.policy === "own" ? "Your rule could not be run: " : "The run stopped: ") + m.message, "error");
    pending = null;
    $("progress").hidden = true;
    render();
  }
};

function startRun() {
  if (engine !== "ready" || pending) return;
  const cell = cellName();
  const spec = specOf(state.policy, cell, state.information);
  const reps = Number(document.querySelector('input[name="reps"]:checked').value);
  pending = { id: ++counter, key: keyOf(cell, state.information, spec), cell, spec, policy: state.policy,
              information: state.information, protocol: CELLS[cell].protocol, rows: [], frames: [] };
  $("progress").hidden = false;
  $("progress").firstElementChild.style.width = "0%";
  message(`Running replication 1 of ${reps}.`);
  worker.postMessage({ type: "run", id: pending.id, cell, spec, information: state.information, reps, frames: 400 });
  render();
}

// ── start ───────────────────────────────────────────────────────────────────
buildForm();
$("play").addEventListener("click", () => (replay.playing ? stop() : play()));
$("scrub").addEventListener("input", () => { stop(); replay.index = Number($("scrub").value); drawFrame(); });
let resizing = 0;
addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(() => drawChart(CHART.run), 150); });
$("wip").addEventListener("pointerdown", chartPointer);
$("wip").addEventListener("pointermove", (event) => { if (event.buttons || event.pointerType === "mouse") chartPointer(event); });
render();
worker.postMessage({ type: "init", config: { pyodide: PYODIDE, packages: PACKAGES, sources: new URL("./sources.json", location.href).href } });
