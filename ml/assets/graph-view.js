// Toolkit: Git view parts: the commit graph, the working / staged / committed columns, the diff
// and the pipeline strip. The pure parts (layoutGraph, fileColumns, diffRowsView, pipelineView) are
// tested in Node; the DOM is only touched inside the create/render functions. All text goes in
// with textContent. Signs and words carry every meaning; colour is secondary.
import {el} from './plot.js';
import {_makeScheduler} from './trace-view.js';

// ---- pure: the graph layout -----------------------------------------------------------------

export const GEO = Object.freeze({
  STEP: 30,       // px between commits (one generation)
  PAD_X: 14,
  PAD_Y: 8,
  R: 6,           // node radius
  LABEL_H: 20,    // one label row
  LANE_GAP: 20,
  CHAR_W: 6.6,    // estimated width of one 11px mono character
  LABEL_PAD: 12,
  MAX_WIDTH: 328, // fallback: a .stage's content width at 390px (14px padding + 1px border each side)
});

const labelWidth = (t) => Math.ceil(t.length * GEO.CHAR_W + GEO.LABEL_PAD);

function headId(s) {
  return s.head && s.head.detached ? s.head.detached : (s.head && s.head.branch ? s.branches[s.head.branch] : undefined);
}

// Nodes (oldest left, lanes by branch), edges (from a parent to its child) and the size of the
// drawing. Lane 0 is main; each other branch, in name order, gets the next lane for the commits
// only it reaches. A lane is always one first-parent chain, so its commits never share a column.
// A node's `labels` are its branch names (the HEAD one reads "HEAD → name"), tags and origin/main;
// `rows[i]` is the row of label i, stacked so that no two labels overlap; lane 0 stacks its labels
// above its nodes, every other lane below.
export function layoutGraph(s, {maxWidth = GEO.MAX_WIDTH} = {}) {
  const commits = s.commits || {};
  const refs = [];
  const names = Object.keys(s.branches || {}).sort((a, b) => (a === 'main' ? -1 : b === 'main' ? 1 : a < b ? -1 : 1));
  for (const n of names) refs.push(s.branches[n]);
  const hid = headId(s);
  if (hid) refs.push(hid);
  for (const n of Object.keys(s.tags || {}).sort()) refs.push(s.tags[n]);
  const tracked = s.tracking && s.tracking.main;
  if (tracked) refs.push(tracked);
  const tips = refs.filter((id) => commits[id]);

  const reach = new Set();
  const stack = [...tips];
  while (stack.length) {
    const id = stack.pop();
    if (reach.has(id) || !commits[id]) continue;
    reach.add(id);
    stack.push(...commits[id].parents);
  }
  const depth = {};
  const gen = (id) => (depth[id] ??= 1 + Math.max(0, ...commits[id].parents.filter((p) => commits[p]).map(gen)));
  reach.forEach(gen);

  const lane = {};
  let lanes = 0;
  const walk = (tip) => {
    let id = tip;
    let n = -1;
    while (id && commits[id] && !(id in lane)) {
      if (n < 0) n = lanes++;
      lane[id] = n;
      id = commits[id].parents[0];
    }
  };
  for (const t of tips) walk(t);
  // Commits only reached through a second parent: highest first, each chain on a lane of its own.
  for (;;) {
    const left = [...reach].filter((id) => !(id in lane)).sort((a, b) => depth[b] - depth[a] || (a < b ? -1 : 1));
    if (!left.length) break;
    walk(left[0]);
  }

  const labelsOf = {};
  const put = (id, text) => { if (commits[id]) (labelsOf[id] ||= []).push(text); };
  const headBranch = s.head && s.head.branch;
  for (const n of names) put(s.branches[n], n === headBranch ? `HEAD → ${n}` : n);
  if (s.head && s.head.detached) put(s.head.detached, 'HEAD');
  for (const n of Object.keys(s.tags || {}).sort()) put(s.tags[n], `tag ${n}`);
  if (tracked) put(tracked, 'origin/main');

  const order = [...reach].sort((a, b) => depth[a] - depth[b] || lane[a] - lane[b] || (a < b ? -1 : 1));
  const nodes = order.map((id) => ({
    id, lane: lane[id], x: GEO.PAD_X + (depth[id] - 1) * GEO.STEP,
    labels: labelsOf[id] || [], rows: [], head: id === hid,
    message: commits[id].message,
  }));

  // Label rows per lane, left to right: a label takes the lowest rows free at its node.
  const laneRows = Array.from({length: lanes}, () => 0);
  let right = 0;
  for (let l = 0; l < lanes; l++) {
    const ends = [];
    for (const nd of nodes.filter((m) => m.lane === l)) {
      const k = nd.labels.length;
      if (!k) continue;
      const left = nd.x - GEO.LABEL_PAD / 2;
      const w = Math.max(...nd.labels.map(labelWidth));
      let r0 = 0;
      while (!Array.from({length: k}, (_, j) => (ends[r0 + j] ?? -Infinity) <= left).every(Boolean)) r0++;
      for (let j = 0; j < k; j++) { ends[r0 + j] = left + w; nd.rows.push(r0 + j); }
      right = Math.max(right, left + w);
    }
    laneRows[l] = ends.length;
  }

  // Vertical positions: lane 0 has its labels above it, the others below.
  let cursor = GEO.PAD_Y;
  const laneY = [];
  for (let l = 0; l < lanes; l++) {
    const rows = laneRows[l] * GEO.LABEL_H;
    if (l === 0) {
      laneY[l] = cursor + rows + GEO.R + 4;
      cursor = laneY[l] + GEO.R + GEO.LANE_GAP;
    } else {
      laneY[l] = cursor + GEO.R;
      cursor = laneY[l] + GEO.R + (rows ? rows + 4 : 0) + GEO.LANE_GAP;
    }
  }
  for (const nd of nodes) {
    nd.y = laneY[nd.lane];
    nd.labelY = nd.rows.map((r) => (nd.lane === 0
      ? nd.y - GEO.R - 4 - r * GEO.LABEL_H - GEO.LABEL_H / 2
      : nd.y + GEO.R + 4 + r * GEO.LABEL_H + GEO.LABEL_H / 2));
  }
  const edges = [];
  for (const id of order) for (const p of commits[id].parents) if (reach.has(p)) edges.push({from: p, to: id});

  const last = nodes.length ? Math.max(...nodes.map((n) => n.x)) + GEO.R : 0;
  const width = nodes.length ? Math.ceil(Math.max(last, right) + GEO.PAD_X) : 0;
  const height = nodes.length ? Math.ceil(cursor - GEO.LANE_GAP + GEO.PAD_Y) : 0;
  return {nodes, edges, width, height, lanes, scroll: width > maxWidth};
}

// ---- pure: files, diff, pipeline -------------------------------------------------------------

// The three columns of a repository: what is on disk now (working), what the next commit will
// hold (staged) and what the last commit holds (committed). Each row is {path, word}.
export function fileColumns(s, st) {
  const status = st || {staged: [], changed: [], untracked: [], conflicted: []};
  const hid = headId(s);
  const head = (hid && s.commits[hid] && s.commits[hid].tree) || {};
  const index = s.index || {};
  const files = s.files || {};
  const paths = [...new Set([...Object.keys(files), ...Object.keys(index)])].sort();
  const working = paths.map((path) => {
    let word = 'unchanged';
    if (status.conflicted.includes(path)) word = 'conflict';
    else if (status.untracked.includes(path)) word = 'untracked';
    else if (!(path in index) && path in files) word = 'ignored';
    else if (status.changed.includes(path)) word = path in files ? 'changed' : 'deleted';
    return {path, word};
  });
  const staged = status.staged.map((path) => ({
    path, word: !(path in head) ? 'new' : !(path in index) ? 'deleted' : 'modified',
  }));
  const committed = Object.keys(head).sort().map((path) => ({path, word: 'saved'}));
  return {working, staged, committed, headId: hid || null};
}

export const SIGNS = Object.freeze({del: '−', add: '+', same: ' '});
const SIGN_WORDS = {del: 'removed', add: 'added', same: 'unchanged'};

// Diff rows as the view draws them: a sign column first, so colour is never the only cue.
export function diffRowsView(rows) {
  return rows.map((r) => ({
    kind: r.kind, sign: SIGNS[r.kind], word: SIGN_WORDS[r.kind], text: r.text,
    aLine: r.aLine, bLine: r.bLine,
  }));
}

const STEP_MARK = {
  success: {mark: '✓', word: 'passed'},
  failure: {mark: '✗', word: 'failed'},
  skipped: {mark: '–', word: 'skipped'},
  running: {mark: '…', word: 'running'},
  waiting: {mark: '…', word: 'waiting'},
};
export const markFor = (status) => STEP_MARK[status] || STEP_MARK.waiting;

// The pipeline as flat data: jobs with their steps, each carrying a mark and a word. With
// `shown` (a count of steps revealed, in order across all jobs) later steps read "waiting" and the
// next one "running", so a run can be played one step at a time.
export function pipelineView(run, shown = Infinity) {
  let n = 0;
  return run.jobs.map((job) => {
    const steps = job.steps.map((st) => {
      const i = n++;
      const status = i < shown ? st.status : i === shown ? 'running' : 'waiting';
      return {name: st.name, status, ...markFor(status)};
    });
    const done = steps.every((x) => x.status !== 'running' && x.status !== 'waiting');
    const status = done ? job.status : 'waiting';
    return {name: job.name, status, ...markFor(done ? job.status : steps.some((x) => x.status === 'running') ? 'running' : 'waiting'), steps};
  });
}

export const pipelineSize = (run) => run.jobs.reduce((n, j) => n + j.steps.length, 0);

// ---- DOM -------------------------------------------------------------------------------------

const mk = (doc, tag, cls, text) => {
  const n = doc.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};

// Up/down (and Home/End) move focus along a group of focusable rows; one row holds tabindex 0.
function rove(items, from, key) {
  const k = {ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1}[key];
  let to = from;
  if (k) to = Math.max(0, Math.min(items.length - 1, from + k));
  else if (key === 'Home') to = 0;
  else if (key === 'End') to = items.length - 1;
  else return -1;
  items.forEach((n, i) => n.setAttribute('tabindex', i === to ? '0' : '-1'));
  items[to].focus();
  return to;
}

function bindRows(host, rows, onPick) {
  const items = [...rows];
  items.forEach((n, i) => {
    n.setAttribute('tabindex', i === 0 ? '0' : '-1');
    n.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); if (onPick) onPick(i); return; }
      const to = rove(items, i, e.key);
      if (to >= 0) e.preventDefault(); // arrows only move focus; Enter, Space and a click pick
    });
    n.addEventListener('click', () => {
      items.forEach((m, j) => m.setAttribute('tabindex', j === i ? '0' : '-1'));
      if (onPick) onPick(i);
    });
  });
}

// renderDiff(container, rows, {label}): rows are git.js diff() rows. Replaces the container's content.
// Each row is: sign (− + or blank), old line number, new line number, text. Rows can take focus and
// move with the arrow keys.
export function renderDiff(container, rows, {label = 'Changes'} = {}) {
  const doc = container.ownerDocument;
  const list = mk(doc, 'ol', 'gd');
  list.setAttribute('aria-label', label);
  const lis = diffRowsView(rows).map((r) => {
    const li = mk(doc, 'li', `gd-row gd-${r.kind}`);
    li.append(
      mk(doc, 'span', 'gd-sign', r.sign),
      mk(doc, 'span', 'gd-num', r.aLine === undefined ? '' : String(r.aLine)),
      mk(doc, 'span', 'gd-num', r.bLine === undefined ? '' : String(r.bLine)),
      mk(doc, 'span', 'gd-text', r.text),
      mk(doc, 'span', 'gd-sr', ` (${r.word})`),
    );
    list.append(li);
    return li;
  });
  if (!lis.length) list.append(mk(doc, 'li', 'gd-empty', 'No changes.'));
  else bindRows(list, lis);
  container.replaceChildren(list);
  return list;
}

// renderFiles(container, state, {status, onSelect}): the three columns with a status word on every
// row. `status` is git.js status(state). onSelect(path, column) on a click or Enter.
export function renderFiles(container, s, {status, onSelect} = {}) {
  const doc = container.ownerDocument;
  const cols = fileColumns(s, status);
  const wrap = mk(doc, 'div', 'gf');
  const defs = [
    ['working', 'Working folder', cols.working],
    ['staged', 'Staged for the next commit', cols.staged],
    ['committed', cols.headId ? `Last commit ${cols.headId}` : 'Last commit', cols.committed],
  ];
  for (const [key, title, rows] of defs) {
    const col = mk(doc, 'section', `gf-col gf-${key}`);
    col.append(mk(doc, 'h4', 'gf-title', title));
    const ul = mk(doc, 'ul', 'gf-list');
    ul.setAttribute('aria-label', title);
    const items = rows.map((r) => {
      const li = mk(doc, 'li', `gf-row gf-w-${r.word}`);
      li.append(mk(doc, 'span', 'gf-path', r.path), mk(doc, 'span', 'gf-word', r.word));
      ul.append(li);
      return li;
    });
    if (!items.length) ul.append(mk(doc, 'li', 'gf-empty', 'Nothing here.'));
    else bindRows(ul, items, onSelect ? (i) => onSelect(rows[i].path, key) : undefined);
    col.append(ul);
    wrap.append(col);
  }
  container.replaceChildren(wrap);
  return cols;
}

// renderPipeline(container, run, {animate, reduced, interval}) → {stop}. Each step carries a mark
// (✓ passed, ✗ failed, – skipped, … waiting) and its word. With animate the steps appear one at a
// time; reduced motion shows the finished run at once.
export function renderPipeline(container, run, {animate = false, reduced = false, interval = 450} = {}) {
  const doc = container.ownerDocument;
  const total = pipelineSize(run);
  const sched = _makeScheduler();
  const paint = (shown) => {
    const wrap = mk(doc, 'ol', 'gp');
    wrap.setAttribute('aria-label', 'Pipeline');
    for (const job of pipelineView(run, shown)) {
      const li = mk(doc, 'li', `gp-job gp-${job.status}`);
      const head = mk(doc, 'p', 'gp-jobhead');
      head.append(mk(doc, 'span', 'gp-mark', job.mark), mk(doc, 'strong', 'gp-name', job.name), mk(doc, 'span', 'gp-word', job.word));
      const steps = mk(doc, 'ul', 'gp-steps');
      for (const st of job.steps) {
        const row = mk(doc, 'li', `gp-step gp-${st.status}`);
        row.append(mk(doc, 'span', 'gp-mark', st.mark), mk(doc, 'span', 'gp-stepname', st.name), mk(doc, 'span', 'gp-word', st.word));
        steps.append(row);
      }
      li.append(head, steps);
      wrap.append(li);
    }
    const out = mk(doc, 'p', `gp-result gp-${shown >= total ? run.status : 'waiting'}`);
    const m = markFor(shown >= total ? run.status : 'running');
    out.textContent = shown >= total ? `${m.mark} Run ${m.word}` : `${m.mark} Run in progress`;
    wrap.append(out);
    container.replaceChildren(wrap);
  };
  if (!animate) { paint(Infinity); return {stop() {}}; }
  paint(0);
  sched.start(total + 1, {reduced, interval}, (i) => paint(i), null);
  return {stop() { sched.cancel(); }};
}

// createGraphView(container, {onSelect, label}) → {draw(state, {highlight}), select(id), stop()}
// The graph is an SVG listbox: each commit is an option that can take focus (one holds tabindex 0).
// Arrow keys move to the next or previous commit (oldest left) and mark it (focus + aria-selected);
// Enter, Space and a click call onSelect(id). A redraw keeps focus on the kept commit. The box (overflow-x auto in CSS) scrolls sideways when the drawing is wider than it.
export function createGraphView(container, {onSelect, label = 'Commit graph'} = {}) {
  const doc = container.ownerDocument;
  const box = mk(doc, 'div', 'gv');
  // Plain visible text, not a live region: each stage announces its own summary, and the focused
  // commit's own label is read on focus, so a live readout would only repeat them.
  const readout = mk(doc, 'p', 'gv-readout');
  container.append(box, readout);
  let layout = null;
  let optionNodes = [];
  let current = null;

  const textOf = (nd) => `Commit ${nd.id}: ${nd.message}${nd.labels.length ? `. ${nd.labels.join(', ')}` : ''}`;
  function mark(id, focus) {
    current = id;
    optionNodes.forEach((g, i) => {
      const on = layout.nodes[i].id === id;
      g.setAttribute('aria-selected', on ? 'true' : 'false');
      g.setAttribute('tabindex', on ? '0' : '-1');
      if (on && focus) g.focus();
    });
    const nd = layout.nodes.find((n) => n.id === id);
    readout.textContent = nd ? `${nd.id}  ${nd.message}` : '';
  }
  function pick(id, focus) {
    mark(id, focus);
    if (onSelect) onSelect(id);
  }

  function draw(s, {highlight} = {}) {
    const hadFocus = box.contains(doc.activeElement);
    layout = layoutGraph(s, {maxWidth: box.clientWidth || GEO.MAX_WIDTH});
    box.replaceChildren();
    if (!layout.nodes.length) {
      box.append(mk(doc, 'p', 'gv-empty', 'No commits yet.'));
      optionNodes = [];
      readout.textContent = '';
      return layout;
    }
    const svg = el('svg', {
      class: 'gv-svg', width: layout.width, height: layout.height,
      viewBox: `0 0 ${layout.width} ${layout.height}`, role: 'listbox', 'aria-label': label,
      'aria-orientation': 'horizontal',
    });
    const byId = Object.fromEntries(layout.nodes.map((n) => [n.id, n]));
    const eg = el('g', {class: 'gv-edges'}, svg);
    for (const e of layout.edges) {
      const a = byId[e.from];
      const b = byId[e.to];
      el('line', {class: `gv-edge gv-l${b.lane % 4}`, x1: a.x, y1: a.y, x2: b.x, y2: b.y}, eg);
    }
    const hi = new Set(Array.isArray(highlight) ? highlight : highlight ? [highlight] : []);
    optionNodes = layout.nodes.map((nd) => {
      const g = el('g', {
        class: `gv-node gv-l${nd.lane % 4}${nd.head ? ' gv-head' : ''}${hi.has(nd.id) ? ' gv-hi' : ''}`,
        role: 'option', 'aria-label': textOf(nd), 'aria-selected': 'false', tabindex: '-1',
        transform: `translate(${nd.x} ${nd.y})`,
      }, svg);
      el('title', {text: `${nd.id}: ${nd.message}`}, g);
      el('circle', {class: 'gv-hit', r: 12}, g);
      if (nd.head) el('circle', {class: 'gv-ring', r: GEO.R + 4}, g);
      el('circle', {class: 'gv-dot', r: GEO.R}, g);
      if (hi.has(nd.id)) el('path', {class: 'gv-tick', d: 'M-3 0 L-1 2 L3 -2'}, g);
      nd.labels.forEach((t, i) => {
        const w = labelWidth(t);
        const lg = el('g', {class: `gv-label${t.startsWith('HEAD') ? ' gv-label-head' : ''}`, transform: `translate(${-GEO.LABEL_PAD / 2} ${nd.labelY[i] - nd.y})`}, g);
        el('rect', {x: 0, y: -(GEO.LABEL_H - 4) / 2, width: w, height: GEO.LABEL_H - 4, rx: 4}, lg);
        el('text', {x: GEO.LABEL_PAD / 2, y: 4, text: t}, lg);
      });
      return g;
    });
    optionNodes.forEach((g, i) => {
      const id = layout.nodes[i].id;
      g.addEventListener('click', () => pick(id, true));
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(id, false); return; }
        const k = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1}[e.key];
        let to = i;
        if (k) to = Math.max(0, Math.min(optionNodes.length - 1, i + k));
        else if (e.key === 'Home') to = 0;
        else if (e.key === 'End') to = optionNodes.length - 1;
        else return;
        e.preventDefault();
        if (to !== i) mark(layout.nodes[to].id, true);
      });
    });
    box.append(svg);
    const keep = current && byId[current] ? current : (layout.nodes.find((n) => n.head) || layout.nodes[layout.nodes.length - 1]).id;
    mark(keep, hadFocus);
    if (layout.scroll) box.scrollLeft = box.scrollWidth; // the newest commits sit at the right
    return layout;
  }

  return {
    draw,
    select(id) { if (layout && layout.nodes.some((n) => n.id === id)) mark(id, false); },
    stop() {},
  };
}
