// A small, pure model of git's ideas for the Toolkit lessons. No DOM, no real git.
// It is a stand-in written for this page: real git has many more commands, and its ids look different.
//
// State (plain, deeply frozen objects; every operation returns a new one):
//   files    {path: text}   the working folder
//   index    {path: text}   the staging area (what the next commit would contain)
//   commits  {id: {id, parents, message, tree}}   tree is {path: text}
//   branches {name: id}     labels that point at a commit
//   head     {branch: name} | {detached: id}
//   tags     {name: id}
//   conflict null           (set by the merge operations in part 2)
//   remote   null | State   a second repository (part 2)
//   tracking {name: id}     remote-tracking labels such as origin/main (part 2)
//
// Every operation is op(state, ...args) -> {state, command, error?}. `command` is the real git
// command the button stands for. On error, `state` is the input state unchanged (same object).

const freeze = o => {
  if (o && typeof o === 'object' && !Object.isFrozen(o)) {
    Object.freeze(o);
    for (const k of Object.keys(o)) freeze(o[k]);
  }
  return o;
};
const make = (s, patch) => freeze({...s, ...patch});
const ok = (state, command) => Object.freeze({state, command});
const fail = (state, command, error) => Object.freeze({state, command, error});
const sortedKeys = o => Object.keys(o).sort();

// ---- ids -----------------------------------------------------------------------------------
// Commit id: 7 lowercase hex characters from the FNV-1a 32-bit hash (offset 2166136261, prime
// 16777619, over the UTF-8 bytes) of the serialised commit: the parent ids, the message, then
// every path and its text in path order. Real git uses SHA-1 over a different layout (and adds
// author and time), so ids here are deterministic and content-addressed but never match real ones.
function fnv1a(str) {
  let h = 0x811c9dc5;
  for (const b of new TextEncoder().encode(str)) {
    h ^= b;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}
export function shortId(parents, message, tree) {
  const body = sortedKeys(tree).map(p => `${p}\0${tree[p]}\n`).join('');
  const text = `parents ${parents.join(',')}\nmessage ${message}\n${body}`;
  return fnv1a(text).toString(16).padStart(8, '0').slice(0, 7);
}

// ---- lines, diff, three-way merge ------------------------------------------------------------
const splitLines = t => {
  if (t === '' || t == null) return [];
  const l = t.split('\n');
  if (l[l.length - 1] === '') l.pop();
  return l;
};
const joinLines = l => (l.length ? l.join('\n') + '\n' : '');

// Longest common subsequence of two line arrays: ascending index pairs [i, j].
function lcsPairs(a, b) {
  const n = a.length, m = b.length;
  const L = Array.from({length: n + 1}, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const pairs = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { pairs.push([i, j]); i++; j++; }
    else if (L[i + 1][j] >= L[i][j + 1]) i++;
    else j++;
  }
  return pairs;
}

// Line diff of two texts: [{kind: 'same'|'del'|'add', text, aLine?, bLine?}] (line numbers from 1).
// Within a changed block removed lines come before added ones.
export function diff(aText, bText) {
  const a = splitLines(aText), b = splitLines(bText);
  const out = [];
  let i = 0, j = 0;
  const flush = (ei, ej) => {
    while (i < ei) { out.push({kind: 'del', text: a[i], aLine: i + 1}); i++; }
    while (j < ej) { out.push({kind: 'add', text: b[j], bLine: j + 1}); j++; }
  };
  for (const [pi, pj] of lcsPairs(a, b)) {
    flush(pi, pj);
    out.push({kind: 'same', text: a[i], aLine: i + 1, bLine: j + 1});
    i++; j++;
  }
  flush(a.length, b.length);
  return out.map(Object.freeze);
}

// Line-level three-way merge (the idea behind `git merge` and `git revert`). Lines that neither
// side changed anchor the merge; between anchors, a change on one side wins, identical changes
// agree, and different changes to the same stretch conflict. Changes on adjacent lines share a
// stretch, so they conflict, as they do in git. Conflicts are written with git's markers.
// Texts are treated as lines; the result ends with one newline unless it is empty.
export function merge3(base, ours, theirs, labels = {}) {
  const ourName = labels.ours ?? 'HEAD', theirName = labels.theirs ?? 'theirs';
  const B = splitLines(base), O = splitLines(ours), T = splitLines(theirs);
  const mo = new Map(lcsPairs(B, O)), mt = new Map(lcsPairs(B, T));
  const anchors = [];
  for (let i = 0; i < B.length; i++) if (mo.has(i) && mt.has(i)) anchors.push([i, mo.get(i), mt.get(i)]);
  anchors.push([B.length, O.length, T.length]);
  const out = [];
  let conflicts = 0, pb = 0, po = 0, pt = 0;
  const same = (x, y) => x.length === y.length && x.every((v, k) => v === y[k]);
  for (const [bi, oi, ti] of anchors) {
    const cb = B.slice(pb, bi), co = O.slice(po, oi), ct = T.slice(pt, ti);
    if (same(co, cb)) out.push(...ct);
    else if (same(ct, cb) || same(co, ct)) out.push(...co);
    else {
      conflicts++;
      out.push(`<<<<<<< ${ourName}`, ...co, '=======', ...ct, `>>>>>>> ${theirName}`);
    }
    if (bi < B.length) out.push(B[bi]);
    pb = bi + 1; po = oi + 1; pt = ti + 1;
  }
  return Object.freeze({text: joinLines(out), conflicts, clean: conflicts === 0});
}

// ---- .gitignore ------------------------------------------------------------------------------
// Only two kinds of line are understood: an exact file name ("marks-export.csv", matched against
// the whole path or just the file's name) and a folder ("__pycache__/", matched at any depth).
// No wildcards, negation or comments beyond lines starting with "#".
function ignoredPaths(files) {
  const rules = splitLines(files['.gitignore'] ?? '').map(l => l.trim()).filter(l => l && !l.startsWith('#'));
  return path => rules.some(r => {
    if (r.endsWith('/')) return path.startsWith(r) || path.includes('/' + r);
    return path === r || path.split('/').pop() === r;
  });
}

// ---- helpers over state ----------------------------------------------------------------------
const headId = s => ('branch' in s.head ? s.branches[s.head.branch] : s.head.detached) ?? null;
const treeOf = (s, id) => (id ? s.commits[id].tree : {});
const headTree = s => treeOf(s, headId(s));
const sameMap = (a, b) => {
  const ka = Object.keys(a);
  return ka.length === Object.keys(b).length && ka.every(k => b[k] === a[k]);
};

// Branch name, tag name, full id or a unique id prefix -> commit id (or null).
export function resolveRef(s, ref) {
  if (ref === 'HEAD') return headId(s);
  if (Object.hasOwn(s.branches, ref)) return s.branches[ref];
  if (Object.hasOwn(s.tags, ref)) return s.tags[ref];
  if (Object.hasOwn(s.commits, ref)) return ref;
  const hits = Object.keys(s.commits).filter(id => id.startsWith(ref));
  return ref && hits.length === 1 ? hits[0] : null;
}

// Every commit reachable from `id` (itself included).
function ancestors(s, id) {
  const seen = new Set(), stack = id ? [id] : [];
  while (stack.length) {
    const c = stack.pop();
    if (seen.has(c)) continue;
    seen.add(c);
    stack.push(...s.commits[c].parents);
  }
  return seen;
}

// ---- operations ------------------------------------------------------------------------------
export function init(files = {}) {
  return ok(freeze({
    files: {...files}, index: {}, commits: {}, branches: {}, head: {branch: 'main'},
    tags: {}, conflict: null, remote: null, tracking: {},
  }), 'git init');
}

// Not a git command: the reader editing a file in their editor. text === null deletes the file.
export function edit(s, path, text) {
  const files = {...s.files};
  if (text === null) delete files[path]; else files[path] = text;
  return ok(make(s, {files}), '');
}

export function status(s) {
  const ignored = ignoredPaths(s.files);
  const head = headTree(s);
  const staged = sortedKeys({...head, ...s.index}).filter(p => head[p] !== s.index[p]);
  const changed = Object.keys(s.index).filter(p => s.files[p] !== s.index[p]).sort();
  const untracked = Object.keys(s.files).filter(p => !(p in s.index) && !ignored(p)).sort();
  return Object.freeze({staged, changed, untracked});
}

export function add(s, paths) {
  const list = Array.isArray(paths) ? paths : [paths];
  const command = `git add ${list.join(' ')}`;
  const ignored = ignoredPaths(s.files);
  const index = {...s.index};
  const stage = p => { if (p in s.files) index[p] = s.files[p]; else delete index[p]; };
  for (const p of list) {
    if (p === '.') {
      for (const f of Object.keys(s.files)) if (f in s.index || !ignored(f)) stage(f);
      for (const f of Object.keys(s.index)) if (!(f in s.files)) stage(f);
    } else if (!(p in s.files) && !(p in s.index)) {
      return fail(s, command, `pathspec '${p}' did not match any files`);
    } else if (!(p in s.index) && ignored(p)) {
      return fail(s, command, 'ignored by .gitignore');
    } else stage(p);
  }
  return ok(make(s, {index}), command);
}

export function commit(s, message) {
  const command = `git commit -m "${message}"`;
  const head = headId(s);
  if (sameMap(s.index, headTree(s))) return fail(s, command, 'nothing to commit');
  const parents = head ? [head] : [];
  const tree = {...s.index};
  const id = shortId(parents, message, tree);
  const commits = {...s.commits, [id]: {id, parents, message, tree}};
  if ('branch' in s.head) {
    return ok(make(s, {commits, branches: {...s.branches, [s.head.branch]: id}}), command);
  }
  return ok(make(s, {commits, head: {detached: id}}), command);
}

// Newest first. With merges, a commit always comes before its parents; ties go by id.
export function log(s, ref) {
  const start = ref === undefined ? headId(s) : resolveRef(s, ref);
  if (!start) return [];
  const all = [...ancestors(s, start)];
  const depth = {};
  const gen = id => depth[id] ??= 1 + Math.max(0, ...s.commits[id].parents.map(gen));
  all.forEach(gen);
  return all.sort((x, y) => depth[y] - depth[x] || (x < y ? -1 : 1)).map(id => s.commits[id]);
}

// Undo an unsaved edit (back to the staged copy), or with {staged: true} unstage (back to the last commit).
export function restore(s, path, {staged = false} = {}) {
  const command = `git restore ${staged ? '--staged ' : ''}${path}`;
  if (staged) {
    const head = headTree(s);
    if (!(path in s.index) && !(path in head)) return fail(s, command, `pathspec '${path}' did not match any files known to git`);
    const index = {...s.index};
    if (path in head) index[path] = head[path]; else delete index[path];
    return ok(make(s, {index}), command);
  }
  if (!(path in s.index)) return fail(s, command, `pathspec '${path}' did not match any files known to git`);
  return ok(make(s, {files: {...s.files, [path]: s.index[path]}}), command);
}

const LOST = 'your changes would be lost: commit or restore them first';

// Move HEAD to `targetId`, updating the folder and staging area like git does: only files that
// differ between the two commits change; refuse when that would overwrite unsaved work.
function moveTo(s, targetId, newHead, command) {
  const from = headTree(s), to = treeOf(s, targetId);
  const files = {...s.files}, index = {...s.index};
  for (const p of new Set([...Object.keys(from), ...Object.keys(to)])) {
    if (from[p] === to[p]) continue;
    const tracked = p in from;
    const dirty = tracked ? (s.files[p] !== from[p] || s.index[p] !== from[p])
      : (p in s.index || (p in s.files && s.files[p] !== to[p]));
    if (dirty) return fail(s, command, LOST);
    if (p in to) { files[p] = to[p]; index[p] = to[p]; } else { delete files[p]; delete index[p]; }
  }
  return ok(make(s, {files, index, head: newHead}), command);
}

export function checkout(s, idOrBranch) {
  const command = `git checkout ${idOrBranch}`;
  if (Object.hasOwn(s.branches, idOrBranch)) {
    if ('branch' in s.head && s.head.branch === idOrBranch) return ok(s, command);
    return moveTo(s, s.branches[idOrBranch], {branch: idOrBranch}, command);
  }
  const id = resolveRef(s, idOrBranch);
  if (!id) return fail(s, command, `pathspec '${idOrBranch}' did not match any file(s) known to git`);
  if ('detached' in s.head && s.head.detached === id) return ok(s, command);
  return moveTo(s, id, {detached: id}, command);
}

export function switchTo(s, name, {create = false} = {}) {
  const command = `git switch ${create ? '-c ' : ''}${name}`;
  if (create) {
    if (Object.hasOwn(s.branches, name)) return fail(s, command, `a branch named '${name}' already exists`);
    const id = headId(s);
    if (!id) return ok(make(s, {head: {branch: name}}), command);
    return ok(make(s, {branches: {...s.branches, [name]: id}, head: {branch: name}}), command);
  }
  if (!Object.hasOwn(s.branches, name)) return fail(s, command, `invalid reference: ${name}`);
  if ('branch' in s.head && s.head.branch === name) return ok(s, command);
  return moveTo(s, s.branches[name], {branch: name}, command);
}

export function branch(s, name) {
  const command = `git branch ${name}`;
  if (Object.hasOwn(s.branches, name)) return fail(s, command, `a branch named '${name}' already exists`);
  const id = headId(s);
  if (!id) return fail(s, command, 'no commits yet: commit first');
  return ok(make(s, {branches: {...s.branches, [name]: id}}), command);
}

// `git branch -d`: refuses when the branch has commits HEAD does not (use {force: true} for -D).
export function deleteBranch(s, name, {force = false} = {}) {
  const command = `git branch ${force ? '-D' : '-d'} ${name}`;
  if (!Object.hasOwn(s.branches, name)) return fail(s, command, `branch '${name}' not found`);
  if ('branch' in s.head && s.head.branch === name) return fail(s, command, `cannot delete branch '${name}': it is checked out`);
  if (!force && !ancestors(s, headId(s)).has(s.branches[name])) {
    return fail(s, command, `the branch '${name}' is not fully merged`);
  }
  const branches = {...s.branches};
  delete branches[name];
  return ok(make(s, {branches}), command);
}

export function tag(s, name) {
  const command = `git tag ${name}`;
  if (Object.hasOwn(s.tags, name)) return fail(s, command, `tag '${name}' already exists`);
  const id = headId(s);
  if (!id) return fail(s, command, 'no commits yet: commit first');
  return ok(make(s, {tags: {...s.tags, [name]: id}}), command);
}

// A new commit that undoes commit `id`: the inverse of its change, applied to HEAD with the
// same three-way merge as `merge` (base = the commit, ours = HEAD, theirs = the commit's parent).
export function revert(s, id) {
  const command = `git revert ${id}`;
  const target = resolveRef(s, id);
  if (!target) return fail(s, command, `bad revision '${id}'`);
  const c = s.commits[target];
  if (c.parents.length > 1) return fail(s, command, `commit ${target} is a merge but no -m option was given`);
  const head = headId(s);
  const ours = headTree(s);
  if (!sameMap(s.index, ours) || Object.keys(ours).some(p => s.files[p] !== ours[p])) {
    return fail(s, command, 'your local changes would be overwritten by revert: commit or restore them first');
  }
  const theirs = treeOf(s, c.parents[0] ?? null);
  const tree = {};
  for (const p of sortedKeys({...c.tree, ...ours, ...theirs})) {
    const b = c.tree[p], o = ours[p], t = theirs[p];
    let text;
    if (o === t) text = o;
    else if (b === o) text = t;
    else if (b === t) text = o;
    else if (b === undefined || o === undefined || t === undefined) {
      return fail(s, command, `could not revert ${target}: conflict in ${p}`);
    } else {
      const m = merge3(b, o, t);
      if (!m.clean) return fail(s, command, `could not revert ${target}: conflict in ${p}`);
      text = m.text;
    }
    if (text !== undefined) tree[p] = text;
  }
  const message = `Revert "${c.message}"`;
  const parents = [head];
  const nid = shortId(parents, message, tree);
  const commits = {...s.commits, [nid]: {id: nid, parents, message, tree}};
  const files = {...s.files};
  for (const p of Object.keys(ours)) if (!(p in tree)) delete files[p];
  Object.assign(files, tree);
  const patch = {commits, files, index: {...tree}};
  if ('branch' in s.head) patch.branches = {...s.branches, [s.head.branch]: nid};
  else patch.head = {detached: nid};
  return ok(make(s, patch), command);
}
