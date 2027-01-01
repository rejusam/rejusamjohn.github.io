// Entry point for every ML Explorer page:
// <script type="module" src="/ml/assets/ml.js"></script>

import { PATH, TOOLKIT, TOTAL_LIVE, mainDoneCount, toolkitDoneCount, lessonHref, startLink, firstNotDone } from './path.js';
import { createProgress, readMoved } from './progress.js';
import { initCoffee } from './coffee.js';
import { startLesson } from './engine.js';
import { initSearch } from './search.js';
import { initHubDemo } from './hub-demo.js';
import { prefersReducedMotion } from './plot.js';

const root = document.documentElement;
// js-flag.js normally sets this first; kept here in case a page lacks it.
root.classList.add('js');

const progress = createProgress();
const lessonMain = document.querySelector('main.lesson[data-lesson]');
const here = lessonMain ? lessonMain.dataset.lesson : null;

function make(tag, className, text) {
  const n = document.createElement(tag);
  if (className) n.className = className;
  if (text != null) n.textContent = text;
  return n;
}

// --- The path sidebar ---

let drawerClose = null;

function renderPath(nav) {
  const cap = make('p', 'ml-cap', 'The path');
  const levels = make('ol', 'ml-levels');

  for (const level of PATH) {
    const li = make('li', 'ml-level');
    if (level.lessons.some((l) => l.slug === here)) li.classList.add('is-here');

    const body = make('div', 'ml-level-body');

    // Each level folds away; the reader's own level starts open.
    const box = make('details', 'ml-fold');
    box.open = level.lessons.some((l) => l.slug === here);
    const summary = make('summary');
    const doneHere = level.lessons.filter((l) => progress.get(l.slug).done).length;
    const tally = make('span', 'ml-tally');
    const shown = make('span', null, `${doneHere}/${level.lessons.length}`);
    shown.setAttribute('aria-hidden', 'true');
    tally.append(shown, make('span', 'vh', `${doneHere} of ${level.lessons.length} done`));
    summary.append(make('span', 'ml-lt', level.name), tally);
    box.appendChild(summary);
    body.appendChild(box);
    const ul = make('ul', 'ml-lessons');
    for (const lesson of level.lessons) {
      const item = make('li');
      const a = make('a', null, lesson.title);
      a.href = lessonHref(lesson.slug);
      if (lesson.slug === here) a.setAttribute('aria-current', 'page');
      if (progress.get(lesson.slug).done) {
        a.classList.add('is-done');
        a.appendChild(make('span', 'vh', ' (done)'));
      }
      item.appendChild(a);
      ul.appendChild(item);
    }
    box.appendChild(ul);

    li.append(make('span', 'ml-lv', level.level), body);
    levels.appendChild(li);
  }

  // The Toolkit side track: one folded block after the levels.
  const tk = make('li', 'ml-level ml-toolkit');
  if (TOOLKIT.lessons.some((l) => l.slug === here)) tk.classList.add('is-here');
  const tkBody = make('div', 'ml-level-body');
  const tkBox = make('details', 'ml-fold');
  tkBox.open = TOOLKIT.lessons.some((l) => l.slug === here);
  const tkSummary = make('summary');
  const tkDone = toolkitDoneCount((s) => progress.get(s).done);
  const tkTally = make('span', 'ml-tally');
  const tkShown = make('span', null, `${tkDone}/${TOOLKIT.lessons.length}`);
  tkShown.setAttribute('aria-hidden', 'true');
  tkTally.append(tkShown, make('span', 'vh', `${tkDone} of ${TOOLKIT.lessons.length} done`));
  tkSummary.append(make('span', 'ml-lt', TOOLKIT.name), tkTally);
  tkBox.appendChild(tkSummary);
  const tkList = make('ul', 'ml-lessons');
  TOOLKIT.lessons.forEach((lesson, i) => {
    const item = make('li');
    const a = make('a');
    a.append(make('span', 'ml-tn', `${TOOLKIT.track}${i + 1}`), document.createTextNode(lesson.navTitle));
    a.href = lessonHref(lesson.slug);
    if (lesson.slug === here) a.setAttribute('aria-current', 'page');
    if (progress.get(lesson.slug).done) {
      a.classList.add('is-done');
      a.appendChild(make('span', 'vh', ' (done)'));
    }
    item.appendChild(a);
    tkList.appendChild(item);
  });
  tkBox.appendChild(tkList);
  tkBody.appendChild(tkBox);
  tk.append(make('span', 'ml-lv', TOOLKIT.track), tkBody);
  levels.appendChild(tk);

  nav.replaceChildren(...(drawerClose ? [drawerClose] : []), cap, levels);
}

// --- Top bar progress ---

function renderProgress(top) {
  let box = top.querySelector('.ml-progress');
  if (!box) {
    box = make('div', 'ml-progress');
    const label = make('span', 'ml-progress-label', 'Progress');
    const bar = make('span', 'ml-bar');
    bar.setAttribute('aria-hidden', 'true');
    bar.appendChild(make('i'));
    const count = make('span', 'ml-progress-count');
    box.append(label, bar, count);
    top.appendChild(box);
  }
  const done = mainDoneCount((slug) => progress.get(slug).done);
  box.querySelector('.ml-bar i').style.width = `${(done / TOTAL_LIVE) * 100}%`;
  const count = box.querySelector('.ml-progress-count');
  count.textContent = `${done} / ${TOTAL_LIVE}`;
  count.setAttribute('aria-label', `${done} of ${TOTAL_LIVE} lessons done`);
}

// --- The "Path" drawer on narrow screens ---

function initDrawer(top, nav) {
  if (!nav.id) nav.id = 'ml-path';
  const toggle = make('button', 'ml-path-toggle', 'Path');
  toggle.type = 'button';
  toggle.setAttribute('aria-controls', nav.id);
  toggle.setAttribute('aria-expanded', 'false');
  const brand = top.querySelector('.ml-brand');
  if (brand) brand.after(toggle);
  else top.prepend(toggle);

  // The drawer's own close button; the page behind it is inert while open.
  drawerClose = make('button', 'ml-path-close', 'Close');
  drawerClose.type = 'button';
  nav.prepend(drawerClose);
  const behind = () => [top, document.querySelector('main'), document.querySelector('.coffee-float')].filter(Boolean);

  const scrim = make('div', 'ml-scrim');
  scrim.hidden = true;
  document.body.appendChild(scrim);

  const narrow = window.matchMedia('(max-width: 760px)');

  const setOpen = (open, { restoreFocus = true } = {}) => {
    root.classList.toggle('path-open', open);
    toggle.setAttribute('aria-expanded', String(open));
    scrim.hidden = !open;
    for (const n of behind()) n.inert = open;
    if (open) {
      const first = nav.querySelector('summary, a');
      if (first) first.focus();
    } else if (restoreFocus) {
      toggle.focus();
    }
  };

  toggle.addEventListener('click', () => setOpen(!root.classList.contains('path-open')));
  scrim.addEventListener('click', () => setOpen(false));
  drawerClose.addEventListener('click', () => setOpen(false));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && root.classList.contains('path-open')) setOpen(false);
  });
  narrow.addEventListener('change', () => {
    if (!narrow.matches && root.classList.contains('path-open')) setOpen(false, { restoreFocus: false });
  });
}

// --- Lift the coffee cup above the sticky step bar on phones ---

function trackControlsHeight() {
  const controls = document.querySelector('main.lesson .stage .controls');
  if (!controls || !('ResizeObserver' in window)) return;
  const narrow = window.matchMedia('(max-width: 760px)');
  const update = () => {
    const h = narrow.matches && !lessonMain.classList.contains('stage-failed') ? controls.offsetHeight : 0;
    root.style.setProperty('--controls-h', `${h}px`);
  };
  new ResizeObserver(update).observe(controls);
  narrow.addEventListener('change', update);
  update();
}

// --- The landing page: ticks and a "Continue" link ---
// The path itself is static HTML, so it works without JS; this only adds
// what depends on the progress stored in this browser.

function initHub(list) {
  const isDone = (slug) => progress.get(slug).done;
  for (const a of list.querySelectorAll('a[data-slug]')) {
    if (!isDone(a.dataset.slug)) continue;
    const card = a.closest('.hub-lesson');
    if (card) {
      card.classList.add('is-done');
      const n = card.querySelector('.hub-n');
      if (n) n.appendChild(make('span', 'hub-done', 'Done'));
    }
    a.appendChild(make('span', 'vh', ' (done)'));
  }

  // Each level's head says how far the reader has got through it.
  for (const levelEl of list.querySelectorAll('.hub-level')) {
    const links = [...levelEl.querySelectorAll('a[data-slug]')];
    if (!links.length) continue;
    const done = links.filter((a) => isDone(a.dataset.slug)).length;
    const head = levelEl.querySelector('.hub-level-head');
    if (!head) continue;
    const tally = make('p', 'hub-tally');
    const bar = make('span', 'hub-tally-bar');
    bar.setAttribute('aria-hidden', 'true');
    const fill = make('i');
    fill.style.width = `${(done / links.length) * 100}%`;
    bar.appendChild(fill);
    tally.append(bar, make('span', null, `${done} of ${links.length} done`));
    head.appendChild(tally);
    if (done === links.length) levelEl.classList.add('is-complete');
  }

  // The next lesson along the path gets a marker.
  const next = firstNotDone(isDone);
  if (next) {
    const a = list.querySelector(`a[data-slug="${next.slug}"]`);
    const card = a && a.closest('.hub-lesson');
    if (card) {
      card.classList.add('is-next');
      const n = card.querySelector('.hub-n');
      if (n) n.appendChild(make('span', 'hub-next', 'Up next'));
    }
  }

  // Rewrite the existing start button in place, so nothing moves on load.
  const start = document.querySelector('.hub-start');
  if (start) {
    const { label, href } = startLink(isDone);
    start.textContent = label;
    start.href = href;
  }
}

// --- The landing page's Toolkit band: ticks and its own x / 7 count ---
// The main path's count never includes these lessons.

function initToolkitBand(band) {
  const isDone = (slug) => progress.get(slug).done;
  for (const a of band.querySelectorAll('a[data-tk-slug]')) {
    if (!isDone(a.dataset.tkSlug)) continue;
    a.classList.add('is-done');
    a.appendChild(make('span', 'vh', ' (done)'));
  }
  const count = band.querySelector('[data-tk-count]');
  if (count) {
    const done = toolkitDoneCount(isDone);
    const shown = make('span', null, `${done} / ${TOOLKIT.lessons.length}`);
    shown.setAttribute('aria-hidden', 'true');
    count.replaceChildren(shown, make('span', 'vh', `${done} of ${TOOLKIT.lessons.length} Toolkit lessons done`));
  }
}

// --- Progress from the site's earlier address ---
// Browsers keep saved data per address, so lessons finished before the move to
// reju.nz are fetched through the one page that still opens there. Runs before
// anything reads progress.

const EARLIER = 'https://rejusamjohn.pages.dev/ml/move/';

function initMove(sub) {
  const line = make('p', 'hub-sub hub-move');
  if (window.location.hash.startsWith('#progress=')) {
    const count = progress.merge(readMoved(window.location.hash));
    window.history.replaceState(null, '', `${window.location.pathname}#path`);
    progress.markMoved();
    line.setAttribute('role', 'status');
    sub.after(line);
    sub.closest('section').scrollIntoView();
    // Filled after it is on the page, so screen readers announce it.
    setTimeout(() => {
      line.textContent = count
        ? `Your progress is here, with ${count} ${count === 1 ? 'lesson' : 'lessons'} you had opened or finished.`
        : 'This browser has no saved progress at the earlier address.';
    }, 100);
  } else if (!progress.moved()) {
    const a = make('a', null, 'Bring your progress over');
    a.href = EARLIER;
    line.append('Started at the earlier address, rejusamjohn.pages.dev? ', a, '.');
    sub.after(line);
  }
}

// --- The site menu on phones (the same links as the home page) ---

function initSiteNav() {
  const toggle = document.querySelector('.site-toggle');
  const links = document.getElementById('site-links');
  if (!toggle || !links) return;
  const narrow = window.matchMedia('(max-width: 768px)');
  const setOpen = (open, { restoreFocus = true } = {}) => {
    root.classList.toggle('site-open', open);
    toggle.setAttribute('aria-expanded', String(open));
    if (open) {
      const first = links.querySelector('a');
      if (first) first.focus();
    } else if (restoreFocus) {
      toggle.focus();
    }
  };
  toggle.addEventListener('click', () => setOpen(!root.classList.contains('site-open')));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && root.classList.contains('site-open')) setOpen(false);
  });
  document.addEventListener('click', (e) => {
    if (!root.classList.contains('site-open')) return;
    if (toggle.contains(e.target) || links.contains(e.target)) return;
    setOpen(false, { restoreFocus: false });
  });
  narrow.addEventListener('change', () => {
    if (!narrow.matches && root.classList.contains('site-open')) setOpen(false, { restoreFocus: false });
  });
}

// --- Start ---

initSiteNav();

const pathSub = document.querySelector('.hub-path-sec > .hub-sub');
if (pathSub) initMove(pathSub);

const top = document.querySelector('header.ml-top');
const nav = document.querySelector('nav.ml-path');

if (nav) renderPath(nav);
if (top) renderProgress(top);
if (top && nav) initDrawer(top, nav);
if (top) initSearch(top, { isDone: (slug) => progress.get(slug).done, here });
initCoffee(document);

const hubPath = document.querySelector('ol.hub-path');
if (hubPath) initHub(hubPath);
const hubToolkit = document.querySelector('section.hub-toolkit');
if (hubToolkit) initToolkitBand(hubToolkit);
const hubDemo = document.querySelector('.hub-demo');
if (hubDemo) {
  try {
    initHubDemo(hubDemo, { reduced: prefersReducedMotion() });
  } catch (err) {
    console.error(err);
    hubDemo.hidden = true;
  }
}

if (lessonMain) {
  // The engine builds the controls synchronously, before it waits for
  // stage.js, so the bar height can be measured straight after the call.
  startLesson(lessonMain, {
    progress,
    reduced: prefersReducedMotion(),
    stageModuleUrl: new URL(`${lessonHref(here)}stage.js`, location.origin).href,
    onDone() {
      if (top) renderProgress(top);
      if (nav) renderPath(nav);
    },
  }).catch((err) => {
    console.error(err);
    lessonMain.classList.add('stage-failed');
  });
  trackControlsHeight();
}
