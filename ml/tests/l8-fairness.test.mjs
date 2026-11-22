import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  FAIR_BASE_A, FAIR_BASE_B, FAIR_N, FAIR_SEED, FAIR_THRESHOLD,
  makeGroups, groupRates, thresholdForFPR, baseRateFPR, reliabilityBins,
} from '../assets/practice.js';
import * as S from '../fairness/stage.js';
import * as M from '../assets/maths.js';

const html = readFileSync(new URL('../fairness/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../fairness/stage.js', import.meta.url), 'utf8');
const stepText = (n) => {
  const from = html.indexOf(`id="step-${n}"`);
  const to = n < 6 ? html.indexOf(`id="step-${n + 1}"`) : html.indexOf('<section class="quiz"');
  return html.slice(from, to);
};
const beforeFold = (part) => part.slice(0, part.includes('<details') ? part.indexOf('<details') : undefined);
const spansIn = (part) => [...part.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
const plainText = (part) => part.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
const SW = S.sweep();
const V = { ...S.pageValues(), ...S.seedValues(), ...S.sweepValues(SW) };
const D = S.stateAt(FAIR_BASE_A, FAIR_BASE_B);
const E = S.stateAt(S.EQUAL_BASE, S.EQUAL_BASE);
const LOW = S.stateAt(S.LOW_BASE, S.LOW_BASE);
const RUNS = S.seedResult();

test('one-threshold story: the rates differ, as step 2 says', () => {
  // The main story, against practice.js: one threshold gives group B a higher FPR, group A a higher FNR.
  const g = makeGroups({ baseA: FAIR_BASE_A, baseB: FAIR_BASE_B, n: FAIR_N, seed: FAIR_SEED });
  const a = groupRates(g.A.y, g.A.p, FAIR_THRESHOLD);
  const b = groupRates(g.B.y, g.B.p, FAIR_THRESHOLD);
  assert.equal(a.fpr.toFixed(3), '0.043');
  assert.deepEqual(D.A.one, a);
  assert.deepEqual(D.B.one, b);
  assert.deepEqual(D.A.y, g.A.y);
  assert.deepEqual(D.B.p, g.B.p);
  assert.deepEqual([V['one-fpr-a'], V['one-fpr-b'], V['one-fnr-a'], V['one-fnr-b']], ['0.043', '0.169', '0.661', '0.381']);
  assert.equal(V['fpr-ratio'], (b.fpr / a.fpr).toFixed(1));
  assert.equal(V['fpr-ratio'], '3.9');
  assert.equal(V['one-fnr-gap'], '0.280');
  assert.deepEqual([V['fails-a'], V['fails-b']], ['832', '1,638']);
  assert.equal(a.tp + a.fn, 832);
  // "B's passing students are flagged more often; A's failing students are missed more often."
  assert.ok(b.fpr > a.fpr && a.fnr > b.fnr);
  // The quiz's right answer, at every slider pair with different base rates (page seed):
  // the group with more fails has the higher FPR and the lower FNR.
  for (const x of S.BASES) {
    for (const y of S.BASES) {
      if (x === y) continue;
      const s = S.stateAt(x, y);
      const [hi, lo] = y > x ? [s.B.one, s.A.one] : [s.A.one, s.B.one];
      assert.ok(hi.fpr > lo.fpr && hi.fnr < lo.fnr, `${x} ${y}`);
    }
  }
  // Over the seeds (step 2's fold).
  assert.equal(V['seed-one-order'], '20');
  assert.deepEqual([V['seed-fpr-gap-min'], V['seed-fnr-gap-min']], ['0.109', '0.260']);
  const s2 = beforeFold(stepText(2));
  assert.match(s2, /FPR is <span data-value="one-fpr-a">0\.043<\/span> in group A and <span data-value="one-fpr-b">0\.169<\/span> in group B, <span data-value="fpr-ratio">3\.9<\/span> times as high\. FNR is <span data-value="one-fnr-a">0\.661<\/span> in A and <span data-value="one-fnr-b">0\.381<\/span> in B: A's failing students are missed more often\./);
  assert.match(s2, /the gap comes from the base rates, as step 5 checks/);
});

test('step 1: both groups calibrated at every slider stop, groups independent', () => {
  const rel = S.reliabilityAt(D);
  assert.deepEqual([V['gap-a'], V['gap-b']], ['0.012', '0.018']);
  assert.equal(V['gap-a'], rel.A.gap.toFixed(3));
  // The gap is the count-weighted mean of |meanP − observed|.
  const bins = reliabilityBins(D.A.y, D.A.p);
  const manual = bins.filter((b) => b.n).reduce((u, b) => u + b.n * Math.abs(b.meanP - b.observed), 0) / FAIR_N;
  assert.ok(Math.abs(manual - rel.A.gap) < 1e-15);
  // "Close to the diagonal": an aggregate check, both groups, every slider stop.
  for (const x of S.BASES) {
    const r = S.reliabilityAt(S.stateAt(x, x));
    assert.ok(r.A.gap < 0.03 && r.B.gap < 0.03, `${x}: ${r.A.gap} ${r.B.gap}`);
  }
  // Moving one slider leaves the other group's students unchanged.
  const moved = S.stateAt(0.5, FAIR_BASE_B);
  assert.deepEqual(moved.B.y, D.B.y);
  assert.deepEqual(moved.B.p, D.B.p);
  assert.deepEqual(S.BASES, [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]);
  assert.deepEqual([V['base-min'], V['base-max'], V['base-a'], V['base-b'], V['n-group']], ['5%', '60%', '20%', '40%', '4,000']);
  assert.match(beforeFold(stepText(1)), /both groups' dots sit close to the dotted diagonal/);
});

test('per-group threshold story: FPR matched, FNR close, PPV differs', () => {
  const tB = thresholdForFPR(D.B.y, D.B.p, D.A.one.fpr);
  assert.equal(D.B.t, tB);
  assert.equal(D.A.t, FAIR_THRESHOLD);
  assert.equal(V['t-own-b'], '0.718');
  // FPR matched (at the printed rounding) and B's is not above A's.
  assert.ok(D.B.own.fpr <= D.A.own.fpr);
  assert.equal(V['own-fpr-a'], V['own-fpr-b']);
  // The lowest such threshold: the next score down would flag too many of B's passes.
  const lower = Math.max(...D.B.p.filter((p) => p < tB));
  assert.ok(groupRates(D.B.y, D.B.p, lower).fpr > D.A.one.fpr);
  // R4a: FNR stays close, PPV differs.
  assert.deepEqual([V['own-fnr-a'], V['own-fnr-b'], V['own-ppv-a'], V['own-ppv-b']], ['0.661', '0.676', '0.673', '0.839']);
  assert.ok(Math.abs(D.B.own.fnr - D.A.own.fnr) < 0.02);
  assert.ok(D.B.own.ppv - D.A.own.ppv > 0.1);
  assert.deepEqual([V['own-ppv-a-100'], V['own-ppv-b-100']], ['67', '84']);
  // "The scores have not changed": own thresholds use the same scores.
  assert.equal(D.B.p, S.stateAt(FAIR_BASE_A, FAIR_BASE_B).B.p);
  // The fold: with one threshold PPV was much closer than with own thresholds.
  assert.ok(Math.abs(D.B.one.ppv - D.A.one.ppv) < (D.B.own.ppv - D.A.own.ppv) / 3);
  // Over the seeds: FNR gap at most 0.053, PPV gap at least 0.140, PPV higher in B every time.
  assert.deepEqual([V['seed-own-fnr-max'], V['seed-own-ppv-min']], ['0.053', '0.140']);
  assert.ok(RUNS.every((r) => r.ownPpvGap > 0 && r.ownPpvGap > 2 * r.ownFnrGap));
  // At every unequal slider pair (page seed), the higher-base group's flag means a higher chance.
  for (const x of S.BASES) {
    for (const y of S.BASES) {
      if (x === y) continue;
      const s = S.stateAt(x, y);
      assert.equal(s.B.own.ppv > s.A.own.ppv, y > x, `${x} ${y}`);
    }
  }
  const s3 = beforeFold(stepText(3));
  assert.match(s3, /the FNRs come out close too/);
  assert.match(s3, /Look at PPV, the share of flagged students who really fail/);
  // Anchored: the numbers are for the starting sliders, and so is the seed sentence.
  assert.match(s3, /<p>With the sliders where they start, group A keeps/);
  assert.match(s3, /At these settings, over <span data-value="seed-count">20<\/span> seeds/);
  // The fold: "much closer" only at the start; never explained by calibration; the worst pair named.
  const f3 = stepText(3).slice(stepText(3).indexOf('<details'));
  assert.doesNotMatch(f3, /since the same calibrated score/);
  assert.match(f3, /With one threshold \(sliders where they start\), PPV was/);
  assert.match(f3, /Calibration fixes what a score means, not what a flag at a threshold means\./);
  assert.deepEqual([SW.worst.baseA, SW.worst.baseB], [0.1, 0.6]);
  assert.deepEqual([V['ppv-worst-a'], V['ppv-worst-b'], V['ppv-worst-gap']], ['10%', '60%', '0.233']);
  assert.ok(SW.worst.gap > D.B.own.ppv - D.A.own.ppv, 'the worst one-threshold gap exceeds the start own-threshold gap');
  assert.doesNotMatch(s3, /FNR (then )?differs/);
});

test('identity holds for every quoted row', () => {
  // Exact: the identity of practice.js and of the stage, for both rules, both groups, every state quoted.
  for (const s of [D, E, LOW]) {
    for (const k of ['A', 'B']) {
      for (const rule of ['one', 'own']) {
        const r = s[k][rule];
        const id = S.identityRow(r);
        assert.ok(Math.abs(id.product - r.fpr) < 1e-12, `${s.baseA} ${k} ${rule}`);
        assert.ok(Math.abs(baseRateFPR(r) - r.fpr) < 1e-12);
      }
    }
  }
  // At every slider pair the picture can show.
  for (const x of S.BASES) {
    for (const y of S.BASES) {
      const s = S.stateAt(x, y);
      for (const r of [s.A.one, s.B.one, s.A.own, s.B.own]) assert.ok(Math.abs(S.identityRow(r).product - r.fpr) < 1e-12);
    }
  }
  // The rounded factors in step 4's text multiply to the rounded FPR shown.
  for (const g of ['a', 'b']) {
    const prod = Number(V[`odds-${g}`]) * Number(V[`ppvf-${g}`]) * Number(V[`rec-${g}`]);
    assert.equal(prod.toFixed(3), V[`prod-${g}`], g);
    assert.equal(V[`prod-${g}`], V[`own-fpr-${g}`]);
  }
  assert.deepEqual([V['odds-a'], V['ppvf-a'], V['rec-a'], V['odds-b'], V['ppvf-b'], V['rec-b']], ['0.263', '0.486', '0.339', '0.693', '0.192', '0.324']);
  assert.equal((1638 / 2362).toFixed(3), V['odds-b']);
  assert.deepEqual([V['fails-b-only'], V['passes-b']], ['1,638', '2,362']);
  // "B's p/(1−p) is larger", and with FNR close the PPV factor makes up the difference.
  assert.ok(Number(V['odds-b']) > Number(V['odds-a']));
  assert.ok(Number(V['ppvf-b']) < Number(V['ppvf-a']));
  // The extreme cases named: flag no passing student (FPR 0, PPV 1 in both, any FNR)
  // or no failing student (FNR 1).
  const none = groupRates([1, 1, 0, 0], [0.9, 0.2, 0.1, 0.1], 0.5);
  assert.equal(none.fpr, 0);
  assert.equal(none.ppv, 1);
  assert.equal(S.identityRow(none).product, 0);
  const s4 = beforeFold(stepText(4));
  assert.match(s4, /in every row the three factors multiply to the FPR/);
  assert.match(s4, /with FPR matched and FNR close, the \(1−PPV\)\/PPV factor has to make up most of the difference, so PPV must differ/);
  // "Most": on a log scale the PPV factor carries over 80% of the base-rate factor's ratio.
  const idA = S.identityRow(D.A.own);
  const idB = S.identityRow(D.B.own);
  assert.ok(Math.log(idA.ppvFactor / idB.ppvFactor) / Math.log(idB.odds / idA.odds) > 0.8);
  assert.match(stepText(4), /their "balance" compares the average score of the failing, and of the passing, students across groups, not rates at a threshold/);
  assert.match(s4, /except in extreme cases such as flagging no passing student/);
});

test('equal base rates story', () => {
  const s5 = beforeFold(stepText(5));
  assert.equal(V['equal-base'], '30%');
  assert.deepEqual(
    [V['eq-fpr-a'], V['eq-fpr-b'], V['eq-fnr-a'], V['eq-fnr-b'], V['eq-ppv-a'], V['eq-ppv-b']],
    ['0.098', '0.093', '0.509', '0.514', '0.690', '0.700'],
  );
  // One threshold gives equal FPR, FNR and PPV within the stated gap.
  assert.equal(V['eq-gap'], '0.010');
  assert.ok(S.maxGap(E, 'one') < 0.0105);
  assert.ok(S.maxGap(E, 'one') < (D.A.one.fnr - D.B.one.fnr) / 20);
  // B's own threshold to match FPR is close to the shared one.
  assert.equal(V['eq-t-b'], '0.489');
  assert.ok(Math.abs(E.B.t - FAIR_THRESHOLD) < 0.02);
  // Over the seeds, at 30% each: every gap at most 0.043, below the smallest default FNR gap.
  assert.equal(V['seed-eq-max'], '0.043');
  const eqMax = Math.max(...RUNS.map((r) => r.equalGap));
  const fnrMin = Math.min(...RUNS.map((r) => r.oneFnrGap));
  assert.ok(eqMax < fnrMin / 5);
  // The Note: at the lowest equal setting few are flagged and PPV is noisy.
  assert.deepEqual([V['low-flag-a'], V['low-flag-b']], ['18', '19']);
  assert.ok(Math.abs(LOW.A.one.ppv - LOW.B.one.ppv) > S.maxGap(E, 'one') * 10);
  // "At 15% or less, chance gaps grow, up to 0.181; above it, the largest is 0.035": every equal stop.
  assert.equal(SW.lowTop, 0.15);
  for (const e of SW.equal) assert.equal(e.gap > S.SMALL_GAP, e.base <= SW.lowTop, String(e.base));
  for (const e of SW.equal) assert.equal(e.gap, S.maxGap(S.stateAt(e.base, e.base), 'one'));
  // The worst pair really is the largest one-threshold PPV gap over every slider pair.
  for (const x of S.BASES) for (const y of S.BASES) {
    const st = S.stateAt(x, y);
    assert.ok(Math.abs(st.A.one.ppv - st.B.one.ppv) <= SW.worst.gap);
  }
  assert.deepEqual([V['eq-low-top'], V['eq-low-max'], V['eq-high-max']], ['15%', '0.181', '0.035']);
  assert.match(s5, /Note: at <span data-value="eq-low-top">15%<\/span> or less, fewer students are flagged/);
  // "Fewer students are flagged" holds at every equal stop up to lowTop, not only at 5%: both
  // groups' one-threshold flagged counts there sit below the smallest count at any stop above it.
  const flaggedAt = (b) => { const st = S.stateAt(b, b); return [S.flagged(st.A.one), S.flagged(st.B.one)]; };
  const lowStops = S.BASES.filter((b) => b <= SW.lowTop);
  const highStops = S.BASES.filter((b) => b > SW.lowTop);
  assert.deepEqual(lowStops, [0.05, 0.1, 0.15]);
  const highMin = Math.min(...highStops.flatMap(flaggedAt));
  for (const b of lowStops) for (const n of flaggedAt(b)) assert.ok(n < highMin, `${b}: ${n} vs ${highMin}`);
  // The fold's threshold line is said to hold after the press.
  assert.match(stepText(5), /After the press, group B's own threshold to match FPR would be <span data-value="eq-t-b">0\.489<\/span>/);
  assert.match(s5, /the largest gap is <span data-value="eq-gap">0\.010<\/span>/);
  assert.match(s5, /one threshold treats both groups alike up to chance/);
});

test('seed numbers: the builder matches seedStory, one seed per piece', () => {
  assert.deepEqual(S.SEEDS, Array.from({ length: 20 }, (_, i) => i + 1));
  const b = S.makeSeedBuilder();
  let k = 0;
  while (!b.done()) {
    const t0 = performance.now();
    b.step(1);
    k++;
    assert.ok(performance.now() - t0 < 50, 'piece under 50 ms');
  }
  assert.equal(k, S.SEED_COUNT);
  assert.deepEqual(b.result(), RUNS);
  assert.deepEqual(RUNS[S.SEEDS.indexOf(FAIR_SEED)], S.seedStory(FAIR_SEED));
  // The page seed's own story is among the seeds and matches the page.
  const r = RUNS.find((x) => x.seed === FAIR_SEED);
  assert.ok(Math.abs(r.oneFprGap - (D.B.one.fpr - D.A.one.fpr)) < 1e-15);
});

// Every score nudged by 1 ± 1e-12, with its own sign.
const uneven = (xs, seed) => {
  const rng = M.mulberry32(seed);
  return xs.map((v) => v * (1 + (rng() < 0.5 ? -1 : 1) * 1e-12));
};
test('quoted numbers are browser-stable', () => {
  for (const seed of [1, 2, 3]) {
    const nudged = (s) => S.stateAt(s.baseA, s.baseB, { scores: { A: uneven(s.A.p, seed), B: uneven(s.B.p, seed + 10) } });
    const n = nudged(D);
    assert.notDeepEqual(n.A.p, D.A.p);
    const W = S.pageValues(n, nudged(E), nudged(LOW));
    for (const k of Object.keys(W)) assert.equal(W[k], V[k], k);
  }
  // The check can fail: a large nudge moves the quoted numbers.
  const big = S.stateAt(D.baseA, D.baseB, { scores: { A: D.A.p.map((v, i) => Math.min(1, v * (i % 2 ? 1.3 : 0.7))), B: D.B.p } });
  assert.notEqual(S.pageValues(big, E, LOW)['one-fpr-a'], V['one-fpr-a']);
});

function fakeDom() {
  const make = (tag) => {
    const n = {
      tag, attrs: {}, children: [], style: {}, dataset: {}, handlers: {}, textContent: '', value: '',
      setAttribute(k, val) { n.attrs[k] = String(val); },
      getAttribute(k) { return n.attrs[k]; },
      appendChild(c) { n.children.push(c); return c; },
      append(...cs) { for (const c of cs) if (typeof c !== 'string') n.children.push(c); },
      replaceChildren() { n.children = []; },
      addEventListener(type, f) { n.handlers[type] = f; },
      removeChild(c) { n.children = n.children.filter((x) => x !== c); },
      get firstChild() { return n.children[0] || null; },
    };
    return n;
  };
  const spans = Object.keys(V).map((k) => ({ dataset: { value: k }, textContent: '' }));
  const doc = {
    createElement: (tag) => make(tag),
    createElementNS: (ns, tag) => make(tag),
    querySelectorAll: () => spans,
    addEventListener() {},
  };
  globalThis.document = doc;
  const frames = [];
  globalThis.requestAnimationFrame = (f) => { frames.push(f); return frames.length; };
  globalThis.cancelAnimationFrame = () => {};
  const crank = () => { let k = 0; while (frames.length && k++ < 500) frames.shift()(); };
  const svg = make('svg');
  svg.ownerDocument = doc;
  const controls = make('div');
  return { svg, controls, spans, crank };
}
const walk = (n, out = []) => { out.push(n); for (const c of n.children) walk(c, out); return out; };
const texts = (svg) => walk(svg).filter((n) => n.tag === 'text').map((n) => n.textContent);
const cleanup = () => { delete globalThis.document; delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame; };
const span = (spans, k) => spans.find((s) => s.dataset.value === k).textContent;
const controlsOf = (controls) => {
  const [labA, labB, bar] = controls.children;
  return { inA: labA.children[1], inB: labB.children[1], outA: labA.children[2], equalBtn: bar.children[0], resetBtn: bar.children[1] };
};

test('stage: sliders, buttons, steps and the background seed work', () => {
  const { svg, controls, spans, crank } = fakeDom();
  const said = [];
  const stage = S.createStage(svg, { controls, reduced: true, announce: (t) => said.push(t) });
  assert.equal(stage.count, 6);
  const c = controlsOf(controls);
  stage.show(0);
  // Nothing heavy in the first task: the groups are drawn in the frames that follow.
  assert.match(svg.attrs['aria-label'], /being worked out/);
  assert.equal(c.equalBtn.style.display, 'none');
  assert.equal(c.outA.textContent, '20%');
  assert.equal(span(spans, 'seed-eq-max'), '', 'seed numbers not worked out in the first task');
  crank();
  assert.match(svg.attrs['aria-label'], /Group A \(set to 20%, 832 of 4000 fail\): weighted gap from the diagonal 0\.012/);
  assert.equal(span(spans, 'seed-eq-max'), V['seed-eq-max']);
  assert.equal(span(spans, 'one-fpr-b'), V['one-fpr-b']);
  stage.show(1);
  assert.ok(texts(svg).includes('caught') && texts(svg).includes('false alarm'));
  assert.match(svg.attrs['aria-label'], /^One threshold for both\. group A .*FPR 0\.043, FNR 0\.661, PPV 0\.673\. group B .*FPR 0\.169, FNR 0\.381/);
  stage.show(2);
  assert.match(svg.attrs['aria-label'], /^Own threshold per group\..*group B \(set to 40%\), flagged at 0\.718 or more.*FPR 0\.043, FNR 0\.676, PPV 0\.839/);
  stage.show(3);
  assert.match(svg.attrs['aria-label'], /group B, own threshold: 0\.693 × 0\.192 × 0\.324 = 0\.043, FPR 0\.043/);
  stage.show(4);
  assert.equal(c.equalBtn.style.display, '');
  assert.equal(c.equalBtn.textContent, 'Set both to 30%');
  c.equalBtn.handlers.click();
  assert.match(svg.attrs['aria-label'], /group A \(set to 30%\).*FPR 0\.098, FNR 0\.509, PPV 0\.690\. group B \(set to 30%\).*FPR 0\.093, FNR 0\.514, PPV 0\.700/);
  assert.ok(texts(svg).some((t) => /own threshold for group B to match FPR: 0\.489/.test(t)));
  assert.equal(c.inA.value, '0.3');
  assert.match(said.at(-1), /set to 30%/);
  c.resetBtn.handlers.click();
  assert.match(svg.attrs['aria-label'], /group A \(set to 20%\)/);
  // Sliders snap to their stops and clamp.
  c.inA.value = '0.27';
  c.inA.handlers.input();
  assert.equal(c.outA.textContent, '25%');
  c.inA.value = '2';
  c.inA.handlers.input();
  assert.equal(c.outA.textContent, '60%');
  stage.show(5);
  assert.match(svg.attrs['aria-label'], /^Both rules at group A 60% and group B 40%/);
  cleanup();
});

test('slider ends render no NaN', () => {
  const bad = /NaN|Infinity|undefined|null/;
  const ends = [S.BASE_MIN, S.BASE_MAX];
  const { svg, controls } = fakeDom();
  const stage = S.createStage(svg, { controls, reduced: true });
  const c = controlsOf(controls);
  for (const a of ends) {
    for (const b of ends) {
      c.inA.value = String(a);
      c.inA.handlers.input();
      c.inB.value = String(b);
      c.inB.handlers.input();
      for (let i = 0; i < 6; i++) {
        stage.show(i);
        for (const t of texts(svg)) assert.doesNotMatch(t, bad, `${a} ${b} step ${i + 1}: ${t}`);
        assert.doesNotMatch(svg.attrs['aria-label'], bad);
        for (const n of walk(svg)) for (const v of Object.values(n.attrs)) assert.doesNotMatch(v, /NaN|Infinity/);
      }
      // At the ends every rate is defined.
      const s = S.stateAt(a, b);
      for (const r of [s.A.one, s.B.one, s.A.own, s.B.own]) for (const k of ['fpr', 'fnr', 'ppv']) assert.notEqual(r[k], null);
    }
  }
  cleanup();
  // A rate with no denominator shows "—" and says why (nobody flagged: PPV undefined).
  const fd = fakeDom();
  const noFlag = (bA, bB) => {
    const s = S.stateAt(bA, bB);
    return S.stateAt(bA, bB, { scores: { A: s.A.p.map(() => 0.01), B: s.B.p } });
  };
  const st = S.createStage(fd.svg, { controls: fd.controls, reduced: true, stateFor: noFlag });
  st.show(0);
  fd.crank();
  for (let i = 0; i < 6; i++) {
    st.show(i);
    for (const t of texts(fd.svg)) assert.doesNotMatch(t, bad, `step ${i + 1}: ${t}`);
    assert.doesNotMatch(fd.svg.attrs['aria-label'], /NaN|Infinity|undefined/);
  }
  st.show(1);
  assert.ok(texts(fd.svg).includes('—'));
  assert.ok(texts(fd.svg).some((t) => /— nobody flagged/.test(t)));
  assert.match(fd.svg.attrs['aria-label'], /PPV —.*— means nobody flagged/);
  st.show(3);
  assert.ok(texts(fd.svg).some((t) => /would divide by 0/.test(t)));
  st.show(5);
  assert.ok(texts(fd.svg).some((t) => /— nobody flagged/.test(t)));
  assert.equal(S.f3(null), '—');
  cleanup();
});

test('page values are computed and match the page', () => {
  const spans = spansIn(html);
  assert.ok(spans.length >= 80);
  for (const [, key, text] of spans) {
    assert.ok(key in V, `unknown value ${key}`);
    assert.equal(text, V[key], key);
  }
  for (const key of Object.keys(V)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
  // The text never follows a slider: no fill outside pageValues / seedValues.
  assert.equal((src.match(/fill\(/g) || []).length, 3); // fill(pageValues()), fill(sweepValues()), fill(seedValues(…)) only
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 6);
  assert.match(html, /<title>Fairness · ML Explorer<\/title>/);
  assert.match(html, /<h1>Fairness<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="fairness">/);
  assert.match(html, /Level 8 · In practice/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/fairness\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/fairness\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/drift\/">Next lesson: When the world changes →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /With different base rates and calibrated scores, one threshold gives…/);
  assert.match(html, /What does the page say decides which rule to use\?/);
  // The positive class is said once, where FPR and FNR are defined.
  assert.equal((html.match(/"fails" as the positive class/g) || []).length, 1);
  assert.match(beforeFold(stepText(2)), /"fails" as the positive class/);
  // Earlier lessons linked, not retaught.
  assert.match(beforeFold(stepText(1)), /href="\/ml\/calibration\/"/);
  assert.match(beforeFold(stepText(2)), /href="\/ml\/logistic-regression\/"/);
  // R10: the plain cell names tied to TP/FN/FP/TN where The maths uses them.
  assert.match(stepText(2), /caught is a true positive \(TP\), missed a false negative \(FN\), false alarm a false positive \(FP\) and cleared a true negative \(TN\)/);
  // Quiz answers and misconceptions backed by step text.
  assert.match(beforeFold(stepText(1)), /So the scores are calibrated in each group/);
  assert.match(beforeFold(stepText(6)), /Which gap matters more depends on the setting and on the people affected: what a flag leads to, what a miss costs, and who carries each cost\./);
  assert.match(beforeFold(stepText(6)), /Neither rule is fair in every sense/);
  assert.match(beforeFold(stepText(6)), /Note: this page gives no legal or regulatory advice/);
  // Every step quoting start-setting numbers says so (the sliders are shared across steps).
  for (const n of [1, 2, 3, 4]) assert.match(beforeFold(stepText(n)), /sliders where they start/, `step ${n}`);
  assert.match(beforeFold(stepText(5)), /After the press/);
  assert.match(beforeFold(stepText(5)), /With the sliders where they started/);
  // The sliders set the expected share; the draws give the counts.
  assert.match(beforeFold(stepText(1)), /The sliders set it on average/);
  assert.match(html, /a is set so the expected average score equals the slider's setting/);
  assert.match(html, /The identity shows that equal FPR, FNR and PPV cannot all hold when base rates differ; it does not say which to give up\./);
  assert.match(html, /such as a model that never flags a passing student \(a perfect model would be one, and real ones are not\)/);
  // Controls and picture elements named.
  assert.match(beforeFold(stepText(5)), /Press "Set both to <span data-value="equal-base">30%<\/span>"/);
  assert.match(src, /`Set both to \$\{pct0\(EQUAL_BASE\)\}`/);
  assert.match(beforeFold(stepText(2)), /share of passing students flagged \("false alarm" in the grids\), and the false negative rate \(FNR\) the share of failing students "missed"/);
  assert.match(beforeFold(stepText(1)), /dotted diagonal/);
  // Maths rendered; the identity's derivation is in step 4's fold.
  assert.match(html, /class="katex"/);
  assert.match(stepText(4), /data-tex="\\frac\{p\}\{1-p\}/);
  // Further reading.
  assert.match(html, /Chouldechova, "Fair prediction with disparate impact: A study of bias in recidivism prediction instruments", <em>Big Data<\/em> 5\(2\), 153–163, 2017/);
  assert.match(html, /Kleinberg, Mullainathan &amp; Raghavan, "Inherent trade-offs in the fair determination of risk scores", 2016 \(<a href="https:\/\/arxiv\.org\/abs\/1609\.05807">/);
  // The forward line is last in step 6's text.
  const s6 = beforeFold(stepText(6));
  assert.ok(s6.indexOf('The next lesson, "When the world changes"') > s6.lastIndexOf('Note:'));
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  // No anthropomorphic verbs (the quiz question "what … decides which rule" is about people choosing).
  const noQuiz = body.replace('What does the page say decides which rule to use?', '');
  assert.doesNotMatch(noQuiz + src, /\b(thinks?|knows?|wants?|likes?|decides|understands?|feels?|believes?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  const banned = new RegExp(['git' + 'hub', '\\bpages\\b(?!\\.dev)', 'scratch' + 'pad'].join('|'), 'i');
  assert.doesNotMatch(html + src, banned);
  // Invented groups only: A and B.
  const text = plainText(body);
  for (const m of text.matchAll(/\bgroups? ([A-Z])\b/g)) assert.ok(['A', 'B'].includes(m[1]), m[0]);
  assert.doesNotMatch(text, /\b(gender|race|ethnic|women|men|age group|country|region|religion)\b/i);
  // No winner picked: "fairer"/"best rule"/"should use" appear only in the wrong quiz option.
  const noWrong = text.replace(/The identity: it shows which rule is fairer/, '');
  assert.doesNotMatch(noWrong, /\bfairer\b|\bbest rule\b|\bshould (use|pick|choose)\b|\bthe right rule\b/i);
  // No legal advice: law words appear only in the disclaimer.
  for (const m of text.matchAll(/\b(legal|law|laws|regulat\w*|comply|compliance)\b/gi)) {
    assert.match(text.slice(Math.max(0, m.index - 40), m.index + 30), /no legal or regulatory advice/, m[0]);
  }
  for (let n = 1; n <= 6; n++) {
    const t = beforeFold(stepText(n)).replace(/<h2>[\s\S]*?<\/h2>/, '').replace(/<[^>]+>/g, ' ');
    const words = (t.match(/\S+/g) || []).filter((w) => /\w/.test(w)).length;
    assert.ok(words <= 110, `step ${n}: ${words} words`);
  }
});
