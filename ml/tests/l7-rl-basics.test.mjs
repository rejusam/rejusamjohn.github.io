import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { GRID, ACTIONS, makeGrid, step, runEpisode, discountedReturn } from '../assets/rl.js';
import { mulberry32 } from '../assets/maths.js';
import * as S from '../rl-basics/stage.js';

const html = readFileSync(new URL('../rl-basics/index.html', import.meta.url), 'utf8');
const src = readFileSync(new URL('../rl-basics/stage.js', import.meta.url), 'utf8');
const world = makeGrid(GRID);
const close = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-9, `${msg}: ${a} vs ${b}`);
const HAZARD = '3,2';
const NEAR = '4,2';
const FAR = '0,4';

test('random episode story', () => {
  // The walker draws one of the four moves, each with chance 1/4, from mulberry32(WALK_SEED).
  assert.equal(S.WALK_SEED, 13);
  assert.equal(S.randomPolicy('4,0', () => 0), 'up');
  assert.equal(S.randomPolicy('4,0', () => 0.25), 'right');
  assert.equal(S.randomPolicy('4,0', () => 0.5), 'down');
  assert.equal(S.randomPolicy('4,0', () => 0.999), 'left');
  const ep = S.walkEpisode();
  assert.deepEqual(ep, runEpisode(world, S.randomPolicy, mulberry32(13), 50));
  // The prose: 9 moves, 4 of them into a wall or the edge, ending in the hazard, return -10.8.
  assert.equal(ep.actions.length, 9);
  assert.equal(ep.done, true);
  assert.equal(ep.states.at(-1), HAZARD);
  assert.equal(S.endOf(ep), 'hazard');
  close(discountedReturn(ep.rewards, 1), -10.8, 'walk return'); // the one literal
  assert.equal(S.bumps(ep), 4);
  // Step 1: its first move is down, into the edge, so it stays on the start square.
  assert.equal(ep.actions[0], 'down');
  assert.equal(ep.states[1], world.start);
  assert.equal(world.start, `${GRID.rows - 1},0`);
  assert.equal(ep.rewards[0], GRID.stepReward);
  // Every move but the last costs -0.1; the last gives the hazard's -10 instead.
  assert.deepEqual(ep.rewards.slice(0, -1), Array(8).fill(-0.1));
  assert.equal(ep.rewards.at(-1), -10);
  // The same seed gives the same episode every time.
  assert.deepEqual(S.walkEpisode(), ep);
});

test('hand policy return', () => {
  const ep = S.handEpisode();
  assert.equal(ep.actions.length, 8);
  assert.deepEqual(ep.actions, ['up', 'up', 'up', 'up', 'right', 'right', 'right', 'right']);
  assert.equal(ep.states.at(-1), FAR);
  assert.equal(S.endOf(ep), 'far');
  // 7 moves at -0.1, then +10 instead of -0.1: -0.7 + 10 = 9.3.
  assert.deepEqual(ep.rewards, [...Array(7).fill(-0.1), 10]);
  close(discountedReturn(ep.rewards, 1), -0.7 + 10, 'hand return');
  close(discountedReturn(ep.rewards, 1), 9.3, 'hand return literal');
  assert.equal(S.routeWords(ep.actions), 'up 4 times, then right 4 times');
  // An arrow on every square that is not a wall or an exit: 19 of them.
  const open = world.states.filter((s) => !world.isTerminal(s));
  assert.deepEqual(Object.keys(S.HAND_POLICY).sort(), open.sort());
  assert.equal(open.length, 19);
  // Each arrow moves one square closer to the +10 goal along a route that never enters
  // the hazard or the +3 goal (distances worked out here by a breadth-first search).
  const dist = { [FAR]: 0 };
  const queue = [FAR];
  while (queue.length) {
    const s = queue.shift();
    for (const t of open) {
      if (t in dist) continue;
      if (ACTIONS.some((a) => step(world, t, a).s2 === s)) { dist[t] = dist[s] + 1; queue.push(t); }
    }
  }
  for (const s of open) {
    const out = step(world, s, S.HAND_POLICY[s]);
    assert.notEqual(out.s2, HAZARD, s);
    assert.notEqual(out.s2, NEAR, s);
    assert.equal(dist[out.s2], dist[s] - 1, `arrow at ${s} is on a shortest route`);
  }
  assert.equal(dist[world.start], 8);
  // Step 3's fold: no policy returns more from the start. Reaching an exit in d moves
  // returns (d - 1) x -0.1 plus the exit's reward; the +3 goal is 2 moves away.
  const best = Math.max((dist[world.start] - 1) * -0.1 + 10, 1 * -0.1 + 3);
  close(best, 9.3, 'best return');
  assert.equal(step(world, step(world, world.start, 'right').s2, 'right').s2, NEAR);
});

test('average returns and hazard share match the page', () => {
  const avg = S.averages();
  assert.equal(S.EPISODES_AVG, 1000);
  // Recompute from rl.js directly: seeds 1..1000, at most 50 moves.
  let sum = 0;
  const ends = { hazard: 0, near: 0, far: 0, stopped: 0 };
  for (let seed = 1; seed <= 1000; seed++) {
    const ep = runEpisode(world, S.randomPolicy, mulberry32(seed), 50);
    const g = discountedReturn(ep.rewards, 1);
    sum += g;
    const end = ep.states.at(-1);
    if (!ep.done) { ends.stopped++; close(g, -5, 'a stopped episode returns 50 x -0.1'); assert.equal(ep.actions.length, 50); }
    else if (end === HAZARD) ends.hazard++;
    else if (end === NEAR) ends.near++;
    else ends.far++;
  }
  close(avg.walk.mean, sum / 1000, 'walker mean');
  assert.deepEqual(avg.walk.ends, ends);
  assert.deepEqual(ends, { hazard: 398, near: 465, far: 77, stopped: 60 });
  assert.equal(ends.hazard + ends.near + ends.far + ends.stopped, 1000);
  close(avg.hand.mean, 9.3, 'hand mean');
  assert.deepEqual(avg.hand.ends, { hazard: 0, near: 0, far: 1000, stopped: 0 });
  // The story: the walker averages below zero, the arrows well above; hazard endings
  // are common enough to drag the walker's mean below zero.
  assert.ok(avg.walk.mean < 0 && avg.hand.mean > avg.walk.mean);
  // Step 4: "The hazard's -10 pulls its average below zero": with the hazard's -10 taken
  // out of every hazard ending, the walker's mean would be above zero (+0.692 here).
  const noHazard = avg.walk.mean + (10 * avg.walk.ends.hazard) / avg.n;
  assert.ok(noHazard > 0);
  close(noHazard, 0.692, 'mean without the hazard reward');
  const v = S.averageValues(avg);
  assert.equal(v['avg-walk'], '−3.29');
  assert.equal(v['avg-hand'], '9.30');
  assert.equal(v['share-hazard'], '39.8%');
  assert.equal(v['share-near'], '46.5%');
  assert.equal(v['share-far'], '7.7%');
  assert.equal(v['share-stopped'], '6.0%');
  // Each key appears in the page with exactly that text.
  for (const [key, val] of Object.entries(v)) {
    const spans = [...html.matchAll(new RegExp(`<span data-value="${key}">([^<]*)</span>`, 'g'))];
    assert.ok(spans.length > 0, `page shows ${key}`);
    for (const m of spans) assert.equal(m[1], val, key);
  }
});

test('page values are computed and match the page', () => {
  const v = { ...S.pageValues(), ...S.averageValues(S.averages()) };
  assert.equal(v['step-cost'], '−0.1');
  assert.equal(v['near-reward'], '+3');
  assert.equal(v['far-reward'], '+10');
  assert.equal(v['hazard-reward'], '−10');
  assert.equal(v['walk-first'], 'down');
  assert.equal(v['walk-moves'], '9');
  assert.equal(v['walk-bumps'], '4');
  assert.equal(v['walk-end'], 'the hazard');
  assert.equal(v['walk-sum'], '8 × (−0.1) + (−10) = −10.8');
  assert.equal(v['walk-return'], '−10.8');
  assert.equal(v['hand-route'], 'up 4 times, then right 4 times');
  assert.equal(v['hand-moves'], '8');
  assert.equal(v['hand-cost-moves'], '7');
  assert.equal(v['hand-sum'], '7 × (−0.1) + 10 = 9.3');
  assert.equal(v['hand-return'], '9.3');
  assert.equal(v['hand-arrows'], '19');
  assert.equal(v['episodes'], '1000');
  assert.equal(v['max-moves'], '50');
  assert.equal(v['stopped-return'], '50 × (−0.1) = −5');
  assert.equal(v['walk-seed'], '13');
  assert.equal(v['walls-list'], 'row 2, columns 2 and 3, and row 4, column 4');
  assert.equal(v['near-at'], 'row 5, column 3');
  assert.equal(v['far-at'], 'row 1, column 5');
  assert.equal(v['hazard-at'], 'row 4, column 3');
  assert.equal(v['grid-size'], '5 rows by 5 columns');
  assert.equal(v['start-at'], 'row 5, column 1');
  assert.equal(v['action-chance'], '1/4');
  const spans = [...html.matchAll(/<span data-value="([^"]+)">([^<]*)<\/span>/g)];
  assert.ok(spans.length >= 30);
  for (const [, key, text] of spans) {
    assert.ok(key in v, `unknown value ${key}`);
    assert.equal(text, v[key], key);
  }
  for (const key of Object.keys(v)) assert.ok(html.includes(`data-value="${key}"`), `unused value ${key}`);
});

test('readout lines follow the episode move by move', () => {
  const ep = S.walkEpisode();
  assert.deepEqual(S.readout(ep, 0), ['at the start', 'no moves yet', 'total so far: 0']);
  assert.deepEqual(S.readout(ep, 1), ['move 1 of 9: down', 'reward −0.1, stayed put', 'total so far: −0.1']);
  assert.deepEqual(S.readout(ep, 2), ['move 2 of 9: right', 'reward −0.1', 'total so far: −0.2']);
  assert.deepEqual(S.readout(ep, 9), ['move 9 of 9: down', 'reward −10: hazard', 'return G = −10.8']);
  const hand = S.handEpisode();
  assert.deepEqual(S.readout(hand, 8), ['move 8 of 8: right', 'reward +10: goal', 'return G = 9.3']);
  // Every line fits the panel at phone size: at most 24 characters (15-unit text, about 176 units wide).
  for (const e of [ep, hand]) for (let k = 0; k <= e.actions.length; k++) for (const line of S.readout(e, k)) assert.ok(line.length <= 24, line);
  assert.deepEqual(S.strip(ep, 3), ['−0.1', '−0.1', '−0.1']);
  assert.deepEqual(S.strip(hand, 8), ['−0.1', '−0.1', '−0.1', '−0.1', '−0.1', '−0.1', '−0.1', '+10']);
});

test('lesson page follows the contract', () => {
  assert.equal((html.match(/<li class="step"/g) || []).length, 5);
  assert.match(html, /<title>Learning from reward · ML Explorer<\/title>/);
  assert.match(html, /<h1>Learning from reward<\/h1>/);
  assert.match(html, /<main class="lesson" id="lesson" data-lesson="rl-basics">/);
  assert.match(html, /Level 7 · Reinforcement learning/);
  assert.match(html, /<link rel="canonical" href="https:\/\/rejusamjohn\.pages\.dev\/ml\/rl-basics\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/rejusamjohn\.pages\.dev\/ml\/rl-basics\/">/);
  assert.match(html, /<a class="next-lesson" href="\/ml\/bandits\/">Next lesson: Explore or exploit →<\/a>/);
  assert.match(html, /<p class="coffee-line">If this helped, you can <button type="button" data-coffee>buy me a coffee<\/button>\.<\/p>/);
  assert.match(html, /<script type="module" src="https:\/\/static\.cloudflareinsights\.com\/beacon\.min\.js" data-cf-beacon='\{"token": "e46c62f910fe4def882feaed064efced"\}'><\/script>/);
  assert.doesNotMatch(html, /<script(?![^>]*\bsrc=)(?![^>]*application\/ld\+json)[^>]*>/);
  assert.doesNotMatch(html, /\son[a-z]+=/i);
  assert.equal((html.match(/<form class="q"/g) || []).length, 2);
  assert.match(html, /Where does the agent's feedback come from here\?/);
  assert.match(html, /Why can a random walker's return be negative\?/);
  // gamma = 1 here, with the pointer to the discounting lesson in step 2
  const step2 = html.slice(html.indexOf('id="step-2"'), html.indexOf('id="step-3"'));
  assert.match(step2, /Rewards now and later/);
  // the last step's forward line quotes the next lesson's title, as every Level 7 lesson does
  assert.match(html.slice(html.indexOf('id="step-5"')), /The next lesson, "Explore or exploit",/);
  // further reading, checked on the authors' page
  assert.match(html, /Sutton &amp; Barto, <cite>Reinforcement Learning: An Introduction<\/cite> \(2nd ed\., MIT Press, 2018\), free online from the authors: Chapter 1, "Introduction", and Chapter 3, "Finite Markov Decision Processes"/);
  // maths rendered
  assert.match(html, /data-tex="G = r_1 \+ r_2 \+ \\cdots \+ r_T"/);
  assert.match(html, /class="katex"/);
});

test('wording rules', () => {
  const body = html.slice(html.indexOf('<main'), html.indexOf('<ol class="reading">'));
  assert.doesNotMatch(body + src, /\b(thinks?|knows?|wants?|likes?|tries|decides|understands?|learns to love|feels?)\b/i);
  assert.doesNotMatch(html, /delve|in today's world|unlock|harness the power|it's important to note|dive in/i);
  assert.doesNotMatch(src, /innerHTML|\beval\(|new Function/);
  assert.doesNotMatch(body, /aligned|honest|safe AI/i);
});
