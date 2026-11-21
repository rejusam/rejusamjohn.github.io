import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

// The remotes lesson's slug is git-remotes; the old brand slug must not come back anywhere.
const OLD = ['git', 'github'].join('-');
const ML = fileURLToPath(new URL('..', import.meta.url));
const ROOT = fileURLToPath(new URL('../..', import.meta.url));

function files(dir) {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    if (statSync(p).isDirectory()) return n === 'vendor' ? [] : files(p);
    return /\.(html|js|mjs|css|json|xml|txt|py|yml|md)$/.test(n) ? [p] : [];
  });
}

test('no file under ml/ or in sitemap.xml names the old remotes slug', () => {
  const hits = [...files(ML), join(ROOT, 'sitemap.xml')]
    .filter((p) => readFileSync(p, 'utf8').includes(OLD) || p.includes(OLD));
  assert.deepEqual(hits, []);
});
