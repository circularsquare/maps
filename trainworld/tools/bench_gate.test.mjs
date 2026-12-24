import { describe, it, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createNetServer } from 'node:net';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { safePath, serveStatic } from '../checks/static-serve.mjs';
import { readDistIdentity, serveBenchDist, verifyBenchPage, createSourceMapper } from './bench_gate.mjs';

const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function encodeVlq(value) {
  let vlq = value < 0 ? ((-value) << 1) + 1 : value << 1;
  let out = '';
  do {
    let digit = vlq & 31;
    vlq >>>= 5;
    if (vlq > 0) digit |= 32;
    out += B64[digit];
  } while (vlq > 0);
  return out;
}

/** Build a Source Map v3 `mappings` string from per-line arrays of `[genCol, srcIdx, srcLine, srcCol, nameIdx?]`. */
function buildMappings(lines) {
  let prevSrc = 0, prevSrcLine = 0, prevSrcCol = 0, prevName = 0;
  return lines.map((segs) => {
    let prevGenCol = 0;
    return segs.map((s) => {
      let chunk = encodeVlq(s[0] - prevGenCol);
      prevGenCol = s[0];
      if (s.length >= 4) {
        chunk += encodeVlq(s[1] - prevSrc) + encodeVlq(s[2] - prevSrcLine) + encodeVlq(s[3] - prevSrcCol);
        prevSrc = s[1]; prevSrcLine = s[2]; prevSrcCol = s[3];
        if (s.length >= 5) {
          chunk += encodeVlq(s[4] - prevName);
          prevName = s[4];
        }
      }
      return chunk;
    }).join(',');
  }).join(';');
}

function listenNet(port, host) {
  return new Promise((ok, fail) => {
    const s = createNetServer();
    s.once('error', fail);
    s.listen({ port, host, exclusive: true }, () => ok(s));
  });
}

function closeNet(s) {
  return new Promise((r) => s.close(() => r()));
}

function stubPage(scripts) {
  let evalCalls = 0;
  return {
    get evalCalls() { return evalCalls; },
    async evaluate(fn) {
      evalCalls++;
      const prev = globalThis.document;
      globalThis.document = {
        scripts: scripts.map((src) => ({ getAttribute: (k) => (k === 'src' ? src : null), src })),
      };
      try { return fn(); }
      finally {
        if (prev === undefined) delete globalThis.document;
        else globalThis.document = prev;
      }
    },
  };
}

let root, distDir, distSibling, fallbackDir, bareDist, devDist;

before(() => {
  root = mkdtempSync(join(tmpdir(), 'tw-bench-gate-'));
  distDir = join(root, 'dist');
  distSibling = join(root, 'dist2');
  fallbackDir = join(root, 'fallback');
  bareDist = join(root, 'bare-dist');
  devDist = join(root, 'dev-dist');

  mkdirSync(join(distDir, 'assets'), { recursive: true });
  mkdirSync(distSibling, { recursive: true });
  mkdirSync(join(fallbackDir, 'packs'), { recursive: true });
  mkdirSync(bareDist, { recursive: true });
  mkdirSync(devDist, { recursive: true });

  writeFileSync(
    join(distDir, 'index.html'),
    '<!doctype html><html><head><script type="module" crossorigin src="./assets/index-AbC12345.js"></script></head><body></body></html>',
  );
  writeFileSync(join(distDir, 'build.json'), JSON.stringify({ build: 'abc1234', version: '0.5.0' }));
  writeFileSync(join(distDir, 'perf-build.json'), JSON.stringify({
    label: 'b-master',
    commit: 'deadbeef1234',
    wasm: { track: 't1', demand: 'd1', simSrc: 's1' },
  }));

  // Multi-line JS + hidden Source Map v3 (no sourceMappingURL comment in the JS).
  const jsLines = [
    'function a(){return 1;}',
    'function b(x){return x+2;}',
    'function c(){return b(a());}',
  ];
  writeFileSync(join(distDir, 'assets', 'index-AbC12345.js'), jsLines.join('\n'));
  const map = {
    version: 3,
    sources: ['../../src/map/overlay.ts', '../../src/game/clock.ts'],
    names: ['drawOverlay', 'tickClock', 'flushFrame'],
    mappings: buildMappings([
      [[0, 0, 10, 2, 0], [13, 0, 11, 4]],
      [[0, 1, 24, 0, 1], [14, 1, 25, 6]],
      [[0, 0, 40, 2, 2], [20, 1, 24, 0, 1]],
    ]),
  };
  writeFileSync(join(distDir, 'assets', 'index-AbC12345.js.map'), JSON.stringify(map));
  writeFileSync(join(distDir, 'assets', 'nomap-999.js'), 'console.log(1);\n');

  writeFileSync(join(distSibling, 'secret.txt'), 'sibling-secret');
  writeFileSync(join(fallbackDir, 'packs', 'nyc.bin'), 'pack-bytes');

  writeFileSync(
    join(bareDist, 'index.html'),
    '<!doctype html><html><head><script type="module" src="/assets/index-Bare9999.js"></script></head></html>',
  );
  writeFileSync(
    join(devDist, 'index.html'),
    '<!doctype html><html><head><script type="module" src="/@vite/client"></script><script type="module" src="/src/main.ts"></script></head></html>',
  );
});

after(() => {
  rmSync(root, { recursive: true, force: true });
});

describe('1. serveStatic / serveBenchDist port checks', () => {
  it('binds cleanly on port 0', async () => {
    const srv = await serveBenchDist(distDir);
    try {
      assert.match(srv.url, /^http:\/\/127\.0\.0\.1:\d+\/$/);
      assert.ok(srv.port > 0);
      assert.equal(srv.expected.bundle, 'index-AbC12345.js');
    } finally {
      await srv.close();
    }
  });

  it('rejects when a non-zero port is already bound on 127.0.0.1', async () => {
    const blocker = await listenNet(0, '127.0.0.1');
    const port = blocker.address().port;
    try {
      await assert.rejects(() => serveStatic(distDir, { port }), /already in use on 127\.0\.0\.1/);
      await assert.rejects(() => serveBenchDist(distDir, { port }), /already in use on 127\.0\.0\.1/);
    } finally {
      await closeNet(blocker);
    }
  });

  it('rejects when a non-zero port is already bound on ::1', async () => {
    let blocker;
    try {
      blocker = await listenNet(0, '::1');
    } catch (err) {
      if (err.code === 'EADDRNOTAVAIL' || err.code === 'EAFNOSUPPORT') return;
      throw err;
    }
    const port = blocker.address().port;
    try {
      await assert.rejects(() => serveStatic(distDir, { port }), /already in use on ::1/);
      await assert.rejects(() => serveBenchDist(distDir, { port }), /already in use on ::1/);
    } finally {
      await closeNet(blocker);
    }
  });
});

describe('2. serveStatic mounts and traversal guard', () => {
  it('serves missing files from a mounted folder and blocks ../ and sibling-prefix (dist2) traversal', async () => {
    assert.equal(safePath(distDir, '../dist2/secret.txt'), null);
    assert.equal(safePath(distDir, '..\\dist2\\secret.txt'), null);
    assert.equal(safePath(distDir, 'assets/index-AbC12345.js'), join(distDir, 'assets', 'index-AbC12345.js'));

    const srv = await serveStatic(distDir, { mounts: { '/': fallbackDir } });
    try {
      const okRes = await fetch(srv.url + 'packs/nyc.bin');
      assert.equal(okRes.status, 200);
      assert.equal(await okRes.text(), 'pack-bytes');

      const dotdot = await fetch(srv.url + '%2e%2e/dist2/secret.txt');
      assert.equal(dotdot.status, 404);

      const sibling = await fetch(srv.url + '%2e%2e/fallback/packs/nyc.bin');
      assert.equal(sibling.status, 404);
    } finally {
      await srv.close();
    }
  });
});

describe('3. readDistIdentity', () => {
  it('extracts bundle, build, version, label, commit, wasm', () => {
    const id = readDistIdentity(distDir);
    assert.equal(id.bundle, 'index-AbC12345.js');
    assert.equal(id.build, 'abc1234');
    assert.equal(id.version, '0.5.0');
    assert.equal(id.label, 'b-master');
    assert.equal(id.commit, 'deadbeef1234');
    assert.deepEqual(id.wasm, { track: 't1', demand: 'd1', simSrc: 's1' });
  });

  it('returns nulls when optional build.json and perf-build.json are missing', () => {
    const id = readDistIdentity(bareDist);
    assert.equal(id.bundle, 'index-Bare9999.js');
    assert.equal(id.build, null);
    assert.equal(id.version, null);
    assert.equal(id.label, null);
    assert.equal(id.commit, null);
    assert.equal(id.wasm, null);
  });

  it('rejects a dist without a built entry bundle', () => {
    assert.throws(() => readDistIdentity(devDist), /no built entry bundle/);
  });
});

describe('4. verifyBenchPage', () => {
  it('accepts a matching entry bundle without any network fetch', async () => {
    const expected = readDistIdentity(distDir);
    const page = stubPage(['./assets/index-AbC12345.js']);
    const origFetch = globalThis.fetch;
    let fetched = false;
    globalThis.fetch = () => { fetched = true; throw new Error('unexpected fetch'); };
    try {
      const verified = await verifyBenchPage(page, expected);
      assert.equal(fetched, false);
      assert.equal(page.evalCalls, 1);
      assert.deepEqual(verified, {
        bundle: 'index-AbC12345.js',
        build: 'abc1234',
        version: '0.5.0',
        label: 'b-master',
        commit: 'deadbeef1234',
      });
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('refuses /@vite/client and /src/main.ts', async () => {
    const expected = readDistIdentity(distDir);
    await assert.rejects(
      () => verifyBenchPage(stubPage(['/@vite/client', '/src/main.ts']), expected),
      /refusing Vite dev server/,
    );
    await assert.rejects(
      () => verifyBenchPage(stubPage(['/src/main.ts']), expected),
      /refusing Vite dev server/,
    );
  });

  it('refuses a missing or mismatched entry bundle', async () => {
    const expected = readDistIdentity(distDir);
    await assert.rejects(
      () => verifyBenchPage(stubPage(['./assets/other-chunk.js']), expected),
      /missing built entry bundle/,
    );
    await assert.rejects(
      () => verifyBenchPage(stubPage(['./assets/index-WRONG999.js']), expected),
      /instead of expected index-AbC12345\.js/,
    );
  });
});

describe('5. createSourceMapper', () => {
  it('resolves (file, line, col) and multi-line LoAF sourceCharPosition offsets to src/*.ts:line:col (fn)', () => {
    const mapper = createSourceMapper(distDir);

    const p1 = mapper.resolvePos('http://127.0.0.1:6101/assets/index-AbC12345.js', 1, 1);
    assert.deepEqual(p1, {
      source: 'src/map/overlay.ts',
      line: 11,
      col: 3,
      name: 'drawOverlay',
      formatted: 'src/map/overlay.ts:11:3 (drawOverlay)',
    });

    const p2 = mapper.resolvePos('assets/index-AbC12345.js', 2, 16);
    assert.deepEqual(p2, {
      source: 'src/game/clock.ts',
      line: 26,
      col: 7,
      name: null,
      formatted: 'src/game/clock.ts:26:7',
    });

    // Line 1 is 23 chars + '\n' = 24; Line 2 is 26 chars + '\n' = 27 -> Line 3 starts at offset 51.
    // Offset 51 + 20 = 71 -> line 3, col 21 (0-based col 20 -> tickClock at src/game/clock.ts:25:1).
    const off2 = mapper.resolveOffset('http://127.0.0.1:6101/assets/index-AbC12345.js', 24);
    assert.equal(off2.formatted, 'src/game/clock.ts:25:1 (tickClock)');

    const off3 = mapper.resolveOffset('http://127.0.0.1:6101/assets/index-AbC12345.js', 71);
    assert.equal(off3.formatted, 'src/game/clock.ts:25:1 (tickClock)');

    const resolved = mapper.resolveLoaf([
      {
        duration: 84.2,
        blockingDuration: 34.2,
        startTime: 100,
        scripts: [
          {
            sourceURL: 'http://127.0.0.1:6101/assets/index-AbC12345.js',
            sourceFunctionName: 'c',
            sourceCharPosition: 51,
            invoker: 'FrameRequestCallback',
            duration: 72.1,
          },
          {
            sourceURL: 'http://127.0.0.1:6101/assets/nomap-999.js',
            sourceFunctionName: '',
            sourceCharPosition: 0,
            invoker: 'classic-script',
            duration: 5.0,
          },
        ],
      },
    ]);
    assert.equal(resolved.length, 1);
    assert.equal(resolved[0].scripts[0].formatted, 'src/map/overlay.ts:41:3 (flushFrame)');
    assert.equal(resolved[0].scripts[0].source, 'src/map/overlay.ts');
    assert.equal(resolved[0].scripts[0].line, 41);
    assert.equal(resolved[0].scripts[0].col, 3);
    assert.equal(resolved[0].scripts[0].name, 'flushFrame');
    assert.equal(resolved[0].scripts[1].formatted, null);
  });

  it('degrades cleanly when no .map exists', () => {
    const mapper = createSourceMapper(distDir);
    assert.equal(mapper.resolvePos('assets/nomap-999.js', 1, 1), null);
    assert.equal(mapper.resolveOffset('assets/nomap-999.js', 0), null);
    assert.equal(mapper.resolvePos('assets/missing.js', 1, 1), null);
  });
});
