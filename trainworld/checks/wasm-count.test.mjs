import test from 'node:test';
import assert from 'node:assert/strict';
import { countedWasm, COUNTS_EXPORT } from './lib/wasm-count.mjs';

function u32(v) {
  const out = [];
  v >>>= 0;
  do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; out.push(b); } while (v);
  return out;
}
function s32(v) {
  const out = [];
  v |= 0;
  for (;;) {
    const b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) { out.push(b); return out; }
    out.push(b | 0x80);
  }
}
function str(s) {
  const b = [...new TextEncoder().encode(s)];
  return [...u32(b.length), ...b];
}
function section(id, body) {
  return [id, ...u32(body.length), ...body];
}
function buildModule({ types, funcs, exports: exps, names, memoryPages = 1 }) {
  const typeBody = [...u32(types.length)];
  for (const [params, results] of types) {
    typeBody.push(0x60, ...u32(params.length), ...params, ...u32(results.length), ...results);
  }
  const funcBody = [...u32(funcs.length), ...funcs.flatMap((f) => u32(f.type))];
  const memBody = [1, 0x00, ...u32(memoryPages)];
  const expBody = [...u32(exps.length + 1), ...str('memory'), 0x02, 0];
  for (const [name, idx] of exps) expBody.push(...str(name), 0x00, ...u32(idx));
  const codeBody = [...u32(funcs.length)];
  for (const f of funcs) {
    const locals = f.locals || [];
    const lb = [...u32(locals.length), ...locals.flatMap(([n, t]) => [...u32(n), t])];
    const body = [...lb, ...f.code, 0x0b];
    codeBody.push(...u32(body.length), ...body);
  }
  const nameEntries = [...u32(names.length)];
  for (const [idx, name] of names) nameEntries.push(...u32(idx), ...str(name));
  const nameSub = [1, ...u32(nameEntries.length), ...nameEntries];
  const nameSec = [...str('name'), ...nameSub];
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, typeBody),
    ...section(3, funcBody),
    ...section(5, memBody),
    ...section(7, expBody),
    ...section(10, codeBody),
    ...section(0, nameSec),
  ]);
}

function instantiate(modBytes) {
  const res = countedWasm(modBytes);
  const inst = new WebAssembly.Instance(new WebAssembly.Module(res.wasm));
  const counts = new BigUint64Array(inst.exports[COUNTS_EXPORT].buffer, 0, res.slotCount * 2);
  const byName = () => {
    const out = {};
    for (let i = 1; i < res.slotCount; i++) {
      const instrs = Number(counts[i * 2]);
      const bytes = Number(counts[i * 2 + 1]);
      if (instrs || bytes) out[res.names[i]] = { instrs, bytes };
    }
    return out;
  };
  return { exports: inst.exports, counts, byName, names: res.names };
}

test('loop of 1000 turns counts 1000 times its body', () => {
  const wasm = buildModule({
    types: [[[0x7f], []]],
    funcs: [{
      type: 0,
      code: [
        0x03, 0x40,
        0x20, 0x00, 0x41, 0x01, 0x6b,
        0x22, 0x00,
        0x0d, 0x00,
        0x0b,
      ],
    }],
    exports: [['run', 0]],
    names: [[0, 'trainworld_sim[0]::mod::loop_fn']],
  });
  const { exports, counts, byName } = instantiate(wasm);
  exports.run(1);
  const c1 = byName()['mod::loop_fn'].instrs;
  counts.fill(0n);
  exports.run(1000);
  const c1000 = byName()['mod::loop_fn'].instrs;
  assert.equal(c1000 - c1, 999 * 5);
});

test('memory.copy of 4096 bytes and memory.fill show under caller', () => {
  const wasm = buildModule({
    types: [[[], []]],
    funcs: [{
      type: 0,
      code: [
        0x41, ...s32(4096), 0x41, ...s32(0), 0x41, ...s32(4096), 0xfc, 10, 0, 0,
        0x41, ...s32(8192), 0x41, ...s32(7), 0x41, ...s32(256), 0xfc, 11, 0,
      ],
    }],
    exports: [['run', 0]],
    names: [[0, 'trainworld_sim[0]::mod::copier']],
  });
  const { exports, byName } = instantiate(wasm);
  exports.run();
  assert.equal(byName()['mod::copier'].bytes, 4096 + 256);
});

test('library work splits across callers and stays with caller after game callback', () => {
  const wasm = buildModule({
    types: [[[], []], [[0x7f], []]],
    funcs: [
      { type: 0, code: [0x41, ...s32(10), 0x10, 2] },
      { type: 0, code: [0x41, ...s32(20), 0x10, 2] },
      {
        type: 1,
        code: [
          0x10, 3,
          0x41, ...s32(128), 0x41, ...s32(0), 0x41, ...s32(128), 0xfc, 10, 0, 0,
          0x20, 0x00, 0x1a,
        ],
      },
      { type: 0, code: [0x01] },
    ],
    exports: [['a', 0], ['b', 1]],
    names: [
      [0, 'trainworld_sim[0]::mod::game_a'],
      [1, 'trainworld_sim[0]::mod::game_b'],
      [2, 'alloc[0]::vec::lib_work'],
      [3, 'trainworld_sim[0]::mod::game_cb'],
    ],
  });
  const { exports, counts, byName } = instantiate(wasm);
  exports.a();
  const afterA = byName();
  assert.equal(afterA['mod::game_a'].bytes, 128);
  assert.equal(afterA['mod::game_cb'].bytes, 0);
  assert.equal(afterA['mod::game_b'], undefined);

  counts.fill(0n);
  exports.b();
  const afterB = byName();
  assert.equal(afterB['mod::game_b'].bytes, 128);
  assert.equal(afterB['mod::game_cb'].bytes, 0);
  assert.equal(afterB['mod::game_a'], undefined);
});

test('allocator work and its helper bytes show under nobody', () => {
  const wasm = buildModule({
    types: [[[], []]],
    funcs: [
      {
        type: 0,
        code: [
          0x10, 1,
          0x41, ...s32(64), 0x41, ...s32(0), 0x41, ...s32(64), 0xfc, 10, 0, 0,
        ],
      },
      { type: 0, code: [0x10, 2] },
      {
        type: 0,
        code: [
          0x41, ...s32(1024), 0x41, ...s32(0), 0x41, ...s32(2048), 0xfc, 10, 0, 0,
          0x41, ...s32(4096), 0x41, ...s32(0), 0x41, ...s32(512), 0xfc, 11, 0,
        ],
      },
    ],
    exports: [['run', 0]],
    names: [
      [0, 'trainworld_sim[0]::mod::game_fn'],
      [1, '<dlmalloc[0123456789abcdef]::dlmalloc::Dlmalloc>::malloc'],
      [2, 'core[0123456789abcdef]::ptr::copy_helper'],
    ],
  });
  const { exports, byName } = instantiate(wasm);
  exports.run();
  assert.equal(byName()['mod::game_fn'].bytes, 64);
});

test('early return and br to function end both restore caller cur_fn', () => {
  const wasm = buildModule({
    types: [[[], [0x7f]], [[0x7f], [0x7f]]],
    funcs: [
      {
        type: 0,
        code: [
          0x41, 0x00, 0x10, 1,
          0x41, ...s32(32), 0x41, 0x00, 0x41, ...s32(32), 0xfc, 10, 0, 0,
          0x41, 0x01, 0x10, 1,
          0x41, ...s32(64), 0x41, 0x00, 0x41, ...s32(32), 0xfc, 10, 0, 0,
          0x6a,
        ],
      },
      {
        type: 1,
        code: [
          0x20, 0x00, 0x45,
          0x04, 0x40,
          0x41, 0x07, 0x0f,
          0x0b,
          0x41, 0x09, 0x0c, 0x00,
        ],
      },
    ],
    exports: [['run', 0]],
    names: [
      [0, 'trainworld_sim[0]::mod::caller'],
      [1, 'trainworld_sim[0]::mod::callee'],
    ],
  });
  const { exports, byName } = instantiate(wasm);
  assert.equal(exports.run(), 16);
  const res = byName();
  assert.equal(res['mod::caller'].bytes, 64);
  assert.equal(res['mod::callee'].bytes, 0);
  assert.equal(res['mod::caller'].instrs, 13);
  assert.equal(res['mod::callee'].instrs, 10);
});

test('hashmap_random_keys is replaced with fixed deterministic keys', () => {
  const wasm = buildModule({
    types: [[[0x7f], []]],
    funcs: [{ type: 0, code: [0x01] }],
    exports: [['keys', 0]],
    names: [[0, 'std[0123456789abcdef]::sys::random::unsupported::hashmap_random_keys']],
  });
  const { exports } = instantiate(wasm);
  exports.keys(0);
  const dv = new DataView(exports.memory.buffer);
  const k0 = dv.getBigUint64(0, true);
  const k1 = dv.getBigUint64(8, true);
  assert.notEqual(k0, 0n);
  assert.notEqual(k1, 0n);
  assert.notEqual(k0, k1);
});

test('unknown instruction throws an error naming the function', () => {
  const wasm = buildModule({
    types: [[[], []]],
    funcs: [{ type: 0, code: [0xfe, 0x00] }],
    exports: [['bad', 0]],
    names: [[0, 'trainworld_sim[0]::mod::bad_op_fn']],
  });
  assert.throws(() => countedWasm(wasm), /bad_op_fn/);
});
