// Rewrites a WebAssembly module in memory to count instructions executed and
// memory.copy/memory.fill bytes per game function into a second exported memory.
// Nothing on disk is modified. Unknown opcodes throw with the function name.

export const COUNTS_EXPORT = '__tw_counts';

const HEADER = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
const HASH_KEY_0 = 0x123456789abcdef0n;
const HASH_KEY_1 = 0x0fedcba987654321n;

class ByteBuf {
  constructor(cap = 256) {
    this.buf = new Uint8Array(cap);
    this.len = 0;
  }
  grow(need) {
    if (this.len + need <= this.buf.length) return;
    let cap = this.buf.length;
    while (cap < this.len + need) cap *= 2;
    const next = new Uint8Array(cap);
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
  }
  u8(b) {
    this.grow(1);
    this.buf[this.len++] = b;
  }
  bytes(arr) {
    this.grow(arr.length);
    this.buf.set(arr, this.len);
    this.len += arr.length;
  }
  u32(v) {
    v >>>= 0;
    this.grow(5);
    do {
      let b = v & 0x7f;
      v >>>= 7;
      if (v) b |= 0x80;
      this.buf[this.len++] = b;
    } while (v);
  }
  s32(v) {
    v |= 0;
    this.grow(5);
    for (;;) {
      const b = v & 0x7f;
      v >>= 7;
      if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
        this.buf[this.len++] = b;
        return;
      }
      this.buf[this.len++] = b | 0x80;
    }
  }
  s64(v) {
    v = BigInt(v);
    this.grow(10);
    for (;;) {
      const b = Number(v & 0x7fn);
      v >>= 7n;
      if ((v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0)) {
        this.buf[this.len++] = b;
        return;
      }
      this.buf[this.len++] = b | 0x80;
    }
  }
  str(s) {
    const enc = new TextEncoder().encode(s);
    this.u32(enc.length);
    this.bytes(enc);
  }
  slice() {
    return this.buf.subarray(0, this.len);
  }
}

class Reader {
  constructor(bytes, pos = 0, end = bytes.length) {
    this.b = bytes;
    this.p = pos;
    this.end = end;
  }
  u8() { return this.b[this.p++]; }
  u32() {
    let v = 0, s = 0;
    for (;;) {
      const b = this.b[this.p++];
      v |= (b & 0x7f) << s;
      if (!(b & 0x80)) return v >>> 0;
      s += 7;
    }
  }
  skipLeb() {
    while (this.b[this.p++] & 0x80) {}
  }
  skipMemarg() {
    const flags = this.u32();
    if (flags & 0x40) this.u32();
    this.u32();
  }
  str() {
    const n = this.u32();
    const s = new TextDecoder().decode(this.b.subarray(this.p, this.p + n));
    this.p += n;
    return s;
  }
}

function parseSections(bytes) {
  if (bytes.length < 8 || bytes[0] !== 0x00 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
    throw new Error('Not a WebAssembly binary');
  }
  const r = new Reader(bytes, 8);
  const sections = [];
  while (r.p < r.end) {
    const id = r.u8();
    const len = r.u32();
    const start = r.p;
    const end = start + len;
    let customName = null;
    if (id === 0) {
      const nr = new Reader(bytes, start, end);
      customName = nr.str();
    }
    sections.push({ id, customName, payload: bytes.subarray(start, end) });
    r.p = end;
  }
  return sections;
}

export function readFunctionNames(bytes) {
  const sections = parseSections(bytes);
  const names = new Map();
  for (const sec of sections) {
    if (sec.id !== 0 || sec.customName !== 'name') continue;
    const r = new Reader(sec.payload);
    r.str(); // "name"
    while (r.p < r.end) {
      const subId = r.u8();
      const subLen = r.u32();
      const subEnd = r.p + subLen;
      if (subId === 1) {
        const count = r.u32();
        for (let i = 0; i < count; i++) {
          const idx = r.u32();
          names.set(idx, r.str());
        }
      }
      r.p = subEnd;
    }
  }
  return names;
}

export function hasFunctionNames(bytes) {
  return readFunctionNames(bytes).size > 0;
}

function stripBalancedAngles(s, turbofishOnly) {
  let out = '';
  for (let i = 0; i < s.length; i++) {
    if (turbofishOnly) {
      if (s[i] === ':' && s[i + 1] === ':' && s[i + 2] === '<') {
        let depth = 1;
        i += 3;
        while (i < s.length && depth > 0) {
          if (s[i] === '<') depth++;
          else if (s[i] === '>') depth--;
          i++;
        }
        i--;
        continue;
      }
    } else if (s[i] === '<') {
      let depth = 1;
      i++;
      while (i < s.length && depth > 0) {
        if (s[i] === '<') depth++;
        else if (s[i] === '>') depth--;
        i++;
      }
      i--;
      continue;
    }
    out += s[i];
  }
  return out;
}

export function foldGameName(raw) {
  let s = raw
    .replace(/\[[0-9a-f]{16}\]/g, '')
    .replace(/trainworld_sim\[[^\]]*\]/g, 'trainworld_sim')
    .replace(/\[\d+\]$/, '');
  s = stripBalancedAngles(s, true);
  while (/::(?:\{closure#[^}]+\}|\{\{closure\}\})$/.test(s)) {
    s = s.replace(/::(?:\{closure#[^}]+\}|\{\{closure\}\})$/, '');
  }
  if (s.startsWith('<')) {
    let depth = 0, close = -1, asPos = -1;
    for (let i = 0; i < s.length; i++) {
      if (s[i] === '<') depth++;
      else if (s[i] === '>') { depth--; if (depth === 0) { close = i; break; } }
      else if (depth === 1 && s.startsWith(' as ', i)) asPos = i;
    }
    if (close > 0) {
      const rest = s.slice(close + 1);
      if (asPos > 0) {
        const selfPart = stripBalancedAngles(s.slice(1, asPos), false).replace(/^trainworld_sim::/, '');
        const traitPart = stripBalancedAngles(s.slice(asPos + 4, close), false);
        const shortTrait = traitPart.split('::').at(-1);
        return `<${selfPart} as ${shortTrait}>${rest}`;
      }
      const selfPart = stripBalancedAngles(s.slice(1, close), false).replace(/^trainworld_sim::/, '');
      return `${selfPart}${rest}`;
    }
  }
  return stripBalancedAngles(s, false).replace(/^trainworld_sim::/, '');
}

export function classifyFunction(name) {
  if (!name) return { kind: 'lib' };
  if (name === 'hashmap_random_keys' || name.endsWith('::hashmap_random_keys')) {
    return { kind: 'hashmap_random_keys' };
  }
  if (
    /dlmalloc\[/.test(name) ||
    name.startsWith('dlmalloc::') ||
    /::heap::/.test(name) ||
    /\b__rust_(?:alloc\w*|realloc|dealloc)\b/.test(name)
  ) {
    return { kind: 'alloc' };
  }
  if (/^<?trainworld_sim(?:\[[^\]]*\])?::/.test(name)) {
    return { kind: 'game', folded: foldGameName(name) };
  }
  return { kind: 'lib' };
}

function parseTypes(payload) {
  const r = new Reader(payload);
  const n = r.u32();
  const types = [];
  for (let i = 0; i < n; i++) {
    const form = r.u8();
    if (form !== 0x60) throw new Error(`Unexpected type form 0x${form.toString(16)}`);
    const np = r.u32();
    const params = [...r.b.subarray(r.p, r.p + np)];
    r.p += np;
    const nr = r.u32();
    const results = [...r.b.subarray(r.p, r.p + nr)];
    r.p += nr;
    types.push({ params, results });
  }
  return types;
}

function encodeTypes(types) {
  const out = new ByteBuf(types.length * 8 + 16);
  out.u32(types.length);
  for (const t of types) {
    out.u8(0x60);
    out.u32(t.params.length);
    out.bytes(t.params);
    out.u32(t.results.length);
    out.bytes(t.results);
  }
  return out.slice();
}

function countImports(payload) {
  const r = new Reader(payload);
  const n = r.u32();
  let funcs = 0, mems = 0, globals = 0;
  for (let i = 0; i < n; i++) {
    r.str(); r.str();
    const kind = r.u8();
    if (kind === 0) { r.u32(); funcs++; }
    else if (kind === 1) { r.u8(); const f = r.u8(); r.u32(); if (f & 1) r.u32(); }
    else if (kind === 2) { const f = r.u8(); r.u32(); if (f & 1) r.u32(); mems++; }
    else if (kind === 3) { r.u8(); r.u8(); globals++; }
    else throw new Error(`Unknown import kind ${kind}`);
  }
  return { funcs, mems, globals };
}

function parseFuncTypes(payload) {
  const r = new Reader(payload);
  const n = r.u32();
  const out = new Uint32Array(n);
  for (let i = 0; i < n; i++) out[i] = r.u32();
  return out;
}

function appendMemorySection(payload, pages) {
  const out = new ByteBuf((payload ? payload.length : 1) + 16);
  if (!payload) {
    out.u32(1);
    out.u8(0x00);
    out.u32(pages);
    return { payload: out.slice(), memIdx: 0 };
  }
  const r = new Reader(payload);
  const count = r.u32();
  out.u32(count + 1);
  out.bytes(payload.subarray(r.p));
  out.u8(0x00);
  out.u32(pages);
  return { payload: out.slice(), memIdx: count };
}

function appendGlobalSection(payload, importedGlobals) {
  const out = new ByteBuf((payload ? payload.length : 1) + 16);
  let defined = 0;
  if (payload) {
    const r = new Reader(payload);
    defined = r.u32();
    out.u32(defined + 1);
    out.bytes(payload.subarray(r.p));
  } else {
    out.u32(1);
  }
  // mutable i32 global initialized to 0 (byte offset into counter memory)
  out.u8(0x7f);
  out.u8(0x01);
  out.u8(0x41);
  out.s32(0);
  out.u8(0x0b);
  return { payload: out.slice(), globalIdx: importedGlobals + defined };
}

function appendExportSection(payload, name, kind, idx) {
  const out = new ByteBuf((payload ? payload.length : 1) + name.length + 16);
  if (payload) {
    const r = new Reader(payload);
    const count = r.u32();
    out.u32(count + 1);
    out.bytes(payload.subarray(r.p));
  } else {
    out.u32(1);
  }
  out.str(name);
  out.u8(kind);
  out.u32(idx);
  return out.slice();
}

// Decode a single instruction starting at r.p. Returns { op, sub, start, end, isMemBytes }.
function decodeInstr(r, fnName) {
  const start = r.p;
  const op = r.u8();
  let sub = -1;
  let isMemBytes = false;

  if (op === 0x00 || op === 0x01 || op === 0x05 || op === 0x0b || op === 0x0f || op === 0x1a || op === 0x1b || op === 0xd1) {
    // no immediates
  } else if (op === 0x02 || op === 0x03 || op === 0x04) {
    r.skipLeb(); // blocktype (s33)
  } else if (op === 0x0c || op === 0x0d || op === 0x10 || (op >= 0x20 && op <= 0x26) || op === 0x3f || op === 0x40 || op === 0xd2) {
    r.u32();
  } else if (op === 0x0e) {
    const n = r.u32();
    for (let i = 0; i <= n; i++) r.u32();
  } else if (op === 0x11) {
    r.u32(); r.u32();
  } else if (op === 0x1c) {
    const n = r.u32();
    r.p += n;
  } else if (op >= 0x28 && op <= 0x3e) {
    r.skipMemarg();
  } else if (op === 0x41 || op === 0x42) {
    r.skipLeb();
  } else if (op === 0x43) {
    r.p += 4;
  } else if (op === 0x44) {
    r.p += 8;
  } else if (op >= 0x45 && op <= 0xc4) {
    // numeric & sign-extension ops: no immediates
  } else if (op === 0xd0) {
    r.skipLeb(); // heaptype
  } else if (op === 0xfc) {
    sub = r.u32();
    if (sub <= 7) {
      // saturating trunc: no immediates
    } else if (sub === 8 || sub === 10 || sub === 12 || sub === 14) {
      r.u32(); r.u32();
      if (sub === 10) isMemBytes = true; // memory.copy
    } else if (sub === 9 || sub === 11 || sub === 13 || (sub >= 15 && sub <= 17)) {
      r.u32();
      if (sub === 11) isMemBytes = true; // memory.fill
    } else {
      throw new Error(`Unknown WASM 0xfc sub-opcode ${sub} in ${fnName}`);
    }
  } else if (op === 0xfd) {
    sub = r.u32();
    if (sub <= 11 || sub === 92 || sub === 93) {
      r.skipMemarg();
    } else if (sub === 12 || sub === 13) {
      r.p += 16;
    } else if (sub >= 21 && sub <= 34) {
      r.p += 1;
    } else if (sub >= 84 && sub <= 91) {
      r.skipMemarg();
      r.p += 1;
    } else if ((sub >= 14 && sub <= 20) || (sub >= 35 && sub <= 83) || (sub >= 94 && sub <= 255)) {
      // SIMD lane/arithmetic/bitmask ops: no immediates
    } else {
      throw new Error(`Unknown WASM 0xfd sub-opcode ${sub} in ${fnName}`);
    }
  } else {
    throw new Error(`Unknown WASM opcode 0x${op.toString(16)} in ${fnName}`);
  }
  return { op, sub, start, end: r.p, isMemBytes };
}

function emitAddInstrs(out, curFnGlobal, countMem, totalLocal) {
  out.u8(0x23); out.u32(curFnGlobal);        // global.get $cur_fn
  out.u8(0x23); out.u32(curFnGlobal);        // global.get $cur_fn
  out.u8(0x29); out.u32(0x43); out.u32(countMem); out.u32(0); // i64.load mem=countMem align=3 offset=0
  out.u8(0x20); out.u32(totalLocal);
  out.u8(0x7c);                              // i64.add
  out.u8(0x37); out.u32(0x43); out.u32(countMem); out.u32(0); // i64.store mem=countMem align=3 offset=0
}

function emitAddBytes(out, curFnGlobal, countMem, tmpLenLocal) {
  out.u8(0x22); out.u32(tmpLenLocal);        // local.tee $tmp_len
  out.u8(0x23); out.u32(curFnGlobal);        // global.get $cur_fn
  out.u8(0x23); out.u32(curFnGlobal);        // global.get $cur_fn
  out.u8(0x29); out.u32(0x43); out.u32(countMem); out.u32(8); // i64.load mem=countMem align=3 offset=8
  out.u8(0x20); out.u32(tmpLenLocal);        // local.get $tmp_len
  out.u8(0xad);                              // i64.extend_i32_u
  out.u8(0x7c);                              // i64.add
  out.u8(0x37); out.u32(0x43); out.u32(countMem); out.u32(8); // i64.store mem=countMem align=3 offset=8
}

function buildHashmapKeysBody(type, fnName) {
  if (type.params.length !== 1 || type.params[0] !== 0x7f || type.results.length !== 0) {
    throw new Error(`Unexpected hashmap_random_keys signature in ${fnName}: params=${type.params} results=${type.results}`);
  }
  const out = new ByteBuf(64);
  out.u32(0); // 0 local decls
  out.u8(0x20); out.u32(0);
  out.u8(0x42); out.s64(HASH_KEY_0);
  out.u8(0x37); out.u32(3); out.u32(0);
  out.u8(0x20); out.u32(0);
  out.u8(0x42); out.s64(HASH_KEY_1);
  out.u8(0x37); out.u32(3); out.u32(8);
  out.u8(0x0b);
  return out.slice();
}

function isBlockSplitOp(op) {
  return op === 0x00 || op === 0x03 || op === 0x04 || op === 0x05 || op === 0x0b ||
    op === 0x0c || op === 0x0d || op === 0x0e || op === 0x0f;
}

function rewriteBody(bodyBytes, type, cls, slotOffset, fnName, curFnGlobal, countMem, getBlockType) {
  if (cls.kind === 'hashmap_random_keys') {
    return buildHashmapKeysBody(type, fnName);
  }
  const r = new Reader(bodyBytes);
  const localDeclCount = r.u32();
  const localDeclsStart = r.p;
  let existingLocals = type.params.length;
  for (let i = 0; i < localDeclCount; i++) {
    existingLocals += r.u32();
    r.u8(); // valtype
  }
  const codeStart = r.p;

  const instrs = [];
  let hasMemBytes = false;
  while (r.p < r.end) {
    const ins = decodeInstr(r, fnName);
    if (ins.isMemBytes) hasMemBytes = true;
    instrs.push(ins);
  }
  if (!instrs.length || instrs[instrs.length - 1].op !== 0x0b) {
    throw new Error(`Function body does not end with 0x0b in ${fnName}`);
  }
  // Drop the trailing function-closing `end`; we emit our own closing sequence.
  const bodyInstrs = instrs.slice(0, -1);

  const wrapCurFn = cls.kind === 'game' || cls.kind === 'alloc';
  const countWork = cls.kind !== 'alloc';
  const needTmpLen = countWork && hasMemBytes;

  const addedI32 = (wrapCurFn ? 1 : 0) + (needTmpLen ? 1 : 0);
  const prevLocal = existingLocals;
  const tmpLenLocal = existingLocals + (wrapCurFn ? 1 : 0);

  const out = new ByteBuf(bodyBytes.length * 2 + 64);
  const totalLocal = existingLocals + addedI32;
  out.u32(localDeclCount + Number(addedI32 > 0) + Number(countWork));
  out.bytes(bodyBytes.subarray(localDeclsStart, codeStart));
  if (addedI32 > 0) {
    out.u32(addedI32);
    out.u8(0x7f);
  }
  if (countWork) {
    out.u32(1);
    out.u8(0x7e);
  }

  if (wrapCurFn) {
    out.u8(0x23); out.u32(curFnGlobal);   // global.get $cur_fn
    out.u8(0x21); out.u32(prevLocal);     // local.set $prev_fn
    out.u8(0x41); out.s32(slotOffset);    // i32.const slotOffset
    out.u8(0x24); out.u32(curFnGlobal);   // global.set $cur_fn
  }
  // All exits share one counter write. Nested calls (including recursion) can
  // credit the same slot, so add this invocation's local total to it on exit.
  out.u8(0x02);
  getBlockType(type.results, out);
  let depth = 0;

  // Group into straight-line runs so each basic block gets one counter add at its start.
  let i = 0;
  while (i < bodyInstrs.length) {
    let j = i;
    while (j < bodyInstrs.length) {
      const op = bodyInstrs[j].op;
      j++;
      if (isBlockSplitOp(op)) break;
    }
    if (countWork) {
      // Do not count a lone structural `else` or `end` as work.
      let runCount = 0;
      for (let k = i; k < j; k++) {
        const op = bodyInstrs[k].op;
        if (op !== 0x05 && op !== 0x0b) runCount++;
      }
      if (runCount > 0) {
        out.u8(0x20); out.u32(totalLocal);
        out.u8(0x42); out.s64(runCount);
        out.u8(0x7c);
        out.u8(0x21); out.u32(totalLocal);
      }
    }
    for (let k = i; k < j; k++) {
      const ins = bodyInstrs[k];
      if (needTmpLen && ins.isMemBytes) {
        emitAddBytes(out, curFnGlobal, countMem, tmpLenLocal);
      }
      if (ins.op === 0x0f) {
        out.u8(0x0c); out.u32(depth);
        continue;
      }
      if (ins.op === 0x02 || ins.op === 0x03 || ins.op === 0x04) depth++;
      if (ins.op === 0x0b) depth--;
      out.bytes(bodyBytes.subarray(ins.start, ins.end));
    }
    i = j;
  }

  out.u8(0x0b);
  if (countWork) emitAddInstrs(out, curFnGlobal, countMem, totalLocal);
  if (wrapCurFn) {
    out.u8(0x20); out.u32(prevLocal);     // local.get $prev_fn
    out.u8(0x24); out.u32(curFnGlobal);   // global.set $cur_fn
  }
  out.u8(0x0b);                           // end function
  return out.slice();
}

export function countedWasm(bytes) {
  const input = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const sections = parseSections(input);
  const fnNames = readFunctionNames(input);
  if (fnNames.size === 0) {
    throw new Error('WASM module has no function name section');
  }

  const typeSec = sections.find((s) => s.id === 1);
  const importSec = sections.find((s) => s.id === 2);
  const funcSec = sections.find((s) => s.id === 3);
  const codeSec = sections.find((s) => s.id === 10);
  if (!typeSec || !funcSec || !codeSec) {
    throw new Error('WASM module is missing required type/function/code sections');
  }

  const types = parseTypes(typeSec.payload);
  const imports = importSec ? countImports(importSec.payload) : { funcs: 0, mems: 0, globals: 0 };
  const funcTypes = parseFuncTypes(funcSec.payload);

  // Slot 0 is the unreported sink (library/allocator/top-level).
  const slotNames = [''];
  const slotByName = new Map();
  const classes = new Array(funcTypes.length);
  const offsets = new Int32Array(funcTypes.length);
  for (let i = 0; i < funcTypes.length; i++) {
    const fullIdx = imports.funcs + i;
    const rawName = fnNames.get(fullIdx) || '';
    const cls = classifyFunction(rawName);
    classes[i] = cls;
    if (cls.kind === 'game') {
      let slot = slotByName.get(cls.folded);
      if (slot === undefined) {
        slot = slotNames.length;
        slotNames.push(cls.folded);
        slotByName.set(cls.folded, slot);
      }
      offsets[i] = slot * 16;
    } else {
      offsets[i] = 0;
    }
  }

  const slotCount = slotNames.length;
  const counterPages = Math.max(1, Math.ceil((slotCount * 16) / 65536));

  let typesChanged = false;
  const getBlockType = (results, out) => {
    if (results.length === 0) { out.u8(0x40); return; }
    if (results.length === 1) { out.u8(results[0]); return; }
    let idx = types.findIndex((t) => t.params.length === 0 && t.results.length === results.length && t.results.every((v, k) => v === results[k]));
    if (idx < 0) {
      idx = types.length;
      types.push({ params: [], results: [...results] });
      typesChanged = true;
    }
    out.s32(idx);
  };

  // Add counter memory, $cur_fn global, and export of counter memory.
  const memSec = sections.find((s) => s.id === 5);
  const memRes = appendMemorySection(memSec?.payload ?? null, counterPages);
  const countMem = imports.mems + memRes.memIdx;

  const globSec = sections.find((s) => s.id === 6);
  const globRes = appendGlobalSection(globSec?.payload ?? null, imports.globals);
  const curFnGlobal = globRes.globalIdx;

  const expSec = sections.find((s) => s.id === 7);
  const newExpPayload = appendExportSection(expSec?.payload ?? null, COUNTS_EXPORT, 0x02, countMem);

  // Rewrite Code section.
  const cr = new Reader(codeSec.payload);
  const bodyCount = cr.u32();
  if (bodyCount !== funcTypes.length) {
    throw new Error(`Function count mismatch: ${funcTypes.length} vs ${bodyCount}`);
  }
  const newCode = new ByteBuf(codeSec.payload.length * 2 + 1024);
  newCode.u32(bodyCount);
  for (let i = 0; i < bodyCount; i++) {
    const blen = cr.u32();
    const bodyBytes = codeSec.payload.subarray(cr.p, cr.p + blen);
    cr.p += blen;
    const fullIdx = imports.funcs + i;
    const rawName = fnNames.get(fullIdx) || `func_${fullIdx}`;
    const rewritten = rewriteBody(
      bodyBytes,
      types[funcTypes[i]],
      classes[i],
      offsets[i],
      rawName,
      curFnGlobal,
      countMem,
      getBlockType,
    );
    newCode.u32(rewritten.length);
    newCode.bytes(rewritten);
  }

  // Reassemble sections in canonical order, inserting missing Memory/Global/Export sections if absent.
  const out = new ByteBuf(input.length + newCode.len + 1024);
  out.bytes(HEADER);
  const emitSection = (id, payload) => {
    out.u8(id);
    out.u32(payload.length);
    out.bytes(payload);
  };

  let wroteMem = false, wroteGlob = false, wroteExp = false;
  for (const sec of sections) {
    if (!wroteMem && sec.id > 5) { emitSection(5, memRes.payload); wroteMem = true; }
    if (!wroteGlob && sec.id > 6) { emitSection(6, globRes.payload); wroteGlob = true; }
    if (!wroteExp && sec.id > 7) { emitSection(7, newExpPayload); wroteExp = true; }

    if (sec.id === 1 && typesChanged) {
      emitSection(1, encodeTypes(types));
    } else if (sec.id === 5) {
      emitSection(5, memRes.payload);
      wroteMem = true;
    } else if (sec.id === 6) {
      emitSection(6, globRes.payload);
      wroteGlob = true;
    } else if (sec.id === 7) {
      emitSection(7, newExpPayload);
      wroteExp = true;
    } else if (sec.id === 10) {
      emitSection(10, newCode.slice());
    } else {
      emitSection(sec.id, sec.payload);
    }
  }
  if (!wroteMem) emitSection(5, memRes.payload);
  if (!wroteGlob) emitSection(6, globRes.payload);
  if (!wroteExp) emitSection(7, newExpPayload);

  return { wasm: out.slice(), names: slotNames, slotCount, memoryExport: COUNTS_EXPORT };
}
