// T-7059: docs/ui-map.md "Blueprint track, line colours and marks" and docs/ui-map.md "Picking" —
// grade-mark visibility parity between GRADE_MARKS_VS, markRadius, and markAt, plus tram-crossing
// decoding parity between markData.ts and GRADE_MARKS_FS.
const g = globalThis as { location?: unknown; document?: unknown };
g.location ??= { search: "", hash: "" };
g.document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };

import { LEVEL_MAX } from "../game/types";
import { CROSS_TRAM, CROSS_TRAMS_GLSL, crossTrams, M_BAD, M_CONVERGE, M_CROSSING, M_DIVERGE, M_JUNCTION, M_LOOSE, M_PORTAL, M_RAMP, M_RAMPEND, M_REPEAT, M_TOWER, M_XO, MARK_STRIDE, packCross } from "./markData";
import type { Overlay } from "./overlay";
import { hidden, LEVEL_HIDDEN_GLSL, levelHidden } from "./visibility";
import type { MarkView } from "./gradeMarks";

await import("../game/clock");
const { display, tool } = await import("../game/ui");
const { flatMode, GRADE_MARKS_FS, GRADE_MARKS_VS, markAt, markRadii, markRadius } = await import("./gradeMarks");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

/** Extract a top-level GLSL function body by name from shader source. */
function glslFn(src: string, retType: string, name: string): string {
  const m = src.match(new RegExp(`${retType}\\s+${name}\\s*\\(([^)]*)\\)\\s*\\{([^}]*)\\}`));
  assert(m, `missing GLSL function ${name}`);
  return m[2];
}

/** Translate the small GLSL subset used in markRadius / levelHidden / crossTrams to JS. */
function glslToJs(body: string): string {
  return body
    .replace(/\b(?:int|float|bool|vec2)\s+(?=[a-zA-Z_])/g, "let ")
    .replace(/\bint\s*\(/g, "glslInt(")
    .replace(/\bround\s*\(/g, "glslRound(")
    .replace(/\bclamp\s*\(/g, "glslClamp(");
}

const glslHelpers = {
  glslInt: (x: number) => Math.trunc(x),
  glslRound: (x: number) => {
    const f = Math.floor(x), d = x - f;
    return d < 0.5 ? f : d > 0.5 ? f + 1 : (f & 1) === 0 ? f : f + 1;
  },
  glslClamp: (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x)),
};

// 1. Source hygiene: shared GLSL helpers are embedded once, with no inline duplicates.
assert(GRADE_MARKS_VS.split(LEVEL_HIDDEN_GLSL).length === 2, "GRADE_MARKS_VS embeds LEVEL_HIDDEN_GLSL once");
assert(!GRADE_MARKS_VS.replace(LEVEL_HIDDEN_GLSL, "").includes("u_level_hide >>"), "no inline u_level_hide shift in GRADE_MARKS_VS");
assert(GRADE_MARKS_FS.split(CROSS_TRAMS_GLSL).length === 2, "GRADE_MARKS_FS embeds CROSS_TRAMS_GLSL once");
assert(!GRADE_MARKS_FS.replace(CROSS_TRAMS_GLSL, "").includes(String(CROSS_TRAM)), "no inline CROSS_TRAM literal in GRADE_MARKS_FS");

// 2. Tram-crossing decoding parity: markData.ts crossTrams vs GRADE_MARKS_FS crossTrams.
const fsCrossTrams = new Function(
  "packed", "glslInt", "glslRound", "glslClamp",
  glslToJs(glslFn(GRADE_MARKS_FS, "int", "crossTrams")),
) as (packed: number, i: typeof glslHelpers.glslInt, r: typeof glslHelpers.glslRound, c: typeof glslHelpers.glslClamp) => number;

for (let fifth = -3 * 5; fifth <= 3 * 5; fifth++) {
  const level = fifth / 5;
  for (const trams of [0, 1, 2]) {
    const packed = packCross(level, trams);
    const cpu = crossTrams(packed);
    const gpu = fsCrossTrams(packed, glslHelpers.glslInt, glslHelpers.glslRound, glslHelpers.glslClamp);
    assert(cpu === trams && gpu === trams, `crossTrams mismatch at level=${level} trams=${trams}: cpu=${cpu} gpu=${gpu}`);
  }
}

// 2b. flatMode mapping (shared by rendererDraw, markAt, and endMarkers.badged).
assert(flatMode(false, false) === 0 && flatMode(false, true) === 0, "flatMarks=false gives 0");
assert(flatMode(true, false) === 1 && flatMode(undefined, false) === 1 && flatMode(undefined, undefined) === 1, "active-only gives 1");
assert(flatMode(true, true) === 2 && flatMode(undefined, true) === 2, "allFlatMarks gives 2");

// 2c. A cable tower's own two numbers reach the shader, and it finds its wires round the bend: `along` m from the middle, `off` m out.
assert(MARK_STRIDE === 8 && GRADE_MARKS_VS.includes("in vec4 a_mark;") && GRADE_MARKS_VS.includes("in vec4 a_style;"), "a mark is two vec4");
type V2 = { x: number; y: number };
const wireAt = new Function("p", "h", "r", "o", `const { sin, cos, max } = Math, atan = Math.atan2, length = (v) => Math.hypot(v.x, v.y), vec2 = (x, y) => ({ x, y });
  ${glslToJs(glslFn(GRADE_MARKS_FS, "vec2", "wireAt"))}`) as (p: V2, h: number, r: number, o: number) => V2;
for (const deg of [0, 5, 90, 150, 176]) {
  for (const o of [-2, 2]) {
    for (const along of [0, 0.3, 1, 2, 6]) {
      for (const off of [-0.2, 0, 0.2]) {
        const h = deg * Math.PI / 360, r = deg ? 3 : 0, R = r + o, turned = deg ? Math.min(h, along / R) : 0, past = deg ? Math.max(0, along - R * h) : along;
        const out = deg ? R + off : o + off;
        const p = { x: Math.sin(turned) * (deg ? out : 0) + Math.cos(turned) * past, y: Math.cos(turned) * out - Math.sin(turned) * past - r };
        const at = wireAt(p, h, r, o);
        assert(Math.abs(at.x - along) < 1e-9 && Math.abs(at.y - off) < 1e-9, `wire ${o} of a ${deg} degree bend: ${at.x}, ${at.y} for ${along}, ${off}`);
      }
    }
  }
}

// 3. Visibility & radius parity: GRADE_MARKS_VS markRadius vs TS markRadius and markAt.
const vsLevelHiddenBody = glslToJs(glslFn(GRADE_MARKS_VS, "bool", "levelHidden"));
const vsMarkRadiusBody = glslToJs(glslFn(GRADE_MARKS_VS, "float", "markRadius"));
const vsMarkRadius = new Function(
  "shape", "styleX", "level", "u_r", "u_rw", "u_tower", "u_xo", "u_ends", "u_ramps", "u_flat", "u_no_bp", "u_level_hide",
  "glslInt", "glslRound", "glslClamp",
  `function levelHidden(l) { ${vsLevelHiddenBody} }\n${vsMarkRadiusBody}`,
) as (
  shape: number, styleX: number, level: number,
  u_r: { x: number; y: number; z: number }, u_rw: number[], u_tower: { x: number; y: number; z: number }, u_xo: { x: number; y: number; z: number },
  u_ends: number, u_ramps: number, u_flat: number, u_no_bp: number, u_level_hide: number,
  i: typeof glslHelpers.glslInt, r: typeof glslHelpers.glslRound, c: typeof glslHelpers.glslClamp,
) => number;

const fakeOverlay = {
  toScreenInto(x: number, y: number, out: Float64Array) {
    out[0] = x;
    out[1] = y;
  },
} as unknown as Overlay;

const allShapes = [M_CROSSING, M_JUNCTION, M_RAMP, M_PORTAL, M_BAD, M_CONVERGE, M_DIVERGE, M_REPEAT, M_RAMPEND, M_LOOSE, M_TOWER, M_XO];
const styleXs = [0, 1, 2, 3];
const levels = [-3, -1, 0, packCross(0, 1), packCross(0, 2), 0.6, 1, 3];
const levelMasks = [0, 1 << (-3 + LEVEL_MAX), 1 << LEVEL_MAX, 1 << (1 + LEVEL_MAX), 1 << (3 + LEVEL_MAX), (1 << (2 * LEVEL_MAX + 1)) - 1];
const zooms = [8, 10, 12];
const rwZeros = new Array<number>(12).fill(0);

const prevDisplay = display.peek();
const prevTool = tool.peek();
const prevLevels = hidden.levels;
const prevBp = hidden.blueprints;

let checked = 0;
try {
  for (const zoom of zooms) {
    const radii = markRadii(zoom);
    const u_r = { x: radii[0], y: radii[1], z: radii[2] };
    for (const flat of [0, 1, 2] as const) {
      for (const ramps of [false, true]) {
        for (const noBp of [false, true]) {
          for (const levelHide of levelMasks) {
            display.value = { ...prevDisplay, flatMarks: flat > 0, rampMarks: ramps };
            tool.value = flat === 2 ? "track" : "select";
            hidden.levels = levelHide;
            hidden.blueprints = noBp;
            const view: MarkView = { radii, flat, ramps, noBp, levelHide };
            for (const shape of allShapes) {
              for (const styleX of styleXs) {
                for (const level of levels) {
                  const gpuR = vsMarkRadius(
                    shape, styleX, level, u_r, rwZeros, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 },
                    0, ramps ? 1 : 0, flat, noBp ? 1 : 0, levelHide,
                    glslHelpers.glslInt, glslHelpers.glslRound, glslHelpers.glslClamp,
                  );
                  const cpuR = markRadius(shape, styleX, level, view);
                  assert(cpuR === gpuR, `markRadius mismatch: shape=${shape} styleX=${styleX} level=${level} zoom=${zoom} flat=${flat} ramps=${ramps} noBp=${noBp} hide=${levelHide}: cpu=${cpuR} gpu=${gpuR}`);
                  const marks = new Float32Array([100, 100, shape, 0, styleX, level, -1, 0]);
                  const picked = markAt(fakeOverlay, marks, 100, 100, zoom) >= 0;
                  const drawn = gpuR > 0;
                  assert(picked === drawn, `markAt vs VS mismatch: shape=${shape} styleX=${styleX} level=${level} zoom=${zoom} flat=${flat} ramps=${ramps} noBp=${noBp} hide=${levelHide}: picked=${picked} drawn=${drawn}`);
                  if (shape === M_JUNCTION && !noBp && levelHide === 0 && radii[0] > 0) {
                    const bpBadged = markRadius(M_JUNCTION, styleX, level, { radii: [1, 0, 0], flat, ramps: false, noBp: false, levelHide: 0 }) > 0;
                    const bpDrawn = ((Math.round(styleX) & 1) === 1) && drawn;
                    assert(bpBadged === bpDrawn, `badged vs VS mismatch: styleX=${styleX} level=${level} flat=${flat}: bpBadged=${bpBadged} bpDrawn=${bpDrawn}`);
                  }
                  if (shape === M_TOWER) {
                    // it is as wide as its double track, whatever the settings for track issues and ramps say
                    const shown = !(noBp && (Math.round(styleX) & 1) === 1) && !levelHidden(level, levelHide);
                    const r = vsMarkRadius(shape, styleX, level, u_r, rwZeros, { x: 6, y: 2, z: 4 }, { x: 0, y: 0, z: 0 }, 0, ramps ? 1 : 0, flat, noBp ? 1 : 0, levelHide,
                      glslHelpers.glslInt, glslHelpers.glslRound, glslHelpers.glslClamp);
                    assert(r === (shown ? (Math.round(styleX) & 1 ? 5 : 4) : 0), `tower radius ${r}: styleX=${styleX} level=${level} noBp=${noBp} hide=${levelHide}`);
                  }
                  if (shape === M_XO) {
                    const shown = !(noBp && (Math.round(styleX) & 1) === 1) && !levelHidden(level, levelHide);
                    const r = vsMarkRadius(shape, styleX, level, u_r, rwZeros, { x: 0, y: 0, z: 0 }, { x: 6, y: 2.5, z: 1 }, 0, ramps ? 1 : 0, flat, noBp ? 1 : 0, levelHide,
                      glslHelpers.glslInt, glslHelpers.glslRound, glslHelpers.glslClamp);
                    assert(r === (shown ? 6 : 0), `xo radius ${r}: styleX=${styleX} level=${level} noBp=${noBp} hide=${levelHide}`);
                    const rFaded = vsMarkRadius(shape, styleX, level, u_r, rwZeros, { x: 0, y: 0, z: 0 }, { x: 6, y: 2.5, z: 0 }, 0, ramps ? 1 : 0, flat, noBp ? 1 : 0, levelHide,
                      glslHelpers.glslInt, glslHelpers.glslRound, glslHelpers.glslClamp);
                    assert(rFaded === 0, `faded xo radius ${rFaded}`);
                  }
                  checked++;
                }
              }
            }
          }
        }
      }
    }
  }
} finally {
  display.value = prevDisplay;
  tool.value = prevTool;
  hidden.levels = prevLevels;
  hidden.blueprints = prevBp;
}

console.log(`gradeMarks.test: ok (${checked} visibility cases)`);
