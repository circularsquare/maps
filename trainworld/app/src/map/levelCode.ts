// T-3157, T-3691, T-4711: `Strokes.level` packs a segment's heights at its start and end in one float, start * LEVEL_SPAN
// + end (24 bits, exact in a float32), each in 12 bits as 1/LEVEL_STEPS of a level (`LEVEL_M`) from level -LEVEL_FROM: -102 to
// +102.75, room for every level and the ramps between (exact for fifths of a level). The stroke shader blends the level
// colours along it from the same numbers.

import { fifths, LEVEL_M } from "../game/types";

export const LEVEL_STEPS = 20;
export const LEVEL_FROM = 102;
const LEVEL_SPAN = 4096;

/** The code of a segment from height `z0` to `z1`, m. */
export const levelCode = (z0: number, z1: number) => {
  const q = (z: number) => Math.max(0, Math.min(LEVEL_SPAN - 1, Math.round((z / LEVEL_M + LEVEL_FROM) * LEVEL_STEPS)));
  return q(z0) * LEVEL_SPAN + q(z1);
};

/** The code of a segment from level `a` to level `b`. */
export const levelsCode = (a: number, b: number) => levelCode(a * LEVEL_M, b * LEVEL_M);

/** The height in levels a code has at its start (`end` 0) or its end (1). */
export const levelOfCode = (code: number, end: 0 | 1) => (end ? code % LEVEL_SPAN : Math.floor(code / LEVEL_SPAN)) / LEVEL_STEPS - LEVEL_FROM;

/** The level, to the nearest fifth, a packed segment starts at. */
export const levelAtStart = (code: number) => fifths(levelOfCode(code, 0));

/** GLSL: the height in levels at the start (`end` 0) or the end (1) of code `c`, a float. */
export const LEVEL_OF_GLSL = (c: string, end: 0 | 1) => {
  const hi = `floor(${c} / ${LEVEL_SPAN.toFixed(1)})`; // i18n-ignore: GLSL
  return `(${end ? `(${c} - ${hi} * ${LEVEL_SPAN.toFixed(1)})` : hi} / ${LEVEL_STEPS.toFixed(1)} - ${LEVEL_FROM.toFixed(1)})`;
};
