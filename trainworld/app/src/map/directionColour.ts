// T-6137, T-6152: the Direction view's colour of a track, by the way it heads on the map. The one source for the track
// strokes, their chevrons (both through `DIRECTION_GLSL`, fed `headingTable`) and the track hover's arrow
// (`directionRgb`), so the three cannot drift apart.

import { rgbf } from "../game/palette";
import type { ShadeColours } from "../game/shadeTable";

/** Table steps round the full turn; between them the shaders blend straight in RGB, close enough at 11.25 degrees. */
export const HEADING_STEPS = 32;
/** How far an automatic track's colour is mixed toward the casing (Anita 12-11: 25% less than T-6137's 0.45). */
export const DIRECTION_PALE = 0.3375;

type Rgb = [number, number, number];
const rgbOf = (hex: string): Rgb => { const c = rgbf(hex); return [c[0], c[1], c[2]]; };

function toHsv([r, g, b]: Rgb): Rgb {
  const hi = Math.max(r, g, b), span = hi - Math.min(r, g, b);
  const h = span <= 0 ? 0 : hi === r ? (g - b) / span : hi === g ? 2 + (b - r) / span : 4 + (r - g) / span;
  return [(((h / 6) % 1) + 1) % 1, hi > 0 ? span / hi : 0, hi];
}

function fromHsv([h, s, v]: Rgb): Rgb {
  const ch = (o: number) => v * (1 - s + s * Math.min(1, Math.max(0, Math.abs(((h + o) % 1) * 6 - 3) - 1)));
  return [ch(1), ch(2 / 3), ch(1 / 3)];
}

/** The colour at `f` of the turn counter-clockwise from east: the two nearest compass colours blended the short way
 * round the hue wheel, since a straight RGB line from blue (west) to yellow (south) passes through grey (Anita 12-11:
 * southwest should read green). */
function compassAt(compass: Rgb[], f: number): Rgb {
  const a = f * 4, q = Math.floor(a) & 3, t = a - Math.floor(a);
  const p = toHsv(compass[q]), n = toHsv(compass[(q + 1) & 3]);
  const dh = ((((n[0] - p[0] + 0.5) % 1) + 1) % 1) - 0.5;
  return fromHsv([(((p[0] + dh * t) % 1) + 1) % 1, p[1] + (n[1] - p[1]) * t, p[2] + (n[2] - p[2]) * t]);
}

const tables = new WeakMap<ShadeColours, Float32Array>();
/** `HEADING_STEPS` colours round the turn from east, then the two-way grey (the shaders' `u_heading`). */
export function headingTable(shades: ShadeColours): Float32Array {
  let a = tables.get(shades);
  if (!a) {
    const compass = [shades.dirEast, shades.dirNorth, shades.dirWest, shades.dirSouth].map(rgbOf);
    a = new Float32Array([...Array.from({ length: HEADING_STEPS }, (_, i) => compassAt(compass, i / HEADING_STEPS)).flat(), ...rgbOf(shades.dirBoth)]);
    tables.set(shades, a);
  }
  return a;
}

/** The colour (0-1 RGB) of a track running `way` (1 along `d`, 2 against it, 3 both ways), `d` in local units (x east,
 * y south); paler toward the casing unless its way is `set` by the player. As `directionRgb` in `DIRECTION_GLSL`. */
export function directionRgb(shades: ShadeColours, dx: number, dy: number, way: 1 | 2 | 3, set: boolean): Rgb {
  const tb = headingTable(shades);
  let c: Rgb;
  if (way === 3) c = [tb[HEADING_STEPS * 3], tb[HEADING_STEPS * 3 + 1], tb[HEADING_STEPS * 3 + 2]];
  else {
    const vx = way === 2 ? -dx : dx, vy = way === 2 ? -dy : dy;
    const turn = vx || vy ? Math.atan2(-vy, vx) / (2 * Math.PI) : 0;
    const a = (((turn % 1) + 1) % 1) * HEADING_STEPS, i = Math.floor(a) % HEADING_STEPS, j = (i + 1) % HEADING_STEPS, t = a - Math.floor(a);
    c = [0, 1, 2].map((k) => tb[i * 3 + k] + (tb[j * 3 + k] - tb[i * 3 + k]) * t) as Rgb;
  }
  if (set) return c;
  const pale = rgbOf(shades.casing);
  return c.map((v, k) => v + (pale[k] - v) * DIRECTION_PALE) as Rgb;
}

/** The GLSL of `directionRgb` (`look`: bits 0-1 the way, bit 2 set), with its table uniform. */
export const DIRECTION_GLSL = `uniform vec3 u_heading[${HEADING_STEPS + 1}];   // round the turn from east, then two-way (headingTable)
vec3 headingRgb(vec2 d) {
  float a = dot(d, d) > 0.0 ? fract(atan(-d.y, d.x) / 6.28318530718) * ${HEADING_STEPS}.0 : 0.0;
  int i = int(floor(a));
  return mix(u_heading[i % ${HEADING_STEPS}], u_heading[(i + 1) % ${HEADING_STEPS}], a - floor(a));
}
vec3 directionRgb(int look, vec2 d, vec3 pale) {
  int way = look & 3;
  vec3 c = way == 3 ? u_heading[${HEADING_STEPS}] : headingRgb(way == 2 ? -d : d);
  return (look & 4) != 0 ? c : mix(c, pale, ${DIRECTION_PALE.toFixed(4)});
}`;
