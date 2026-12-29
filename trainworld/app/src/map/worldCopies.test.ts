// docs/world.md "Demand packs and the market" ("Over 180"). A flat view over 180 degrees shows both sides of it: every
// place is drawn, projected and picked where the same view turned to 10 degrees east has it.
import "../game/bubbleTestEnv";
import { makeFrame, worldStep } from "../game/frame";
import { anchorWanted, copiesIn, copyOf, EARTH_C, makeAnchor, setAnchor, toLocal, toMerc01 } from "./geo";
import { cameraFrom, clipToCss, copiesOf, localCamera, mercToCss, viewPlanes } from "./gl";
import { pointerLocal } from "./pick";
import { boxVisibility } from "./strokeLod";

const W = 1200, H = 800;
function same(got: unknown, want: unknown, what: string) {
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${what}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`);
}
function close(got: ArrayLike<number>, want: ArrayLike<number>, by: number, what: string) {
  for (let i = 0; i < want.length; i++) if (!(Math.abs(got[i] - want[i]) <= by)) throw new Error(`${what}: ${got[0]}, ${got[1]}, not ${want[0]}, ${want[1]}`);
}
/** MapLibre's flat camera: Mercator 0..1 to clip space. */
function camera(lng: number, lat: number, zoom: number, bearing: number) {
  const [mx, my] = toMerc01(lng, lat), S = 512 * 2 ** zoom, b = (bearing * Math.PI) / 180;
  const kx = (2 * S) / W, ky = (2 * S) / H, c = Math.cos(b), s = Math.sin(b);
  const m = [kx * c, ky * s, 0, 0, kx * s, -ky * c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  m[12] = -(m[0] * mx + m[4] * my), m[13] = -(m[1] * mx + m[5] * my);
  return cameraFrom({ mainMatrix: m });
}
const folded = (lng: number) => (lng > 180 ? lng - 360 : lng);

for (const mid of [179.99, 180, 180.01]) for (const bearing of [0, 50]) {
  // a map just panned over 180 may still call its middle 180.01
  for (const at of new Set([mid, folded(mid)])) {
    const cam = camera(at, 52, 13, bearing), plain = camera(mid - 170, 52, 13, bearing), what = `${at}, turned ${bearing}`;
    same([...copiesOf(cam)].sort(), at > 180 || at === 180 ? [0, 1] : at < 0 ? [-1, 0] : [0, 1], `the copies in view at ${what}`);
    same(copiesOf(plain), [0], "one copy away from 180");
    const a = makeAnchor(folded(180), 52, 0);
    setAnchor(a);
    const ov = { camMatrix: cam.merc, globe: false, toScreenInto: (x: number, y: number, out: number[], o = 0) => mercToCss(cam, a.merc[0] + x / EARTH_C, a.merc[1] + y / EARTH_C, W, H, out, o) };
    for (const lng of [179.97, 179.995, 180.005, 180.03]) {
      const want = [0, 0], got = [0, 0], [mx, my] = toMerc01(folded(lng), 52.003);
      mercToCss(plain, ...toMerc01(lng - 170, 52.003), W, H, want);
      mercToCss(cam, mx, my, W, H, got);
      close(got, want, 1e-3, `${lng} on screen at ${what}`);
      // one copy draws it there, the others leave it out
      const [x, y] = toLocal(folded(lng), 52.003), box = Float64Array.of(x - 5, y - 5, x + 5, y + 5), inView = want[0] > 0 && want[0] < W && want[1] > 0 && want[1] < H;
      const drawn = copiesOf(cam).filter((k) => boxVisibility(box, 0, viewPlanes(localCamera(cam, a, k), W, H, 0)) !== "outside");
      same(drawn.length, inView ? 1 : 0, `copies drawing ${lng} at ${what}`);
      if (!inView) continue;
      clipToCss(localCamera(cam, a, drawn[0]).m, x, y, W, H, got);
      // a place over 180 from the anchor is off by a float32 step of its world-wide offset
      close(got, want, 1, `${lng} drawn at ${what}`);
      const p = pointerLocal(ov as never, want[0], want[1])!;
      close(p, [x, y], 0.01, `the pointer on ${lng} at ${what}`);
    }
  }
}

// a view inside one world moves nothing, so a line right round the world from it isn't torn
const pacific = copiesIn(0.95, 0.99);
same([0.01, 0.46, 0.48, 0.97, 1.02].map((x) => copyOf(pacific, x)), [0, 0, 0, 0, 0], "a view short of 180");
// the whole world and more: each place nearest the middle
const wide = copiesIn(-0.4, 0.96);
same([wide.at, copyOf(wide, 0.9), copyOf(wide, 0.3)], [[0, -1], -1, 0], "a view wider than the world");
same(copiesIn(NaN, NaN).at, [0], "no view");

// the anchor doesn't stay a world away from the view it is near on the ground
same(anchorWanted(-179.99, 52, 14, makeAnchor(180, 52, 1)), [-180, 52], "the anchor over 180");
same(anchorWanted(179.99, 52, 14, makeAnchor(180, 52, 1)), null, "the anchor beside 180");
const f = makeFrame({ kind: "merc", lon: 0, lat: 0 });
close([worldStep(f.fromLonLat(-179.9, 0)[0] - f.fromLonLat(179.9, 0)[0])], [f.fromLonLat(0.2, 0)[0]], 1e-3, "a step east over 180");
