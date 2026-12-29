// docs/ui-map.md "Globe"
import "../game/testBrowser";
import type { Camera } from "./gl";

const { Overlay } = await import("./overlay");

// Orthographic globe of radius 600 px centred on longitude and latitude zero.
const cam: Camera = {
  globe: [0.75, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  merc: new Float64Array(16), plane: [0, 0, 1, 0], t: 1,
};
function movedBy(dx: number, dy: number) {
  const map = {
    unproject([x, y]: number[]) {
      const lat = Math.asin((600 - y + dy) / 600);
      const lng = Math.asin(Math.min(1, (x - 800 - dx) / (600 * Math.cos(lat))));
      return { lng: lng * 180 / Math.PI, lat: lat * 180 / Math.PI };
    },
  };
  return Object.assign(Object.create(Overlay.prototype), { cam, map, cssW: 1600, cssH: 1200 }) as InstanceType<typeof Overlay>;
}

for (const [dx, dy, px, py] of [[1, 0, 900, 500], [18, 24, 900, 500], [180, 240, 900, 500], [30, 0, 1350, 600]]) {
  const ov = movedBy(dx, dy);
  const at = ov.screenToLocal(px, py);
  if (!at) throw new Error(`on-globe point lost after moving by ${dx},${dy}`);
  const [x, y] = ov.toScreen(...at);
  if (!(Math.hypot(x - px, y - py) < 0.1)) throw new Error(`expected ${px},${py}, projected to ${x},${y}`);
}
if (movedBy(30, 0).screenToLocal(1410, 600) !== null) throw new Error("accepted a point beyond the drawn horizon");
