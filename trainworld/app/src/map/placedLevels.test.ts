// T-8221: docs/ui-building.md "Drawing track": the elevations in the drawing tag, start and end from the drawn route.
import { placedLevels } from "./placedLevels";

function same(got: number[], want: number[], why: string) {
  if (String(got) !== String(want)) throw new Error(`${why}: ${got}, not ${want}`);
}

// A preview's points (x, y, height) and the drawn route's vertices (x, y, radius, speed limit).
const drawn = [0, 0, 0, 100, 0, 0, 300, 0, -8, 900, 0, -8, 1300, 0, -16, 2000, 0, -16];
const verts = [0, 0, 0, 0, 2000, 0, 0, 0];
// (the crossing leg, from the junction to where it meets the route, a level below)
const leg = [0, 0, 0, 100, 20, 0, 260, 20, -8, 500, 0, -8];
same(placedLevels(drawn, verts, 0), [0, -2], "down two levels");
same(placedLevels([...drawn, ...leg], verts, 0), [0, -2], "with a flyover");
const back = (pts: number[]) => Array.from({ length: pts.length / 3 }, (_, i) => pts.slice(pts.length - 3 * i - 3, pts.length - 3 * i)).flat();
same(placedLevels([...back(drawn), ...leg], [2000, 0, 0, 0, 0, 0, 0, 0], 0), [-2, 0], "drawn into the main");
same(placedLevels([0, 0, 0, 2000, 0, 0, 0, 0, 0, 300, 20, 8, 500, 0, 0], verts, 0), [0, 1], "a leg over the main");
same(placedLevels([0, 0, 0, 2000, 0, -8], [], 0), [0, -1], "no vertices");
same(placedLevels([], [], 1), [1], "no points");
