// Packed Float64Array row layouts shared between Rust WASM (`sim/src/track/wasm/snapshot.rs`,
// `stations.rs`, `service.rs`) and TypeScript callers. Checked against Rust constants by cargo tests.

/** `TrackApi::edges_info` / `edges_info_of`: 11 numbers per live edge. */
export const EDGE_INFO_STRIDE = 11;
export const EDGE_COL = {
  id: 0,
  a: 1,
  b: 2,
  tracks: 3,
  built: 4,
  length: 5,
  cost: 6,
  speed: 7,
  levelMin: 8,
  levelMax: 9,
  slowRamp: 10, // 1 when a ramp, not a curve, is what sets `speed`
} as const;

/** `TrackApi::nodes_info` / `nodes_info_of`: 10 numbers per live node. */
export const NODE_INFO_STRIDE = 10;
export const NODE_COL = {
  id: 0,
  x: 1,
  y: 2,
  level: 3,
  ports: 4,
  builtPorts: 5,
  flags: 6,
  platform: 7,
  built: 8,
  heading: 9,
} as const;

type Point = { lng: number; lat: number };
export type Detour = { from: number; to: number; real: number; short: number; place?: Point; points: Point[] };

export function decodeDetours(d: Float64Array): Detour[] {
  const rows: Detour[] = [];
  for (let i = 0; i < d.length;) {
    const from = d[i++], to = d[i++], real = d[i++], short = d[i++];
    const lng = d[i++], lat = d[i++], count = d[i++];
    const points: Point[] = [];
    for (let j = 0; j < count; j++) points.push({ lng: d[i++], lat: d[i++] });
    rows.push({ from, to, real, short, place: Number.isNaN(lng) ? undefined : { lng, lat }, points });
  }
  return rows;
}

/** `TrackApi::lines_info`: 27 numbers per live line. */
export const LINE_INFO_STRIDE = 27;
export const LINE_COL = {
  id: 0,
  colour: 1,
  ok: 2,
  running: 3,
  broken: 4,
  tph: 5, // 3 entries: high, medium, low (5..8)
  cars: 8,
  length: 9,
  roundTrip: 10, // 3 entries (10..13)
  trains: 13, // 3 entries (13..16)
  delay: 16, // 3 entries (16..19)
  dwell: 19,
  turn: 20,
  carsFit: 21,
  lapM: 22,
  turnEnds: 23,
  stopDwellS: 24,
  built: 25, // running, or stopped only because it runs through an inactive city
  saving: 26,
} as const;

/** `TrackApi::preview_station_pick` rows past `ok`: 3-number header (`joined`, `count`, `island`), then 8 numbers per
 * track, box by box (`TrackApi::preview_boxes`). */
export const STATION_PICK_HEADER = 3;
export const STATION_PICK_STRIDE = 8;
export const PICK_HDR = {
  joined: 0,
  count: 1,
  island: 2,
} as const;
/** `TrackApi::preview_boxes`: before each box's platform line, `[piece, platform, rows, left, right, line length]`. */
export const STATION_BOX_HEADER = 6;
export const PICK_COL = {
  x0: 0,
  y0: 1,
  x1: 2,
  y1: 3,
  way: 4,
  state: 5,
  off: 6,
  face: 7,
} as const;

/** `TrackApi::line_rows`: 7 numbers per row of a line, read by `rowFigsOf` (`clockSnapshot.ts`). */
export const ROW_FIGS_STRIDE = 7;

/** `TrackApi::line_held` / `line_row_held` / `line_row_limits_rest`: 14 numbers per row; columns in `HELD_COL`. */
export const HELD_STRIDE = 14;
export const HELD_COL = {
  wait: 0,
  kind: 1,
  node: 2,
  x: 3,
  y: 4,
  most: 5,
  cross: 6,
  why: 7, // `END_WHY`
  limitS: 8, // the shortest headway the row's box takes, Infinity on full track, 0 for no limit
  limitKind: 9,
  limitNode: 10,
  limitX: 11,
  limitY: 12,
  cap: 13, // whole trains, where there is a limit
} as const;

/** `TrackApi::markers_in` / `flat_loads_in`: numbers per row, read by `markerRows` (`clockMain.ts`). */
export const MARKER_STRIDE = 8;
