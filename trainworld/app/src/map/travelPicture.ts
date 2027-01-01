// The isochrone map's pixels. Pure: workers/travelDraw.worker.ts runs it, so nothing here may load a page signal or a translation.
import { mercLat } from "../game/terrainBlocks";
import { BUBBLE_RES, parentIndex, travelIndex } from "../workers/commutersProtocol";
import { h3Outline } from "./h3Outline";
import { waterAt } from "./regionWater";
import { mercator } from "./shadeMesh";
import { travelColour, travelEdgeOpacity, travelLineOpacity } from "./travelColours";
import { drawContours, drawEdge } from "./travelContours";

type Point = [number, number];
type Cell = { x: number; y: number; outline: Point[]; parent?: { id: bigint; outline: () => Point[] } };
type Site = { x: number; y: number; area: number };
type Box = { W: number; H: number; x0: number; y0: number; x1: number; y1: number };

/** Between places and the pixels of a box, in the turn of the world nearest the box's middle: the box can run past the
 * antimeridian. A whole position is a pixel's center. */
export function boxFrame({ W, H, x0, y0, x1, y1 }: Box) {
  const sx = W / (x1 - x0), sy = H / (y1 - y0);
  const near = (x: number) => x + Math.round((x0 + x1) / 2 - x);
  const at = (lng: number, lat: number): Point => {
    const [x, y] = mercator(lng, lat);
    return [(near(x) - x0) * sx - 0.5, (y - y0) * sy - 0.5];
  };
  return {
    /** pixels in a whole turn of the world */
    turn: sx,
    at,
    /** An outline on its center's side of the antimeridian; `cx` is the center's pixel. */
    outline: (corners: Point[], cx: number) => corners.map(([lng, lat]): Point => {
      const [x, y] = at(lng, lat);
      return [x + Math.round((cx - x) / sx) * sx, y];
    }),
    index(lng: number, lat: number) {
      const p = at(lng, lat), x = Math.round(p[0]), y = Math.round(p[1]);
      return x >= 0 && x < W && y >= 0 && y < H ? y * W + x : -1;
    },
  };
}

const hits: number[] = [];
/** Every run of pixels whose centers are in an outline. */
export function scan(outline: Point[], W: number, H: number, run: (y: number, left: number, right: number) => void) {
  let top = H, bottom = 0;
  for (const [, y] of outline) {
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  }
  for (let y = Math.max(0, Math.ceil(top)); y < Math.min(H, bottom); y++) {
    hits.length = 0;
    let prev = outline[outline.length - 1];
    for (const p of outline) {
      // Half-open edges count a shared vertex just once.
      if ((prev[1] > y) !== (p[1] > y))
        hits.push(prev[0] + (y - prev[1]) * (p[0] - prev[0]) / (p[1] - prev[1]));
      prev = p;
    }
    if (hits.length > 2) hits.sort((a, b) => a - b);
    for (let i = 0; i < hits.length; i += 2) {
      const left = Math.max(0, Math.floor(Math.min(hits[i], hits[i + 1])) + 1);
      const right = Math.min(W - 1, Math.floor(Math.max(hits[i], hits[i + 1])));
      if (left <= right) run(y, left, right);
    }
  }
}

export function ownership(W: number, H: number, cells: Iterable<Cell>) {
  const areas = new Uint32Array(W * H);
  const parents = new Map<bigint, { outline: Point[]; sites: Site[] }>();
  const distance = new Float32Array(W * H).fill(Infinity);
  const fill = (outline: Point[], sites: Site[], gapsOnly: boolean) => scan(outline, W, H, (y, left, right) => {
    for (let x = left; x <= right; x++) {
      const j = y * W + x;
      if (gapsOnly && areas[j]) continue;
      for (const site of sites) {
        const d = (x - site.x) ** 2 + (y - site.y) ** 2;
        if (d >= distance[j]) continue;
        distance[j] = d;
        areas[j] = site.area;
      }
    }
  });
  let area = 0;
  for (const { x, y, outline, parent } of cells) {
    const site = { x, y, area: ++area };
    fill(outline, [site], false);
    if (!parent) continue;
    let group = parents.get(parent.id);
    if (!group) parents.set(parent.id, group = { outline: parent.outline(), sites: [] });
    group.sites.push(site);
  }
  // Merged cells retain just one child's index. Recover missing siblings without displacing any stored outline.
  for (const { outline, sites } of parents.values()) fill(outline, sites, true);
  return areas;
}

type Answers = (Float64Array | undefined)[];
export type Geometry = { box: Box; res: number; cities: string[]; parts: Float64Array[]; areas: Uint32Array };

export function sameBox(a: Box, b: Box) {
  return a.W === b.W && a.H === b.H && a.x0 === b.x0 && a.x1 === b.x1 && a.y0 === b.y0 && a.y1 === b.y1;
}

export function sameView(old: Geometry, box: Box, cities: string[]) {
  return sameBox(old.box, box) && old.cities.length === cities.length && cities.every((id, i) => old.cities[i] === id);
}

function sameCenters(part: Float64Array, prev: Float64Array) {
  if (part === prev) return true;
  if (prev.length !== part.length) return false;
  for (let j = 0; j < part.length; j += 4)
    if (prev[j] !== part[j] || prev[j + 1] !== part[j + 1] || prev[j + 3] !== part[j + 3]) return false;
  return true;
}

/** Without `areas` when they have to be made. */
export function travelGeometry(box: Box, res: number, cities: string[], answers: Answers, old?: Geometry): Omit<Geometry, "areas"> & Partial<Geometry> {
  const kept = old?.res === res && sameBox(old.box, box) ? old : undefined;
  // A city's centers are independent of the destination, even while its times are pending.
  if (kept && sameView(kept, box, cities) && answers.every((p, i) => !p || sameCenters(p, kept.parts[i]))) return kept;
  const parts = answers.map((answer, i) => answer ?? kept?.parts[kept.cities.indexOf(cities[i])] ?? new Float64Array());
  return { box, res, cities, parts };
}

export function paint({ areas, parts }: Pick<Geometry, "areas" | "parts">, answers: Answers, colour: (time: number) => number) {
  const times = new Float64Array(1 + parts.reduce((n, part) => n + part.length / 4, 0)).fill(NaN), colours = [0];
  parts.forEach((part, city) => {
    const answer = answers[city];
    for (let i = 2; i < part.length; i += 4) {
      if (answer) times[colours.length] = answer[i];
      colours.push(answer ? colour(answer[i]) : 0);
    }
  });
  const pixels = new Uint8ClampedArray(areas.length * 4);
  for (let j = 0; j < areas.length; j++) {
    // Without a way to the pin the land below shows, or the trip by car or plane on it.
    if (!Number.isFinite(times[areas[j]])) continue;
    const rgb = colours[areas[j]];
    pixels[4 * j] = rgb >> 16;
    pixels[4 * j + 1] = rgb >> 8 & 255;
    pixels[4 * j + 2] = rgb & 255;
    pixels[4 * j + 3] = 255;
  }
  return { pixels, times };
}

/** `cell`: a cell's width in pixels. `areas`: when the view has them already. */
type PictureJob = Pick<Geometry, "box" | "res" | "parts"> & { cell: number; answers: Answers; areas?: Uint32Array };

function drawPicture({ box, res, cell, parts, answers, areas }: PictureJob) {
  const { W, H } = box, frame = boxFrame(box), parentOf = parentIndex(BUBBLE_RES[1]);
  function* cells() {
    for (const part of parts) for (let i = 0; i < part.length; i += 4) {
      const [x, y] = frame.at(part[i], part[i + 1]);
      const id = travelIndex(part[i + 3]);
      const key = res === BUBBLE_RES[0] ? parentOf(id) : id;
      const parent = key === id ? undefined : { id: key, outline: () => frame.outline(h3Outline(key), x) };
      yield { x, y, outline: frame.outline(h3Outline(id), x), parent };
    }
  }
  areas ??= ownership(W, H, cells());
  const { pixels, times } = paint({ areas, parts }, answers, travelColour);
  drawContours(pixels, areas, times, W, H, cell, travelLineOpacity.reached);
  return { pixels, times, areas };
}

/** The network's picture (`areas`, `times`, and `drives` within the pin's city, all by area) and the world's under it. */
interface EdgeJob {
  box: Box & { lonW: number; lonE: number }; cell: number;
  areas: Uint32Array; times: Float64Array; drives: Float64Array;
  under: Uint32Array; parked: Float64Array;
  water?: Parameters<typeof waterAt>[0];
}

function drawDarkerLine({ box, cell, areas, times, drives, under, parked, water }: EdgeJob) {
  const { W, H, lonW, lonE, y0, y1 } = box;
  const other = (j: number) => {
    const drive = drives[areas[j]];
    return !Number.isNaN(drive) ? drive : under[j] ? parked[under[j]] : Infinity;
  };
  const land = (j: number) => !water || !waterAt(water, lonW + (lonE - lonW) * (j % W + 0.5) / W, mercLat(y0 + (y1 - y0) * (Math.floor(j / W) + 0.5) / H));
  return { pixels: drawEdge(j => times[areas[j]], other, land, W, H, cell, travelEdgeOpacity) };
}

export const travelDrawings = { picture: drawPicture, edge: drawDarkerLine };
export type TravelDrawing = keyof typeof travelDrawings;
