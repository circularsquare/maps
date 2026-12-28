import { signal } from "@preact/signals";
import { MAX_DRAWING_POINTS, drawingPoints } from "../workers/saveFile";
import { saveDrawings } from "../workers/clockClient";
import { hexInt } from "./palette";
import { say } from "./world";
import { t } from "../i18n";

const SCALE = 100_000;
export const drawings = signal<number[][]>([]);
export const erasing = signal(false);
const past = signal<number[][][]>([]);
const future: number[][][] = [];
export const canUndoDrawing = () => past.value.length > 0;

export function takeDrawings(lines: number[][]) {
  past.value = [];
  future.length = 0;
  erasing.value = false;
  drawings.value = lines;
}

function put(lines: number[][]) {
  drawings.value = lines;
  saveDrawings(lines);
}

function change(lines: number[][]) {
  past.value = [...past.peek().slice(-49), drawings.peek()];
  future.length = 0;
  put(lines);
}

export function undoDrawing() {
  const before = past.peek().at(-1);
  if (!before) return;
  future.push(drawings.peek());
  past.value = past.peek().slice(0, -1);
  put(before);
}

export function redoDrawing() {
  const after = future.pop();
  if (!after) return;
  past.value = [...past.peek(), drawings.peek()];
  put(after);
}

export function clearAll() {
  if (drawings.peek().length) change([]);
}

export function eraseAt(ids: Set<number>) {
  if (ids.size) change(drawings.peek().filter((_, i) => !ids.has(i)));
}

export function encodeLine(colour: string, points: [number, number][]) {
  const line = [hexInt(colour)];
  let x = 0, y = 0;
  for (const [lng, lat] of points) {
    const a = Math.round(lng * SCALE), b = Math.round(lat * SCALE);
    if (line.length === 1 || a !== x || b !== y) line.push(a - x, b - y);
    x = a;
    y = b;
  }
  return line;
}

export function addLine(line: number[]) {
  if (line.length < 5) return;
  const lines = [...drawings.peek(), line];
  if (lines.reduce((n, l) => n + drawingPoints(l), 0) > MAX_DRAWING_POINTS) {
    say(t("draw.full"), true);
    return;
  }
  change(lines);
}

export function coordinates(line: number[]): [number, number][] {
  const points: [number, number][] = [];
  let x = 0, y = 0;
  for (let i = 1; i < line.length; i += 2) {
    x += line[i];
    y += line[i + 1];
    points.push([x / SCALE, y / SCALE]);
  }
  return points;
}
