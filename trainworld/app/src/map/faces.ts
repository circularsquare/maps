// Faces rising from platforms as riders get off a train (T-686): a happy one, a tired one when the
// platform's riders waited long, a sad one when it is crowded (map/stationLife.ts decides), a few
// with a rare look (T-1154), and now and then one with a speech bubble (T-5887, map/facePhrases.ts).
// Sprites drawn once per look, on a 2D canvas of their own over the network, moved on the map's own projection. The canvas is
// drawn only while a face is alive: an animation frame loop starts with the first face and stops
// with the last, so with none there is no work at all. Motion by design, like the trains.

import type { Map as MlMap } from "maplibre-gl";
import { moneyState } from "../game/money";
import { hatAt, hats, type Hat } from "../game/shop";
import { drawings } from "./riderHats";
import { fitSparse } from "./gl";
import type { Overlay } from "./overlay";
import { SKIN, toneFor } from "./faceTones";
import { mixHex } from "../game/palette";
import { countryAt } from "../game/holidays";
import { plainBoxHalfPx } from "./stationGeometry";
import { phraseFor } from "./facePhrases";

/** Faces alive at once, all platforms together. */
const MAX_ALIVE = 36;
/** Faces alive at once on one platform. */
export const MAX_PER_PLATFORM = 5;
/** A face's life, ms, and how far it rises, CSS px. */
const LIFE_MS = 2000;
const RISE_PX = 30;
/** The chance that a face with no rare expression says something. */
const SAY_CHANCE = 0.01;
/** A talking face's life, ms: long enough to read its bubble. */
const SAY_MS = 3500;
/** A line with a longer name than this in the bubble's text, CSS px, isn't asked about. */
const MAX_NAME_PX = 120;
const BUBBLE_H = 18;
const TAIL_PX = 5;

/** A sprite's side, px, with room for a hat; a face's size on the map is that of a 48 px sprite
 * (T-686's), so a sprite is drawn SPRITE / 48 times it. */
const SPRITE = 84, FACE_Y = 55;
const SPRITE_SCALE = SPRITE / 48;

/** Where a platform's faces rise (T-2751): its drawn centre line, PLATFORM_POINTS lng, lat pairs
 * along the box, and the side its train's riders stand on, as lng, lat a little way from each point
 * across towards that side. */
export interface PlatformSpot {
  line: ArrayLike<number>;
  across: ArrayLike<number>;
  /** 1 or -1, the side of the box the riders stand on */
  side: number;
}

/** Faces on one platform side sit in this many places along it, kept apart (T-2751). */
const SLOTS = 5;
/** A face starts this share of the box's half width out from the centre line towards its riders'
 * side: off the track, on the platform (T-2751). */
const ACROSS = 0.55;

interface Face {
  station: string;
  /** the platform and side's key, and the place along it (0 to SLOTS - 1) */
  side: string;
  slot: number;
  lng: number;
  lat: number;
  /** a point a little way across the platform from lng, lat, towards the riders' side */
  alng: number;
  alat: number;
  born: number;
  look: Look;
  /** sideways sway, px */
  sway: number;
  say: string | null;
}

/** What a talking face could talk about: the local hour at its station and the other lines' names
 * there. */
export interface Near {
  hour: number;
  lines: readonly string[];
}

export type Mood = "happy" | "tired" | "sad";

// No red: a red face reads as angry (T-802). Tired is a drained yellow, sad is blue.
const LOOK: Record<Mood, { fill: string; edge: string; ink: string }> = {
  happy: { fill: "#ffe2a0", edge: "#e2b45e", ink: "#74513c" },
  tired: { fill: "#e4dcc0", edge: "#b3a77c", ink: "#5f5640" },
  sad: { fill: "#b9d5f2", edge: "#6f9ed0", ink: "#2f4d78" },
};

/** T-1154: rare looks, each drawn once per face at spawn and kept for its life. An expression
 * replaces the mood's eyes and mouth (crying and dead only on sad faces, flat and sleepy only on the
 * others); a hat or sunglasses goes over any face but a dead or sleepy one's eyes; a child is drawn
 * at CHILD_SCALE. */
export type Expression = "" | "flat" | "sleepy" | "crying" | "dead";
type BasicAccessory = "bucket" | "cap" | "shades";
export type Accessory = "" | BasicAccessory | Hat;
/** T-1852: hair, in one of `HAIR` colours. */
export type Hair = "" | "short" | "long" | "ponytail" | "wavy";
export interface Look {
  mood: Mood;
  expr: Expression;
  acc: Accessory;
  child: boolean;
  hair: Hair;
  /** index into `HAIR` */
  tint: number;
  /** T-1907: index into faceTones' `SKIN`, or -1 for the mood's own colour */
  skin: number;
}
export const EXPR_CHANCE: Record<Exclude<Expression, "">, number> = { flat: 0.04, sleepy: 0.04, crying: 0.08, dead: 0.03 };
export const ACC_CHANCE: Record<BasicAccessory, number> = { bucket: 0.04, cap: 0.04, shades: 0.03 };
/** T-2789: with the hats, about half of all faces have hair or a hat. T-2906: wavy's is times the
 * country's factor (faceTones `wavy`: more for Black and white faces, fewer for Asian ones). */
export const HAIR_CHANCE: Record<Exclude<Hair, "">, number> = { short: 0.14, long: 0.12, ponytail: 0.08, wavy: 0.1 };
export const CHILD_CHANCE = 0.06;
export const CHILD_SCALE = 0.72;

const HAIR = [
  { fill: "#5a3d2b", edge: "#3a2519" },
  { fill: "#34303b", edge: "#1c1922" },
  { fill: "#b8602e", edge: "#8a4519" },
  { fill: "#d9a441", edge: "#a97c24" },
];

/** `country`: the station's (T-1907), which sets the skin tone and hair colour (map/faceTones.ts). */
export function pickLook(mood: Mood, rand: () => number = Math.random, country: string | null = null, bought: readonly string[] = []): Look {
  let expr: Expression = "", acc: Accessory = "";
  const re = rand(), ra = rand();
  const exprs: Exclude<Expression, "">[] = mood === "sad" ? ["crying", "dead"] : ["flat", "sleepy"];
  let t = 0;
  for (const e of exprs) if (!expr && re < (t += EXPR_CHANCE[e])) expr = e;
  t = 0;
  for (const a of ["bucket", "cap", "shades"] as const) if (!acc && ra < (t += ACC_CHANCE[a])) acc = a;
  const hat = !acc && bought.length ? hatAt((ra - t) * 100, bought) : undefined;
  if (hat) acc = hat.id;
  if (acc === "shades" && (expr === "dead" || expr === "sleepy" || expr === "crying")) acc = "";
  const child = rand() < CHILD_CHANCE;
  let hair: Hair = "";
  const rh = rand(), { skin, tint, wavy } = toneFor(country, HAIR.length, rand(), rand());
  if (!acc || acc === "shades" || hat?.hair) {
    t = 0;
    for (const k of ["short", "long", "ponytail", "wavy"] as const) if (!hair && rh < (t += HAIR_CHANCE[k] * (k === "wavy" ? wavy : 1))) hair = k;
  }
  return { mood, expr, acc, child, hair, tint, skin };
}

export const lookKey = (l: Look) => `${l.mood}|${l.expr}|${l.acc}|${l.hair}${l.hair ? l.tint : ""}|${l.skin}`;

/** T-1907: a skin-toned face's colours keep a hint of its mood, the tired greyer and the sad bluer. */
const MOOD_TINT: Record<Mood, { to: string; t: number } | null> = {
  happy: null,
  tired: { to: "#cfc8a8", t: 0.35 },
  sad: { to: "#78aef0", t: 0.45 },
};
function faceColours(l: Look): { fill: string; edge: string; ink: string } {
  const s = SKIN[l.skin];
  if (!s) return LOOK[l.mood];
  const m = MOOD_TINT[l.mood];
  return m ? { fill: mixHex(s.fill, m.to, m.t), edge: mixHex(s.edge, m.to, m.t * 0.6), ink: s.ink } : s;
}

const HATS = {
  bucket: { fill: "#a9d8b8", edge: "#5f9e76" },
  cap: { fill: "#f4a983", edge: "#c9714d" },
};

export function sprite(look: Look | Mood, c = document.createElement("canvas"), pixelRatio = 1): HTMLCanvasElement {
  const l: Look = typeof look === "string" ? { mood: look, expr: "", acc: "", child: false, hair: "", tint: 0, skin: -1 } : look;
  const { mood, expr, acc, hair } = l;
  c.width = c.height = Math.round(SPRITE * pixelRatio);
  const g = c.getContext("2d")!;
  g.scale(c.width / SPRITE, c.height / SPRITE);
  const mx = SPRITE / 2, my = FACE_Y;
  const { fill, edge, ink } = faceColours(l);
  g.lineCap = "round";
  g.lineJoin = "round";
  const h = hair ? HAIR[l.tint % HAIR.length] : null;
  const hat = h && acc && hats.find(hat => hat.id === acc);
  if (hat) {
    // Keep the top of the clip hidden inside the headband or brim.
    const top = my - (hat.hair ? 22 : 14);
    g.save();
    g.beginPath();
    g.roundRect(mx - 28, top, 56, SPRITE, 16);
    g.clip();
  }
  if (h && hair === "long") drawLongBack(g, mx, my, h);
  else if (h && hair === "ponytail") drawPonytail(g, mx, my, h);
  else if (h && hair === "wavy") drawWavyBack(g, mx, my, h);
  g.beginPath();
  g.arc(mx, my, FACE_R, 0, Math.PI * 2);
  g.fillStyle = fill;
  g.fill();
  g.lineWidth = 3;
  g.strokeStyle = edge;
  g.stroke();
  if (h) { if (hair === "wavy") drawWavyFringe(g, mx, my, h); else drawFringe(g, mx, my, h, hair === "long"); }
  if (hat) g.restore();
  g.fillStyle = ink;
  g.strokeStyle = ink;
  g.lineWidth = 3;
  if (expr) drawExpression(g, expr, mx, my, ink, acc);
  else drawMood(g, mood, mx, my, edge, ink, acc === "shades");
  if (acc === "shades") drawShades(g, mx, my);
  else if (acc === "cap" || acc === "bucket") drawHat(g, acc, mx, my);
  else if (acc) drawings[acc](g, mx, my);
  return c;
}

const FACE_R = 20;

/** Long hair behind the head: a mass wider than the face that falls past the chin. */
function drawLongBack(g: CanvasRenderingContext2D, mx: number, my: number, h: { fill: string; edge: string }) {
  g.fillStyle = h.fill;
  g.strokeStyle = h.edge;
  g.lineWidth = 2.4;
  g.beginPath();
  g.moveTo(mx - 24, my + 22);
  g.lineTo(mx - 24, my - 2);
  g.bezierCurveTo(mx - 24, my - 32, mx + 24, my - 32, mx + 24, my - 2);
  g.lineTo(mx + 24, my + 22);
  g.quadraticCurveTo(mx + 18, my + 26, mx + 13, my + 19);
  g.lineTo(mx - 13, my + 19);
  g.quadraticCurveTo(mx - 18, my + 26, mx - 24, my + 22);
  g.closePath();
  g.fill(); g.stroke();
}

/** A tail tied at the back of the head, drawn before the face: only a sliver shows past the right
 * cheek. */
function drawPonytail(g: CanvasRenderingContext2D, mx: number, my: number, h: { fill: string; edge: string }) {
  g.fillStyle = h.fill;
  g.strokeStyle = h.edge;
  g.lineWidth = 2.4;
  g.beginPath();
  g.moveTo(mx + 13, my - 12);
  g.bezierCurveTo(mx + 22, my - 12, mx + 25, my - 2, mx + 22, my + 12);
  g.quadraticCurveTo(mx + 17, my + 8, mx + 12, my + 2);
  g.closePath();
  g.fill(); g.stroke();
}

/** Wavy hair behind the head: a mass wider than the face, its outer edge in scallops down to the
 * chin. */
function drawWavyBack(g: CanvasRenderingContext2D, mx: number, my: number, h: { fill: string; edge: string }) {
  g.fillStyle = h.fill;
  g.strokeStyle = h.edge;
  g.lineWidth = 2.4;
  g.beginPath();
  g.moveTo(mx - 22, my + 18);
  g.quadraticCurveTo(mx - 29, my + 12, mx - 24, my + 6);
  g.quadraticCurveTo(mx - 29, my, mx - 24, my - 6);
  g.bezierCurveTo(mx - 26, my - 32, mx + 26, my - 32, mx + 24, my - 6);
  g.quadraticCurveTo(mx + 29, my, mx + 24, my + 6);
  g.quadraticCurveTo(mx + 29, my + 12, mx + 22, my + 18);
  g.lineTo(mx - 22, my + 18);
  g.closePath();
  g.fill(); g.stroke();
}

/** The hair over a wavy head: a cap whose lower edge rolls in three waves. */
function drawWavyFringe(g: CanvasRenderingContext2D, mx: number, my: number, h: { fill: string; edge: string }) {
  g.fillStyle = h.fill;
  g.strokeStyle = h.edge;
  g.lineWidth = 2.4;
  g.beginPath();
  g.moveTo(mx - 20, my - 3);
  g.bezierCurveTo(mx - 24, my - 30, mx + 24, my - 30, mx + 20, my - 3);
  g.quadraticCurveTo(mx + 15, my - 14, mx + 10, my - 8);
  g.quadraticCurveTo(mx + 5, my - 16, mx, my - 9);
  g.quadraticCurveTo(mx - 5, my - 16, mx - 10, my - 8);
  g.quadraticCurveTo(mx - 15, my - 14, mx - 20, my - 3);
  g.closePath();
  g.fill(); g.stroke();
}

/** The hair over the forehead: a cap of hair with a ragged lower edge; long hair parts in the middle
 * and comes down the face's sides. */
function drawFringe(g: CanvasRenderingContext2D, mx: number, my: number, h: { fill: string; edge: string }, long: boolean) {
  g.fillStyle = h.fill;
  g.strokeStyle = h.edge;
  g.lineWidth = 2.4;
  g.beginPath();
  g.moveTo(mx - 20, my - 3);
  g.bezierCurveTo(mx - 24, my - 30, mx + 24, my - 30, mx + 20, my - 3);
  if (long) {
    g.quadraticCurveTo(mx + 15, my - 9, mx + 3, my - 15);
    g.lineTo(mx - 3, my - 15);
    g.quadraticCurveTo(mx - 15, my - 9, mx - 20, my - 3);
  } else {
    g.quadraticCurveTo(mx + 17, my - 10, mx + 9, my - 12);
    g.quadraticCurveTo(mx + 4, my - 17, mx - 2, my - 12);
    g.quadraticCurveTo(mx - 8, my - 16, mx - 12, my - 10);
    g.quadraticCurveTo(mx - 17, my - 9, mx - 20, my - 3);
  }
  g.closePath();
  g.fill(); g.stroke();
  if (long) {
    g.beginPath(); g.moveTo(mx, my - 27); g.lineTo(mx, my - 15); g.stroke();
  }
}

function drawShades(g: CanvasRenderingContext2D, mx: number, my: number) {
  g.fillStyle = "#33313f";
  g.strokeStyle = "#33313f";
  g.lineWidth = 2;
  for (const x of [-8, 8]) {
    g.beginPath();
    g.ellipse(mx + x, my - 4, 6.4, 4.6, 0, 0, Math.PI * 2);
    g.fill();
  }
  g.beginPath(); g.moveTo(mx - 2, my - 5); g.lineTo(mx + 2, my - 5); g.stroke();
  g.beginPath(); g.moveTo(mx - 14, my - 5); g.lineTo(mx - 19, my - 7); g.moveTo(mx + 14, my - 5); g.lineTo(mx + 19, my - 7); g.stroke();
  g.fillStyle = "rgba(255,255,255,0.7)";
  for (const x of [-10, 6]) { g.beginPath(); g.ellipse(mx + x, my - 6, 1.6, 1.1, -0.5, 0, Math.PI * 2); g.fill(); }
}

function drawHat(g: CanvasRenderingContext2D, kind: "bucket" | "cap", mx: number, my: number) {
  const { fill, edge } = HATS[kind];
  g.fillStyle = fill;
  g.strokeStyle = edge;
  g.lineWidth = 2.4;
  if (kind === "bucket") {
    // a rounded crown over a wide drooping brim
    g.beginPath();
    g.moveTo(mx - 15, my - 13);
    g.lineTo(mx - 12, my - 25);
    g.quadraticCurveTo(mx, my - 30, mx + 12, my - 25);
    g.lineTo(mx + 15, my - 13);
    g.closePath();
    g.fill(); g.stroke();
    g.beginPath();
    g.moveTo(mx - 23, my - 9);
    g.quadraticCurveTo(mx, my - 19, mx + 23, my - 9);
    g.quadraticCurveTo(mx, my - 13, mx - 23, my - 9);
    g.closePath();
    g.fill(); g.stroke();
    g.strokeStyle = "rgba(255,255,255,0.55)";
    g.beginPath(); g.moveTo(mx - 13, my - 16.5); g.quadraticCurveTo(mx, my - 19.5, mx + 13, my - 16.5); g.stroke();
  } else {
    // a dome hugging the head, a bill out to the right and a button on top
    g.beginPath();
    g.moveTo(mx - 19, my - 10);
    g.bezierCurveTo(mx - 19, my - 30, mx + 19, my - 30, mx + 19, my - 10);
    g.quadraticCurveTo(mx, my - 14, mx - 19, my - 10);
    g.closePath();
    g.fill(); g.stroke();
    g.beginPath();
    g.moveTo(mx + 12, my - 12);
    g.quadraticCurveTo(mx + 26, my - 14, mx + 29, my - 9);
    g.quadraticCurveTo(mx + 22, my - 7, mx + 14, my - 9);
    g.closePath();
    g.fill(); g.stroke();
    g.fillStyle = edge;
    g.beginPath(); g.arc(mx, my - 25, 2.2, 0, Math.PI * 2); g.fill();
  }
}

function drawExpression(g: CanvasRenderingContext2D, expr: Exclude<Expression, "">, mx: number, my: number, ink: string, acc: Accessory) {
  const shades = acc === "shades";
  if (expr === "flat") {
    // expressionless: dash eyes and a straight mouth
    if (!shades) {
      g.beginPath();
      for (const x of [-8, 8]) { g.moveTo(mx + x - 3.5, my - 4); g.lineTo(mx + x + 3.5, my - 4); }
      g.stroke();
    }
    g.beginPath(); g.moveTo(mx - 7, my + 9); g.lineTo(mx + 7, my + 9); g.stroke();
  } else if (expr === "sleepy") {
    // closed eyes curving down, a small round mouth, a z where no hat is in the way
    g.lineWidth = 2.6;
    for (const x of [-8, 8]) { g.beginPath(); g.arc(mx + x, my - 5, 4, Math.PI * 0.15, Math.PI * 0.85); g.stroke(); }
    g.beginPath(); g.ellipse(mx, my + 9, 2.6, 3.2, 0, 0, Math.PI * 2); g.fill();
    if (!acc) {
      g.lineWidth = 2;
      g.beginPath();
      g.moveTo(mx + 15, my - 22); g.lineTo(mx + 21, my - 22); g.lineTo(mx + 15, my - 16); g.lineTo(mx + 21, my - 16);
      g.stroke();
    }
  } else if (expr === "crying") {
    // brows up, eyes squeezed shut, a wailing mouth and two streams of tears
    g.lineWidth = 2.4;
    g.beginPath();
    g.moveTo(mx - 14, my - 9); g.lineTo(mx - 5, my - 13);
    g.moveTo(mx + 14, my - 9); g.lineTo(mx + 5, my - 13);
    g.stroke();
    g.lineWidth = 2.6;
    for (const x of [-8, 8]) { g.beginPath(); g.arc(mx + x, my - 1, 3.6, Math.PI * 1.15, Math.PI * 1.85); g.stroke(); }
    g.fillStyle = "#eef7ff";
    for (const x of [-9, 9]) {
      g.beginPath();
      g.moveTo(mx + x - 1.8, my);
      g.lineTo(mx + x - 2.4, my + 14);
      g.quadraticCurveTo(mx + x, my + 17, mx + x + 2.4, my + 14);
      g.lineTo(mx + x + 1.8, my);
      g.closePath();
      g.fill();
    }
    g.fillStyle = ink;
    g.beginPath(); g.ellipse(mx, my + 10, 5, 4, 0, 0, Math.PI * 2); g.fill();
  } else {
    // cartoon knocked out: X eyes and a tongue poking out of a wobbly mouth
    g.lineWidth = 2.6;
    g.beginPath();
    for (const x of [-8, 8]) {
      g.moveTo(mx + x - 3.4, my - 7.4); g.lineTo(mx + x + 3.4, my - 0.6);
      g.moveTo(mx + x + 3.4, my - 7.4); g.lineTo(mx + x - 3.4, my - 0.6);
    }
    g.stroke();
    g.fillStyle = "#f29bab";
    g.beginPath(); g.ellipse(mx + 3, my + 11.5, 3.4, 4, 0, 0, Math.PI * 2); g.fill();
    g.beginPath();
    g.moveTo(mx - 7, my + 9); g.quadraticCurveTo(mx - 3.5, my + 6.5, mx, my + 9); g.quadraticCurveTo(mx + 3.5, my + 11.5, mx + 7, my + 9);
    g.stroke();
  }
}

/** The mood's own face about (x, y); its eyes left out under sunglasses. */
function drawMood(g: CanvasRenderingContext2D, mood: Mood, x: number, y: number, edge: string, ink: string, shades: boolean) {
  if (mood === "tired") {
    // heavy lids over half-closed eyes, bags under them, a flat mouth
    if (!shades) {
      for (const dx of [-8, 8]) {
        g.beginPath(); g.arc(x + dx, y - 3, 3.6, 0, Math.PI); g.fill();
        g.lineWidth = 2.6;
        g.beginPath(); g.moveTo(x + dx - 5.5, y - 3); g.lineTo(x + dx + 5.5, y - 3); g.stroke();
      }
      g.lineWidth = 1.8;
      g.strokeStyle = edge;
      for (const dx of [-8, 8]) { g.beginPath(); g.arc(x + dx, y + 1, 5, Math.PI * 0.2, Math.PI * 0.8); g.stroke(); }
      g.strokeStyle = ink;
    }
    g.lineWidth = 3;
    g.beginPath();
    g.moveTo(x - 6, y + 13); g.lineTo(x + 6, y + 13);
    g.stroke();
  } else if (mood === "sad") {
    // brows raised at the inner ends, round eyes, a small frown and a tear
    if (!shades) {
      g.lineWidth = 2.4;
      g.beginPath();
      g.moveTo(x - 14, y - 6); g.lineTo(x - 5, y - 11);
      g.moveTo(x + 14, y - 6); g.lineTo(x + 5, y - 11);
      g.stroke();
      for (const dx of [-8, 8]) { g.beginPath(); g.arc(x + dx, y - 1, 2.8, 0, Math.PI * 2); g.fill(); }
    }
    g.lineWidth = 3;
    g.beginPath();
    g.arc(x, y + 17, 7, Math.PI * 1.2, Math.PI * 1.8);
    g.stroke();
    g.fillStyle = "#ffffff";
    g.beginPath();
    g.ellipse(x + 11, y + 7, 2.4, 3.4, 0, 0, Math.PI * 2);
    g.fill();
  } else {
    if (!shades) for (const dx of [-8, 8]) { g.beginPath(); g.arc(x + dx, y - 4, 2.8, 0, Math.PI * 2); g.fill(); }
    g.beginPath();
    g.arc(x, y + 3, 9, Math.PI * 0.15, Math.PI * 0.85);
    g.stroke();
    g.fillStyle = "rgba(244,130,130,0.45)";
    for (const dx of [-14, 14]) { g.beginPath(); g.arc(x + dx, y + 4, 3.6, 0, Math.PI * 2); g.fill(); }
  }
}

export class Faces {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  /** sprites by `lookKey`, drawn the first time a look is needed */
  private sprites = new Map<string, HTMLCanvasElement>();
  private faces: Face[] = [];
  private raf = 0;
  /** each platform's country (T-1907), looked up at its first face */
  private countries = new Map<string, string>();

  constructor(private map: MlMap, private overlay: Overlay) {
    map.on("resize", () => this.canvas && fitSparse(this.canvas, this.map, this.faces.length > 0));
    overlay.afterMapFrame.push(() => {
      if (this.faces.length) this.draw();
    });
  }

  /** Faces alive on one platform now. */
  on(station: string): number {
    let n = 0;
    for (const f of this.faces) if (f.station === station) n++;
    return n;
  }

  get alive() {
    return this.faces.length;
  }

  /** `count` faces from the platform of `station` (`lng`, `lat` its position, for its country),
   * rising from `spot`'s side of its drawn box, each in a free place along it, staggered over the
   * next stretch of the train's stop. `near` is asked only for a face that talks. */
  spawn(station: string, lng: number, lat: number, spot: PlatformSpot, count: number, mood: Mood, near: () => Near) {
    const room = Math.min(count, MAX_PER_PLATFORM - this.on(station), MAX_ALIVE - this.faces.length);
    if (room <= 0) return;
    this.ensure();
    const now = performance.now();
    let country = this.countries.get(station) ?? null;
    if (!country && (country = countryAt(lng, lat))) this.countries.set(station, country);
    const side = `${station}|${spot.side}`;
    const used = new Array<number>(SLOTS).fill(0);
    for (const f of this.faces) if (f.side === side) used[f.slot]++;
    const n = spot.line.length / 2;
    for (let i = 0; i < room; i++) {
      // the least used place, at random among equals
      const least = Math.min(...used), free = used.flatMap((u, k) => (u === least ? [k] : []));
      const slot = free[Math.floor(Math.random() * free.length)];
      used[slot]++;
      // places spread over the middle 80% of the box, a little jitter within each
      const t = Math.max(0, Math.min(1, 0.1 + (0.8 * (slot + 0.5 + (Math.random() - 0.5) * 0.4)) / SLOTS)) * (n - 1);
      const j = Math.min(n - 2, Math.floor(t)), r = t - j;
      const at = (p: ArrayLike<number>, o: number) => p[j * 2 + o] + (p[j * 2 + 2 + o] - p[j * 2 + o]) * r;
      const look = pickLook(mood, Math.random, country, moneyState.peek()?.bought);
      this.faces.push({
        station, side, slot, lng: at(spot.line, 0), lat: at(spot.line, 1), alng: at(spot.across, 0), alat: at(spot.across, 1),
        born: now + i * 160 + Math.random() * 220, look, sway: (Math.random() * 2 - 1) * 5,
        // nobody asleep or knocked out talks
        say: !look.expr && Math.random() < SAY_CHANCE ? this.say(country, mood, near()) : null,
      });
    }
    if (!this.raf) this.raf = requestAnimationFrame(() => this.frame());
  }

  private say(country: string | null, mood: Mood, { hour, lines }: Near): string | null {
    const ctx = this.ctx;
    if (!ctx) return null;
    ctx.font = this.bubbleFont();
    return phraseFor(country, mood, hour, lines.filter((n) => ctx.measureText(n).width <= MAX_NAME_PX), Math.random);
  }

  private bubbleFont() {
    return `600 11px ${getComputedStyle(this.map.getContainer()).fontFamily || "sans-serif"}`;
  }

  /** Drop every face (the switch turned off, or the view left the platforms' zoom). */
  clear() {
    this.faces = [];
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.wipe();
  }

  private ensure() {
    if (this.canvas) return;
    const c = document.createElement("canvas");
    c.className = "overlay faces";
    this.overlay.canvas.after(c);
    this.canvas = c;
    this.ctx = c.getContext("2d");
    fitSparse(c, this.map, false);
  }

  private wipe() {
    if (this.canvas) fitSparse(this.canvas, this.map, false);
  }

  /** The animation loop: a draw on each frame while faces are alive, but on MapLibre's frames from
   * `afterMapFrame`, so the faces move with the camera of the frame they are shown in (T-1418). */
  private frame() {
    this.raf = 0;
    if (!this.overlay.mapFrameQueued()) this.draw();
    if (this.faces.length) this.raf = requestAnimationFrame(() => this.frame());
  }

  private draw() {
    const ctx = this.ctx, sp = this.sprites;
    if (!ctx || !this.canvas) return;
    const now = performance.now(), dpr = this.map.getPixelRatio(), zoom = this.map.getZoom();
    const life = (f: Face) => (f.say ? SAY_MS : LIFE_MS);
    this.faces = this.faces.filter((f) => now - f.born < life(f));
    fitSparse(this.canvas, this.map, this.faces.length > 0);
    if (!this.faces.length) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // a little larger the closer the view, from 14 px at the platforms' zoom to 20 px
    const size = 14 + 6 * Math.min(1, Math.max(0, (zoom - 14) / 3));
    const out = ACROSS * plainBoxHalfPx(this.overlay.renderer.stationStyle, zoom);
    // bubbles go on after every face, so that no face covers one
    const bubbles: { text: string; x: number; y: number; alpha: number }[] = [];
    for (const f of this.faces) {
      const u = (now - f.born) / life(f);
      if (u < 0) continue;
      const p = this.map.project([f.lng, f.lat]), q = this.map.project([f.alng, f.alat]);
      const ql = Math.hypot(q.x - p.x, q.y - p.y) || 1;
      const px = p.x + ((q.x - p.x) / ql) * out, py = p.y + ((q.y - p.y) / ql) * out;
      const ease = 1 - (1 - u) * (1 - u);
      ctx.globalAlpha = Math.min(1, u * 8) * (u < 0.55 ? 1 : 1 - (u - 0.55) / 0.45) * 0.95;
      const x = px + f.sway * Math.sin(u * Math.PI * 2), y = py - RISE_PX * ease - 4;
      const key = lookKey(f.look);
      let img = sp.get(key);
      if (!img) {
        if (sp.size >= 500) sp.clear();
        img = sprite(f.look);
        sp.set(key, img);
      }
      const s = size * SPRITE_SCALE * (f.look.child ? CHILD_SCALE : 1);
      ctx.drawImage(img, x - s / 2, y - (FACE_Y * s) / SPRITE, s, s);
      if (f.say) {
        const clearance = f.look.acc in drawings ? FACE_Y : FACE_R + 10;
        bubbles.push({ text: f.say, x, y: y - (clearance * s) / SPRITE, alpha: ctx.globalAlpha });
      }
    }
    if (bubbles.length) {
      ctx.font = this.bubbleFont();
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      // whatever way the page reads: an Arabic phrase carries its own direction
      ctx.direction = "ltr";
      for (const b of bubbles) {
        ctx.globalAlpha = b.alpha;
        drawBubble(ctx, b.text, b.x, b.y);
      }
    }
    ctx.globalAlpha = 1;
  }
}

/** A speech bubble whose tail ends at (x, y), in the context's font. */
function drawBubble(ctx: CanvasRenderingContext2D, text: string, x: number, y: number) {
  const w = ctx.measureText(text).width + 12, r = 6;
  const left = x - w / 2, right = x + w / 2, bottom = y - TAIL_PX, top = bottom - BUBBLE_H;
  ctx.beginPath();
  ctx.moveTo(x - 4, bottom);
  ctx.arcTo(left, bottom, left, top, r);
  ctx.arcTo(left, top, right, top, r);
  ctx.arcTo(right, top, right, bottom, r);
  ctx.arcTo(right, bottom, left, bottom, r);
  ctx.lineTo(x + 3, bottom);
  ctx.lineTo(x, y);
  ctx.closePath();
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = LOOK.happy.ink;
  ctx.stroke();
  ctx.fillStyle = LOOK.happy.ink;
  ctx.fillText(text, x, top + BUBBLE_H / 2 + 0.5);
}
