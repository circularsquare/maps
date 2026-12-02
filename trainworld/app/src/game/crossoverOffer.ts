// T-5054 / T-5055: "Build crossovers" offer modal + blueprint S-curve preview (manual unreachable offer and long-way-around detour offer).

import { t } from "../i18n";
import { getWorldFrame } from "./cities";
import { minutesText, money } from "./format";
import { shownLine } from "./issues";
import { refreshBlueprintQuote } from "./quotes";
import { ask } from "./ui";
import { live } from "../map/live";
import { toLocal } from "../map/geo";
import { strokesFromParts } from "../map/trackStrokes";
import { clearCrossoverOffer, type EditAnswer } from "../workers/clockClient";
import type { CrossoverOffer } from "../workers/protocol";

const ARC_STEPS = 8;

interface LocalPt { x: number; y: number; r: number; z: number }

/** Sample a 4-vertex crossover S-curve (`[x, y, radius, level]` in world coords) into a local-coord polyline. */
function crossoverPolyline(verts: readonly number[], offset: number): Float32Array {
  const frame = getWorldFrame();
  const pts: LocalPt[] = [];
  for (let i = 0; i < 4; i++) {
    const k = offset + i * 4;
    const [lon, lat] = frame.toLonLat(verts[k], verts[k + 1]);
    const [x, y] = toLocal(lon, lat);
    const scale = 1 / Math.max(0.1, Math.cos((lat * Math.PI) / 180));
    pts.push({ x, y, r: verts[k + 2] * scale, z: verts[k + 3] });
  }
  const out: number[] = [pts[0].x, pts[0].y, pts[0].z];
  for (let k = 1; k <= 2; k++) {
    const prev = pts[k - 1], curr = pts[k], next = pts[k + 1];
    const ux0 = curr.x - prev.x, uy0 = curr.y - prev.y, lu = Math.hypot(ux0, uy0);
    const vx0 = next.x - curr.x, vy0 = next.y - curr.y, lv = Math.hypot(vx0, vy0);
    if (lu < 1e-3 || lv < 1e-3) continue;
    const ux = ux0 / lu, uy = uy0 / lu, vx = vx0 / lv, vy = vy0 / lv;
    const dot = Math.max(-1, Math.min(1, ux * vx + uy * vy));
    const theta = Math.acos(dot);
    if (curr.r > 0.1 && theta > 1e-3 && theta < Math.PI - 1e-3) {
      const tanHalf = Math.tan(theta / 2);
      const tLen = Math.min(curr.r * tanHalf, lu * 0.49, lv * 0.49);
      const R = tLen / tanHalf;
      const ax = curr.x - ux * tLen, ay = curr.y - uy * tLen;
      const az = curr.z + (prev.z - curr.z) * (tLen / lu);
      const bz = curr.z + (next.z - curr.z) * (tLen / lv);
      const s = ux * vy - uy * vx >= 0 ? 1 : -1;
      const cx = ax - s * uy * R, cy = ay + s * ux * R;
      const a0 = Math.atan2(ay - cy, ax - cx);
      const sweep = s * theta;
      for (let j = 0; j <= ARC_STEPS; j++) {
        const frac = j / ARC_STEPS;
        const ang = a0 + sweep * frac;
        out.push(cx + Math.cos(ang) * R, cy + Math.sin(ang) * R, az + (bz - az) * frac);
      }
    } else {
      out.push(curr.x, curr.y, curr.z);
    }
  }
  out.push(pts[3].x, pts[3].y, pts[3].z);
  return new Float32Array(out);
}

function setOfferPreview(verts: readonly number[] | null) {
  const ov = live.overlay;
  if (!ov) return;
  if (!verts || verts.length < 16) {
    ov.renderer.setPreview(null);
    ov.invalidate();
    return;
  }
  const parts: Float32Array[] = [];
  for (let o = 0; o + 15 < verts.length; o += 16) {
    parts.push(crossoverPolyline(verts, o));
  }
  ov.renderer.setPreview(parts.length ? strokesFromParts(parts, false, true, 0, parts.length) : null);
  ov.invalidate();
}

/** Show the blueprint S-curve preview on the map and open the "Build crossovers" offer modal (manual unreachable or detour). */
export function showCrossoverOffer(offer: CrossoverOffer, accept: () => Promise<EditAnswer>, decline?: () => void) {
  setOfferPreview(offer.verts);
  const line = shownLine(offer.line)?.name ?? "";
  const detour = (offer.savedS ?? 0) > 0;
  const text = detour
    ? (offer.price > 0
      ? t("crossovers.detourPromptPrice", { line, count: offer.count, time: minutesText(offer.savedS! / 60), price: money(offer.price * 1e6) })
      : t("crossovers.detourPrompt", { line, count: offer.count, time: minutesText(offer.savedS! / 60) }))
    : (offer.price > 0
      ? t("crossovers.offerPromptPrice", { line, count: offer.count, price: money(offer.price * 1e6) })
      : t("crossovers.offerPrompt", { line, count: offer.count }));
  ask.value = {
    plain: true,
    safe: true,
    text,
    yes: t("crossovers.buildAction", { count: offer.count }),
    no: detour ? t("crossovers.keepThisWay") : t("toolNotes.cancel"),
    stay: () => {
      setOfferPreview(null);
      clearCrossoverOffer();
      decline?.();
    },
    run: () => {
      setOfferPreview(null);
      void accept().then((a) => { if (a.ok) refreshBlueprintQuote(); });
    },
  };
}
