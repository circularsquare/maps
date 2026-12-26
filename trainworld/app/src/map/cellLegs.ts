import { effect, untracked } from "@preact/signals";
import { activeCity, getWorldFrame, viewedZone, zonesTouching, type CityId } from "../game/cities";
import { CityBubbles, type BubbleAsk } from "../game/cityBubbles";
import { cityCells, demandAskTurn, legsKey } from "../game/demand";
import { EARTH_R } from "../game/frame";
import { isActive } from "../game/inactiveCities";
import { zoneFailures } from "../game/loading";
import { zoneShown } from "../game/realms";
import { tool } from "../game/ui";
import { nearbyZones, onBoundaries, zonesLoaded } from "../game/zones";
import { demandComing } from "../ui/Spinner";
import { distanceTo, footprintOf } from "../workers/cityReach";
import { numberedAt } from "../workers/clockSaves";
import { gameDemandView } from "./gameDemand";

type CellLegs = { key: string; xy: Float32Array; legs: Float32Array; first: boolean; final: WeakRef<NonNullable<BubbleAsk["dv"]>> | null };
const held = new Map<CityId, CellLegs>();
const asking = new Map<CityId, CityBubbles>();
let game = numberedAt.peek();
let revision = 0;
let onReady: (() => void) | null = null;

export const legsRevision = () => revision;
export function onLegsReady(fn: () => void) {
  onReady = fn;
}
function changed() {
  revision++;
  if (onReady) untracked(onReady);
}

// Trip snapping needs the focus city's own cells and, at the final, its regional trips too.
export function heldLegs() {
  const cells = held.get(activeCity.peek());
  return cells?.final || !gameDemandView.peek()?.final ? cells : null;
}

const key = (src: string, dv: BubbleAsk["dv"]) => `${src}:${dv?.version}:${dv?.round}:${dv?.day}:${dv?.final}`;
const eligible = (id: CityId) => isActive(id) && zoneShown(id);

function reader(id: CityId) {
  return new CityBubbles(id, {
    last: () => undefined,
    drawn: () => !held.has(id) ? "none" : held.get(id)!.first ? "first" : "full",
    async draw(m, { dv, src }, still) {
      const cells = await cityCells(id).catch(() => null);
      if (!still()) return true;
      if (!cells || cells.n !== m.homeRail.length) return false;
      const legs = new Float32Array(cells.n);
      for (const a of [m.homeRail, m.homeWalk, m.homeDrive, m.workRail, m.workWalk, m.workDrive, m.homeNone, m.workNone])
        for (let i = 0; i < cells.n; i++) legs[i] += a[i];
      held.set(id, { key: key(src, dv), xy: cells.xy, legs, first: !!m.first, final: dv?.final && !m.first ? new WeakRef(dv) : null });
      changed();
      return true;
    },
  });
}

effect(() => {
  const t = tool.value, dv = gameDemandView.value;
  const ids = viewedZone.value ? [activeCity.value] : [];
  if (t === "station") ids.push(...nearbyZones.value);
  const wanted = new Set(ids.filter(eligible));
  const reset = game !== numberedAt.value;
  game = numberedAt.peek();
  for (const [id, b] of asking) {
    if (reset || !wanted.has(id) || (t !== "station" && t !== "trip")) {
      b.stop();
      asking.delete(id);
    }
  }
  for (const id of held.keys()) if (reset || !wanted.has(id)) held.delete(id);
  if (t !== "station" && t !== "trip") return;
  demandAskTurn.value;
  for (const id of wanted) {
    let b = asking.get(id);
    if (!b) asking.set(id, (b = reader(id)));
    const have = held.get(id);
    // A published final stays whole when the workers move on to different clusters.
    if (have?.final?.deref() === dv) continue;
    if (!have || have.first || have.key !== key(legsKey(id), dv)) b.want({ dv, purpose: "all" });
  }
  changed();
});

// zonesLoaded only wakes readers that used a network stand-in.
onBoundaries(changed);
effect(() => {
  demandComing.value;
  zoneFailures.value;
  zonesLoaded.value;
  changed();
});

export function near(lng: number, lat: number, r: number) {
  // the radius in world metres each way, so any frame's scale is right here
  const f = getWorldFrame();
  const [x, y] = f.fromLonLat(lng, lat);
  const dLat = (r / EARTH_R) * (180 / Math.PI), dLng = dLat / Math.cos((lat * Math.PI) / 180);
  const [ex] = f.fromLonLat(lng + dLng, lat), [, ny] = f.fromLonLat(lng, lat + dLat);
  const rx = Math.abs(ex - x), ry = Math.abs(ny - y);
  let legs = 0, coming = false, touched = false, counted = false;
  for (const { id } of zonesTouching(lng - dLng, lat - dLat, lng + dLng, lat + dLat)) {
    if (!eligible(id)) continue;
    const outline = footprintOf(id);
    if (outline && distanceTo(outline, lng, lat) > r) continue;
    touched = true;
    const cells = held.get(id);
    if (!cells) {
      if (asking.has(id) && demandComing.peek() && !zoneFailures.peek().has(id)) coming = true;
      continue;
    }
    counted = true;
    for (let i = 0; i < cells.legs.length; i++) {
      const dx = (cells.xy[i * 2] - x) / rx, dy = (cells.xy[i * 2 + 1] - y) / ry;
      if (dx * dx + dy * dy <= 1) legs += cells.legs[i];
    }
  }
  return touched && !counted && !coming ? null : { legs, coming };
}
