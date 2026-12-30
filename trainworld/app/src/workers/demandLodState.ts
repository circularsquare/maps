// The level-of-detail state of the demand pool (T-1223, notes/T-1206.md): which zones are wanted fine, the level each
// zone's pack was last posted at, and the checks that change them. The rules it decides by are in demandLod.ts; the
// pool's side of it (opening a zone again at its new level) comes in through `LodHooks`.

import { activeCity, cityById, getWorldFrame, isCity, type CityId } from "../game/cities";
import { editsSettling, refiningZone, roughZones } from "../game/demand";
import { display, selection } from "../game/ui";
import { gameLoadArmed } from "../game/loading";
import { nearbyZones, zoneAt } from "../game/zones";
import { packToLngLat } from "../game/coords";
import { reportDemandFine } from "../game/openedZones";
import { world } from "../game/world";
import { viewCentre } from "../game/listScope";
import { phoneLoad } from "./deviceMemory";
import { builtKeep, firstFine, LEFT_ALONE_MS, LOD_COARSE, LOD_FINE, lodBudgetGB, lodMode, planFine, VIEW_SETTLE_MS, EDIT_KEEP_MS, zonesGB } from "./demandLod";
import type { Service } from "./demandClient";

export const DEBUG_LOD = new URLSearchParams(location.search).get("debug") === "1";

/** What the level checks need of the pool. */
export interface LodHooks {
  knownReach(): Set<CityId> | null;
  withoutBroken(ids: Set<CityId>): Set<CityId>;
  viewedSet(): Set<CityId>;
  /** the pool has failed, holds a load or a cached solve, or has a loading save's zones still on the way */
  waiting(): boolean;
  refreshComes(): boolean;
  flush(): void;
  /** the zone's pack is open in every worker */
  isOpen(id: CityId): boolean;
  /** the zone's pack is open and still fetched, so it can be opened again at another level */
  relevelable(id: CityId): boolean;
  /** open the zone again in every worker (`fetchCity`) */
  reopen(id: CityId): void;
  refineAside(): void;
}

export class DemandLod {
  constructor(private h: LodHooks) {}

  // --- Level of detail (T-1223, notes/T-1206.md) -------------------------------------------------

  get lod() { return lodMode(display.peek().coarseDemand); }
  /** the zones wanted fine; `lodZones` the zones the last check decided for (a zone reached since
   * opens fine: a station was just built there) */
  fine = new Set<CityId>();
  lodZones: Set<CityId> | null = null;
  /** the save's `demandFine` (null: it has none), until the first fine set is made */
  savedFine: string[] | null = null;
  /** the level each zone's pack was last sent to the solving workers at */
  levelPosted = new Map<CityId, number>();
  /** zones being opened again at another level: open as far as loading goes */
  releveling = new Set<CityId>();
  /** Only these promotions belong to the quiet solve. A selection while packs open needs an ordinary solve. */
  refreshFine = new Set<CityId>();
  /** wall ms each zone was last in priorities 1-3, was made fine, was edited */
  touched = new Map<CityId, number>();
  madeFine = new Map<CityId, number>();
  edited = new Map<CityId, number>();
  /** T-2005: wall ms each zone last had a station placed or a stop added (never pruned); a loaded
   * save's last two builds (`demandBuilt`) start at 2 and 1, before any build of this session */
  built = new Map<CityId, number>();
  viewAt: { id: CityId | null; at: number } = { id: null, at: 0 };
  private lodTimer = 0;
  private lodTick = 0;

  /** The edit note holds the next level check. The periodic check alone promises no change. */
  get levelChangePending(): boolean {
    return editsSettling.peek() || !!this.lodTimer || this.releveling.size > 0;
  }

  /** The wanted level, before allowing for the idle refresh. */
  levelFor(id: CityId): number {
    if (this.lod !== "auto") return this.lod === "fine" ? LOD_FINE : LOD_COARSE;
    return !this.lodZones?.has(id) || this.fine.has(id) ? LOD_FINE : LOD_COARSE;
  }
  /** T-7621: zone `id` is open fine and no longer wanted so. It stays as it is until the next quiet refresh (`leave`), or
   * the budget (`lodApply`): on its own the change would solve again, and move figures, with nothing edited. */
  private waits(id: CityId): boolean {
    return this.lod === "auto" && this.levelPosted.get(id) === LOD_FINE && !this.releveling.has(id) && this.levelFor(id) === LOD_COARSE;
  }
  private forRefresh(id: CityId): boolean {
    return this.lod === "auto" && this.levelPosted.get(id) === LOD_COARSE && this.levelFor(id) === LOD_FINE
      && this.edited.has(id) && !this.releveling.has(id) && this.h.refreshComes() && !this.isLookedAt(id);
  }
  refining(id: CityId): boolean {
    return this.levelPosted.has(id) && this.levelFor(id) === LOD_FINE && !this.forRefresh(id);
  }
  /** A re-deal must preserve the posted level in either direction while a zone waits. */
  openLevel(id: CityId): number {
    return this.waits(id) ? LOD_FINE : this.forRefresh(id) ? LOD_COARSE : this.levelFor(id);
  }
  /** The zones waiting to go coarse. */
  leaving(): CityId[] {
    return [...this.levelPosted.keys()].filter((id) => this.h.relevelable(id) && this.waits(id));
  }
  coarseOf(cities: CityId[]): CityId[] {
    return cities.filter((id) => this.levelPosted.get(id) === LOD_COARSE);
  }

  isLookedAt(id: CityId): boolean {
    return this.lookedAt(Date.now()).includes(id);
  }
  private lookedAt(now: number): CityId[] {
    const out: CityId[] = [];
    const add = (id: CityId | null | undefined) => { if (id && !out.includes(id)) out.push(id); };
    const v = this.h.viewedSet().has(activeCity.peek()) ? activeCity.peek() : null;
    // (T-4103: on a phone the view keeps a fine zone fine but never refines a coarse one: about 140 MB for a minute
    // after a pan, for a few MB of detail)
    if (v && this.viewAt.id === v && now - this.viewAt.at >= VIEW_SETTLE_MS && (!phoneLoad() || this.fine.has(v))) add(v);
    for (const id of this.selectedZones()) add(id);
    return out;
  }

  /** Priority 2: the zones the selection is about. */
  private selectedZones(): CityId[] {
    const sel = selection.peek();
    const at = (x: number, y: number) => zoneAt(...packToLngLat(x, y));
    if (sel?.kind === "city") return [sel.city as CityId];
    if (sel?.kind === "commuters") return [activeCity.peek()];
    if (sel?.kind === "trip") return [at(...sel.from), ...(sel.to ? [at(...sel.to)] : [])].filter((id): id is CityId => !!id);
    if (sel?.kind === "station") {
      const s = world.peek()?.save.stations.find((x) => x.id === sel.station);
      const id = s && zoneAt(s.lng, s.lat);
      return id ? [id] : [];
    }
    return [];
  }

  /** Check soon (a view settling, a click, an edit). */
  lodSoon(ms = 0) {
    if (this.lod === "fine") return;
    clearTimeout(this.lodTimer);
    this.lodTimer = setTimeout(() => this.lodCheck(), ms) as unknown as number;
    if (!this.lodTick && this.lod === "auto") this.lodTick = setInterval(() => this.lodCheck(), 30_000) as unknown as number;
  }

  /** A load's time (or a cached solve's) is no zone's time left alone. */
  touchFine(now: number) {
    for (const id of this.fine) if (this.touched.has(id)) this.touched.set(id, now);
  }

  /** The zones a solve covers, once their reach is known. */
  private lodReach(): CityId[] | null {
    const r = this.h.knownReach();
    return r ? [...this.h.withoutBroken(new Set(r))] : null;
  }

  /** A game is loading: its fine set is made afresh once its reach is known (`saved`: its save's list;
   * `built`: its save's last two builds, latest first). */
  lodReset(saved: string[] | null, built: string[][] | null = null) {
    this.refreshFine.clear();
    this.lodZones = null;
    this.savedFine = saved;
    this.fine = new Set();
    this.touched.clear();
    this.madeFine.clear();
    this.edited.clear();
    this.built.clear();
    (built ?? []).slice(0, 2).forEach((ids, i) => { for (const id of ids) if (isCity(id) && !this.built.has(id as CityId)) this.built.set(id as CityId, 2 - i); });
  }

  /** A game's first fine set (`firstFine`), from the save's list or the budget. */
  initFine(zones: CityId[]) {
    const c = viewCentre.peek() ?? cityById(activeCity.peek())?.center ?? [0, 0], k = Math.cos((c[1] * Math.PI) / 180);
    const d = (id: CityId) => { const z = cityById(id); return z ? ((z.center[0] - c[0]) * k) ** 2 + (z.center[1] - c[1]) ** 2 : Infinity; };
    // (a zone edited since the game began: the edit holds it fine at the next check, so it opens fine now)
    const order = [...this.edited.keys(), activeCity.peek(), ...nearbyZones.peek(), ...zones.slice().sort((a, b) => d(a) - d(b))];
    this.fine = firstFine(zones, order, this.savedFine, lodBudgetGB());
    // (T-2458: a zone selected already opens fine, the save's list or the budget notwithstanding)
    for (const id of this.selectedZones()) if (zones.includes(id)) this.fine.add(id);
    this.lodZones = new Set(zones);
    const now = Date.now();
    for (const id of this.fine) { this.touched.set(id, now); this.madeFine.set(id, now); }
    this.savedFine = null;
    if (DEBUG_LOD) console.info(`T1223 first fine set: ${this.fine.size} of ${zones.length} zones fine (${[...this.fine].slice(0, 8).join(",")})`);
  }

  /** T-4191: zones a game's load hold has reached beyond its first set join it coarse, except a zone edited or selected
   * meanwhile: it is held fine at the first check after the hold, so it opens fine now, not coarse and then again fine. */
  reachedInLoad(ids: Iterable<CityId>) {
    const now = Date.now(), picked = new Set(this.selectedZones());
    for (const id of ids) {
      this.lodZones!.add(id);
      if ((this.edited.has(id) || picked.has(id)) && !this.fine.has(id)) { this.fine.add(id); this.touched.set(id, now); this.madeFine.set(id, now); }
    }
  }

  /** T-2458: a zone selected while a game's load solve is still to be sent is made fine now, and opened again at that
   * level if it is open coarse already, rather than solved coarse and refined by a second whole solve after the load. */
  selectedInLoad() {
    if (this.lod !== "auto" || !this.lodZones) return;
    const now = Date.now();
    let any = false;
    for (const id of this.selectedZones()) {
      if (!this.lodZones.has(id) || this.fine.has(id)) continue;
      this.fine.add(id);
      this.touched.set(id, now);
      this.madeFine.set(id, now);
      any = true;
    }
    if (any) this.lodApply();
  }

  /** Work the fine set out again and open the zones whose level changed at their new one. */
  private lodCheck() {
    clearTimeout(this.lodTimer);
    this.lodTimer = 0;
    // (a game loading makes its first fine set from its own reach, in `ensure` or `stationsAhead`)
    if (this.lod === "fine" || this.h.waiting() || gameLoadArmed()) return;
    if (this.lod === "auto" && !this.lodZones) return;
    const now = Date.now();
    // T-2180: no level changes while edits settle (the edit note's figures would mix them in), and
    // that time counts as looked at, so a fine zone's ten minutes left alone start after
    if (editsSettling.peek()) {
      for (const id of this.fine) this.touched.set(id, now);
      return;
    }
    if (this.lod === "coarse") return void this.lodApply();
    const zones = this.lodReach();
    if (!zones) return;
    const held = this.lookedAt(now);
    for (const [id, t] of [...this.edited].sort((a, b) => b[1] - a[1])) if (now - t < EDIT_KEEP_MS && !held.includes(id)) held.push(id);
    for (const id of held) this.touched.set(id, now);
    // a zone reached since the last check counts as just made fine (it opened fine)
    const fresh = zones.filter((id) => !this.lodZones!.has(id));
    for (const id of fresh) { this.fine.add(id); this.touched.set(id, now); this.madeFine.set(id, now); }
    const keep = builtKeep(this.built, new Set(zones));
    const next = planFine({ zones, held, near: nearbyZones.peek(), fine: this.fine, touched: this.touched, madeFine: this.madeFine, now, budget: lodBudgetGB(), keep });
    for (const id of next) if (!this.fine.has(id)) this.madeFine.set(id, now);
    // Expiring an edit must not start a solve while its city still waits for the idle refresh.
    for (const [id, t] of this.edited) if (now - t >= EDIT_KEEP_MS && !this.forRefresh(id)) this.edited.delete(id);
    for (const id of [...this.touched.keys()]) if (!next.has(id) && now - this.touched.get(id)! >= LEFT_ALONE_MS) this.touched.delete(id);
    this.fine = next;
    this.lodZones = new Set(zones);
    reportDemandFine(zones.filter((id) => next.has(id)), keep);
    this.lodApply();
    // A paused refresh can have the pack open already when the view settles, with no further pack event.
    if (this.refreshFine.size) this.h.flush();
  }

  /** T-4117: the setting changed. Back to the rules, the fine set is made afresh as a game's first (the save's list
   * while this game has not made one), then the next check opens each zone at its level; coarse, every zone goes
   * coarse at that check. A loading game's card holds the change until it goes. */
  lodSwitched() {
    if (this.lod === "auto") {
      this.lodZones = null;
      const zones = this.lodReach();
      if (zones) this.initFine(zones);
      this.edited.clear();
    }
    this.lodSoon();
  }

  /** Open again each zone open at a level it should no longer have; those waiting to go coarse only when the zones,
   * with what goes fine now, are over the budget. */
  private lodApply() {
    const open = [...this.levelPosted.keys()];
    const over = zonesGB(open, new Set(open.filter((id) => this.levelPosted.get(id) === LOD_FINE || this.openLevel(id) === LOD_FINE))) > lodBudgetGB();
    this.relevel(open.filter((id) => this.h.relevelable(id) && !this.releveling.has(id)
      && this.levelPosted.get(id) !== this.levelFor(id) && !this.forRefresh(id) && (over || !this.waits(id))));
  }

  /** Both directions share one solve. Only demotions can cause a refresh on their own. */
  leave(): boolean {
    const ids = this.leaving();
    for (const id of this.levelPosted.keys()) if (this.h.relevelable(id) && this.forRefresh(id)) {
      this.refreshFine.add(id);
      ids.push(id);
    }
    this.relevel(ids);
    return ids.length > 0;
  }

  /** Open zones again, in every worker, at their level now: those that change together do so together, so one solve
   * covers them (`flush`). */
  private relevel(change: CityId[]) {
    if (DEBUG_LOD && change.length) console.info(`T1223 levels change: ${change.map((id) => `${id}:${this.levelFor(id)}`).join(",")}`);
    for (const id of change) {
      this.releveling.add(id);
      this.h.reopen(id);
    }
    this.lodShown();
    this.h.refineAside();
  }

  /** The zones whose shown figures are coarse (`roughZones`) and the zone in view being worked out
   * in detail (`refiningZone`). `cities` and `coarse`: a solve's zones just shown and which of them
   * were coarse. */
  lodShown(cities?: CityId[], coarse?: CityId[]) {
    if (cities) {
      const c = new Set(coarse ?? []), next = new Set(roughZones.peek());
      let changed = false;
      for (const id of cities) if (c.has(id) !== next.has(id)) { changed = true; if (c.has(id)) next.add(id); else next.delete(id); }
      if (changed) roughZones.value = next;
    }
    const v = activeCity.peek();
    const refining = roughZones.peek().has(v) && this.refining(v) ? v : null;
    if (refiningZone.peek() !== refining) refiningZone.value = refining;
  }

  /** T-1223, `?debug=1`: the fine set and levels, for checks. */
  lodState() {
    const zones = this.lodReach() ?? [];
    const open = [...this.levelPosted].filter(([id]) => this.h.isOpen(id));
    return { mode: this.lod, fine: [...this.fine], fineOpen: open.filter(([, l]) => l === LOD_FINE).map(([id]) => id), coarseOpen: open.filter(([, l]) => l === LOD_COARSE).map(([id]) => id), releveling: [...this.releveling], refining: refiningZone.peek(), rough: [...roughZones.peek()], built: [...this.built].sort((a, b) => b[1] - a[1]).map(([id]) => id), zonesGB: zonesGB(zones, this.fine), budgetGB: lodBudgetGB() };
  }

  /** The zones a new network changed (stations added, removed or moved; lines whose stops, trains or
   * cars changed: the zones of the stops that changed, else of the stops in the zone in view). */
  noteEdits(prev: Service, next: Service) {
    const f = getWorldFrame(), zone = (s: { x: number; y: number }) => zoneAt(...f.toLonLat(s.x, s.y));
    const was = new Map(prev.stations.map((s) => [s.id, s])), now = new Map(next.stations.map((s) => [s.id, s]));
    const zones = new Set<CityId | null>(), built = new Set<CityId | null>();
    for (const s of next.stations) { const o = was.get(s.id); if (!o || o.x !== s.x || o.y !== s.y) { zones.add(zone(s)); built.add(zone(s)); } }
    for (const s of prev.stations) if (!now.has(s.id)) zones.add(zone(s));
    const lines = new Map(prev.lines.map((l) => [l.id, l]));
    const view = activeCity.peek();
    for (const l of next.lines) {
      const o = lines.get(l.id);
      if (o && o.stops.join() === l.stops.join() && o.tph.join() === l.tph.join() && o.cars === l.cars) continue;
      const had = new Set(o?.stops ?? []), has = new Set(l.stops);
      const moved = [...l.stops.filter((s) => !had.has(s)), ...(o?.stops ?? []).filter((s) => !has.has(s))];
      const at = (id: string) => { const s = now.get(id) ?? was.get(id); return s ? zone(s) : null; };
      if (moved.length) for (const id of moved) zones.add(at(id));
      else if (l.stops.some((id) => at(id) === view)) zones.add(view);
      for (const id of l.stops) if (!had.has(id)) built.add(at(id));
    }
    const t = Date.now();
    for (const id of zones) if (id) this.edited.set(id, t);
    for (const id of built) if (id) this.built.set(id, t);
  }
}
