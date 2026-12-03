# T-5166: Join facing side platforms into one island platform (design, for Anita's approval)

Anita 12-02 (asks-log a-2026-12-02-2, DECISIONS 2026-12-02): replaces Draw platform; in 0.5 "so players can convert
existing stations"; joining two facing side-platform stations on separate tracks (curved or not parallel too) makes
one tapering island, at least 5 m wide, overhangs keep side-platform width; same-platform island changes take
0 minutes instead of 2 "so complex setups feel worthwhile".

Code read: `sim/src/track/wasm/{wedge,demand,joins,across,stations,platpic}.rs`, `sim/src/track/net/spread.rs`,
`sim/src/track/{complexes,params}.rs`, `sim/src/demand/kernel/search.rs`, `sim/src/demand/{kernel,trip,network,api}.rs`,
`app/src/map/{networkStations,stationGeometry}.ts`, `app/src/game/{links,boarding}.ts`.

---

## 1. Where things stand

**Stations and faces.** A station (`StationId`) owns one or more stop nodes; each stop node is anchored on one piece
and owns platforms `PlatformAt::On { piece, key, mid, face }`, one per track (single-track unit). `face` is
`FACE_LEFT`/`FACE_RIGHT` in the piece's frame (`net.rs:386`), 0 = no laid face (one-track Side stations and stations
from before T-3976). Templates (`stations.rs:1706 template_faces`): Side faces the outer two out and pairs the middle
into islands; Island pairs from the left; Single faces the pointer.

**Islands today come two ways, both derived (no saved island record):**
- *Lanes* (tracks side by side within `LANE_GAP_M` 8.5 m, headings within ~6 deg, `spread.rs:14-20`): adjacent
  tracks of one station facing each other are an island; the station spreads them to `TRACK_PITCH_M` 4 +
  `PLATFORM_STRIP_M` 6 = 10 m centre to centre (T-3976). Two lines drawn beside each other sit 8 m apart, so they
  are lanes. This path moves tracks, by design (platform auto-spacing), and is **not** changed by T-5166.
- *Wedges* (`wedge.rs`, T-3979): two stop nodes of **one** station on pieces that are not lanes, whose innermost faced
  tracks face each other: `measure_wedge_pair` checks family, level (2 m), heading (sin <= 0.7, ~45 deg), no
  crossing, then samples 5 points pairing A's platform with B's **by fraction of each platform** (assumes the two
  middles line up). Limits: 6 m centre to centre at the tip (2 m platform), 50 m to auto-place, 80 m to keep
  drawing. `station_wedges()` emits `[node_a, node_b, turned, slot_a, slot_b]`; the app (`networkStations.ts:636`)
  pairs 13 points along each **whole** platform into a fill fused with both stations' boxes.

So two facing side stations on separate tracks that the player joins with **Join to station** (`joins.rs`, T-3964,
within 300 m, both built or both blueprints, same upgrades) already become a wedge island if their middles line up.
What is missing: a lengthwise offset (overhangs) is measured wrong, the width limits are not hers, nothing offers the
join, faces of 0 never count as facing, and a third track between the two is not checked.

**Placing beside a station.** `beside_level` (`stations.rs:1146`) joins a new station to one on lanes beside it;
`joining` (`across.rs:354`) only joins into a **blueprint** station with no upgrades, else makes a separate station
"named alike". The Island template between two separate tracks auto-places a wedge (`wedge_parts`).

**Station panel picture** (`platpic.rs station_picture`): one group per stop node of a joined station, rows per
track with platform edges; joined stops already show together.

**Transfer time.** Demand merges snapshot stations (stop nodes) within `station_merge_m` 100 m into one demand
station (`api.rs:365`). A change at one demand station pays `transfer_min` 2 perceived min x `change_f` (0.5 inside
a station building) plus the platform walk between stop positions (`platform_adj`, `search.rs:3632`). Between demand
stations of one complex (`complexes.rs`: same station, link, building, centres <= 100 m or platforms <= 50 m) it is a
walk edge plus the change. T-3978 islands: `TrackApi::demand_islands` gives both platforms of an island one id per
route node (`rn_island`); `Graph::island_margin` saves `(change_f - 0.5) x 2` = 1 min, so an island change costs
1 min (no saving inside a building); the walk is still charged; trip explorer caps the factor at 0.5 (`trip.rs:592`).
The id only matches when both route nodes are at the same demand station (`trip.rs:595`, `platform_adj` `own`).

## 2. Geometry rule (one rule for joined islands and Y wedges)

A **joined island** is a pair of tracks A and B, each served by a platform of the **same station** on a different
piece that are not lanes of each other, measured along the stretch where both platforms run beside each other:

1. **Facing**: A's platform face points at B and B's at A, all along the stretch (lateral sign never flips: no
   crossing). A face of 0 counts as facing either way; the join lays the facing face on it (section 3).
2. **Same kind**: same track family, heights within 2 m (`WEDGE_LEVEL_M`), headings within 45 deg (`WEDGE_MAX_SIN`
   0.7, kept only to define "facing"; the width limit does the real work on curves).
3. **Width** = centre-to-centre distance minus `TRACK_PITCH_M` 4 m (2 m from each centre line to the platform edge,
   the same sum that makes today's 6 m island 10 m apart). Proposed: **at least 5 m** (9 m apart) and **at most
   30 m** (34 m apart).
4. **Stretch**: sample A's faced track every 5 m over its platform; at each sample project onto B's faced track
   (`net.project` + slot offset). A sample counts when its projection lies inside B's platform and its width is
   within 5-30 m. The island is the **longest contiguous run** of counted samples; it must be at least the family's
   shortest platform (60 m rail, 20 m tram, `spec().platform.0`). B's stretch is the projection of A's ends.
5. **Nothing between**: no other live track at that level (2 m) crosses the island polygon (grid query, as
   `wedge_parts` already does). Today's wedge code does not check this.

**Why 5 and 30.** 5 m is hers; it sits just under the game's standard 6 m island. 30 m is about five standard
islands: still a walk of under half a minute across, so "the same platform" stays honest, and well under the 50 m
platform gap at which stations already join a complex on foot. Two stations 100 m apart never merge into a slab;
they stay a complex with a walk, as today. Real islands mostly run 6-15 m; wide ends of Y-wedge platforms reach
roughly 20-30 m. (Figures from general knowledge, no source checked.)

**Shape.** Island polygon over the stretch only: A's platform edge (A's track + 2 m toward B) over A's stretch, then
B's edge back over B's, ends closed straight across. A curved or diverging pair gives a curved trapezoid or taper.
**Overhangs**: everything of either platform outside the stretch is that station's ordinary side platform, at the
standard width (the boxes are drawn as today; the island fill is only added over the stretch). This also covers a
Y-wedge's tip where the tracks come closer than 9 m, and a curve that opens wider than 34 m: those ends simply stay
side platforms.

**One rule, one place.** `measure_wedge_pair` becomes `island_stretch(a, b) -> Option<Stretch>` in `wedge.rs`
(rename the file `island.rs`), used by `wedge_parts` (Island template between two tracks), the new placement join,
`station_wedges` (renamed `station_islands`, rows grow from 5 to 9 numbers: `[node_a, node_b, turned, slot_a,
slot_b, a0, a1, b0, b1]`, the stretch as fractions of each platform), `demand_islands` and the app's drawing and
picking. The constants `WEDGE_MIN_GAP_M` 6, `WEDGE_MAX_GAP_M` 50 and `WEDGE_RENDER_MAX_GAP_M` 80 go, replaced by
`ISLAND_MIN_WIDTH_M` 5 and `ISLAND_MAX_WIDTH_M` 30. No separate "keep drawing up to 80 m" rule: an island that
stretches past 30 m after an edit just shrinks to the stretch that still fits.

**Single track is the only real unit.** The island is a relation between two single tracks (piece + key); bundles
play no part. A double-track line's inner track can island with another line's inner track, a quad's outer track with
a single next to it. **No track ever moves** for a joined island: pieces that are not lanes are never spread across
(already so since T-3979's clustered `spread_of`). Lanes (up to 8.5 m apart) keep today's island path, which does
spread. Between 8.5 and 9 m neither applies (too close for a 5 m platform, too far to be lanes): no island, a small
hole worth knowing about.

## 3. Player UX

All three ways end in the same state: both stop nodes in one station, faces facing. Nothing new is saved.

1. **Placing a station facing another (Side or Single template).** When the ghost's outer faced track would form an
   island with a station already there (rule above, any station within 300 m), the ghost draws the fused island and
   the tag adds a line: *"Joins {name} as an island platform"* (draft). Click places it in that station, with faces
   laid toward each other, one undoable edit. Proposed default: join automatically when the ghost shows it; to keep
   them apart, **Make a separate station** in the panel (exists) or Ctrl+Z. (Open call 3.)
2. **Island template between two tracks** with no stations: today's auto-wedge, now under the 5-30 m rule.
3. **Existing stations: Join to station** (station panel, exists). While picking, hovering a station that would form
   an island shows the same tag line; the join lays any missing face. No new button. (Open call 4.)

**Built partner.** `joining` today will not put a new blueprint stop node into a built station (it makes a separate
one named alike), and `join_station` refuses built + blueprint. Proposed: for a joined island, the blueprint stop node
joins the built station straight away; `built` is already stored per stop node, Construct builds it, and
`demand_islands` already ignores the island until both are built. Stage 2 audits every reader of a station's shared
fields (`stop_nodes`, upgrades, off, panel, pricing) for the mixed case; if that proves too wide, fall back to joining
at Construct. Faces laid on a built station wait for Construct, as T-4829 already does.

**Afterwards, all derived:** deleting either side, **Make a separate station**, moving or shortening a platform, or
reshaping a track re-measures the pair: the island shrinks to what still fits or goes, and each side is a side
platform again; undo restores it. The station panel picture draws a joined island as one platform strip between the
two stop nodes' groups (it already shows them together).

**Draw platform goes**: `stationDraw.ts`, `add_drawn_platform` / `preview_drawn_platform` / `drawn_platform_pick` /
`compile_drawn_platform`, the `drawn` station edit, `DRAW_PLATFORM_ENABLED`, `Icon.drawPlatform`, i18n keys
`toolBar.drawPlatform` and `stationDraw.*`. Kept: a saved `build.template === "draw"` falls back to Side (one line).
Stations already placed with it are ordinary platform records and load unchanged.

## 4. Transfer time: 0 minutes

Her 12-02 rule covers **every** island change (lanes islands, Y wedges and joined islands alike), not only joined
ones. "0 minutes" proposed as: no fixed change minutes and no platform walk; the wait for the next train and the
transfer fare still count (they are the headway and money, not the change). Exact changes:

- `search.rs Graph::island_margin`: `change_f(v) * p.transfer_min` (was `(change_f - BUILDING_CHANGE).max(0) * ...`),
  so an island change is 0 inside or outside a station building. The heap's `cost - margin` push keeps the search
  monotonic at the larger margin (same mechanism as T-3978).
- `search.rs platform_adj`: a departure on the rider's own island adds no walk (`w` skips `pisl == isl`).
- `trip.rs` (trip explorer): same-island change factor 0 (was `min(f, 0.5)`), and no platform-walk leg for it.
- `api.rs` station merge: snapshot stations whose route nodes share an island id are one demand station whatever their
  distance (union after the 100 m merge), so a long overhang (two 400 m platforms overlapping by 60 m have middles
  340 m apart) still changes at one station. Lanes islands are one stop node already; most joined islands are
  inside 100 m anyway.
- `demand_islands`: wedge pairs come from `station_islands` (the new stretch rule); otherwise unchanged.
- Optional, crowds only: `boarding.rs pulses` walk 0 between two platforms of one island.

**Unchanged**: side platforms of one station (2 min + walk), changes within a complex or a link (walk + 2 min),
station buildings (1 min), a station with islands for some lines and side platforms for others (only same-island
pairs get 0). The real NYC save has no laid faces, so its figures do not move; saves with islands gain a little rail
(T-3978's change halved 2 to 1; this takes the last minute and the few-metre walk).

## 5. Saves and stages

**Saves: no new block, no level bump.** A joined island is derived from what is saved already: the shared station id
(`StationData.id`), platform records with faces (`LPF2`, `LFC1`), anchors. A save from before T-5166 in which two
stop nodes of one station already face each other 9-34 m apart gains the island on load; that is the rule working.

Stages (each inside one agent, under 500k tokens):

| Stage | What | Checks | Size |
|---|---|---|---|
| 1 Demand | 0-min island change for all islands (section 4), T-3978 test rewritten to 0, docs `demand-worldwide.md` + `demand-plain.md`, wiki transfer page, changelog c224 reworded | Rust tests with `--demand`, 1 NYC figure diff (expect 0) | ~150k |
| 2 Sim rule | `island_stretch` replacing `measure_wedge_pair`, `station_islands` 9-number rows, nothing-between check, placement join for Side/Single (`station_pick` flag + parts), `join_station` laying faces, built-partner join, Draw platform sim code removed | Rust tests: offset overhang, curve, too narrow / too wide clipped, track between refused, delete one side, separate, undo, save round trip | ~300k |
| 3 App | island fill over the stretch only (networkStations.ts), picking, ghost + tag line, Join to station hover line, panel strip, Draw platform app code and i18n removed, docs `track-and-service.md`, `ui-building.md`, `ui-map.md` | typecheck, 1 game run with a screenshot of an offset joined island | ~350k |

Stage 1 is independent and can land first. Stages 2 and 3 can run back to back in one tree.

Draft player text (for review at landing): tag line *"Joins {name} as an island platform"*; changelog
*"added joining two facing side platforms into one island platform"* (track); c224 reworded to *"changing trains
across an island platform now adds no transfer minutes"*; c191 left as it is.

## 6. Open calls for Anita

1. **Width 5-30 m** (9-34 m between track centres), island only over the stretch that fits and is at least one
   shortest platform long (60 m rail, 20 m tram); outside it, side platforms. *Recommend yes.*
2. **Y wedges take the same rule**, replacing their 2 m tip and 50 m cap: a Y's narrow end below 5 m shows as the two
   stations' side platforms instead of a sharp point. *Recommend yes* (one rule; the tip was never usable platform).
3. **Placing facing a station joins it automatically** when the ghost shows the island (keep apart: Make a separate
   station or Ctrl+Z), instead of asking each time. *Recommend automatic*, as placing beside a station on lanes does.
4. **Existing stations convert through Join to station** with the hover line, no new panel button. *Recommend yes for
   0.5*; a one-click "Make an island with {name}" button can follow if players miss it.
5. **"0 minutes" means** no change minutes and no walk; the train wait and transfer fare still count, for all islands.
   *Recommend yes.*
6. **Joining makes one station** (one name, fare and upgrades), as Join to station does today; two lines meeting at a
   cross-platform interchange share a name. *Recommend yes*; the alternative (an island between two stations that
   keep their own names) needs a new saved relation.
