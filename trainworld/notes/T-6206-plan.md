# T-6206 plan: a crossing track never stops a station's tracks spreading

**Mid-build call (orchestrator 20, 12-11 20:20):** the exemption in `spread_clear` is a per-sample chainage band
(`|sf - csf| <= (outer_offset_m(n_p) + |p.d| + max_f) / sin(angle)`, per crossing of a pushed piece), replacing the
grown candidate box below. It is the fix for the Code-written review's finding 2 (artifacts/trainworld/claude-reviews/t6206.md:
the box dropped the crossing track for every sample of the push, so a track beside the station that crosses far away
could slip through); the band is narrower and keeps the same rule. Accepted as the plan's model.

Written 12-11 against master ed2930716. `net/spread.rs` is unchanged since her build 0fd3d81e (`git diff 0fd3d81e..HEAD`
on it is empty; T-6170 and T-6183 touched only `draw.rs`, `ops.rs` messages and tests). Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run.

## Where the refusal comes from
- Every spread (placing, the station tool's ghost, held plans, S refreshes) goes through `Network::spread_groups_raw`,
  which ends with `spread_clear` (net/spread.rs) unless `clamp_room`. `spread_clear` samples every moved track every
  5 m over its platforms and both S, and refuses (`NoRoomToSpread`) where the move brings it closer than
  `CLEAR_OTHER_M` (3.9 m) to any other track at the same level.
- Its candidate filter skips only crossover singles, pieces sharing an end node with the moved piece, and other levels.
  A flat crossing is not a node (R10: `Network::crossings`, found from piece centre lines in `derive.rs`
  `find_crossings`), so the crossing single is a candidate. Near a crossing the distance to it is about
  (metres along to the crossing) x sin(angle); any sideways move shortens it on one side, so every sample within about
  4 m / sin(angle) of the crossing fails. The station is accepted only once its whole S, plus that band, ends before
  the crossing. At her shallow S-curve crossing that band is long: "it is actually using all that distance".
- Nothing else in the room test sees the crossing: `room_out` stops at nodes, ramps, stations and parting pieces;
  `lanes_around` takes only pieces within `LANE_SIN` of parallel over the whole platform span.

## Simplest model and invariant
- **Invariant (new row R72):** a track that crosses a station's moved tracks on one level is never "in the way" of the
  spread; the moved tracks cross it flat. The only crossing that refuses a station is one inside its platforms
  (`PlatformCrossing`, already checked by `check_anchor` / `check_node_with` over each platform cover, net/stations.rs).
- **Model:** the crossing is already stored once, as its `Crossing` record in `Network::crossings` (one owner:
  `derive.rs` `find_crossings`, rebuilt for touched pieces on every derive). The spread moves tracks inside their piece;
  piece centre lines don't move, so the record is the same before and after the station. Nothing new is stored.
- **The rule in code:** in `spread_clear`, once per call, list the other pieces that have a `CrossKind::Flat` crossing
  with any piece the call's own `pushes` move, with the crossing point and its **band**. For each push, a candidate
  piece `f` on that list is skipped when its crossing point lies inside the push's existing candidate box (`bbox`)
  grown by that crossing's band on every side. Never skip `f == p.piece` (the same-piece track check stays).
- **The band** is how far along the moved track the crossing itself keeps the two within clearance:
  (`outer_offset_m` of the pushed piece's track count + `|p.d|` + `outer_offset_m` of `f`'s track count +
  `CLEAR_OTHER_M`) x k / sin(angle), the angle between the two pieces' headings at the crossing (`geom::pos_at` at `s1`
  and `s2`). Only existing constants; where sin(angle) is 0 the band is unbounded (the pieces run together there; an
  overlap is a `CrossKind::Overlap`, not Flat, and is never skipped). Neon's check (notes/T-6206-check.md) showed the
  plain `bbox` misses below about 14 degrees for a quad and a single: the outer track moved to 12 m comes within 3.9 m
  of `f` about 90 m from the centre-line crossing at 10 degrees, past the box's 56 m pad.
- **Wrap:** `Crossing::x` is canonical (derive.rs:431) while `bbox` x is raw: compare x as
  `frame::wrap_dx(c.x - box_mid_x).abs() <= box_half_w + band`, as the clearance loop already wraps.
- **Why the box and not "skip f everywhere":** a piece beside the station that crosses the moved track 2 km away must
  still count where it runs beside. The box is the stretch the clearance test already looks at, grown only by the
  stretch the crossing itself explains, so a station whose S ends just short of the crossing is treated the same as one
  whose S runs over it (no refusal band just past the S's end).
- **Nothing simpler:** dropping the 3.9 m test for all same-level pieces loses T-5088's parallel-neighbour refusals
  (`t5088_spread_refused_against_unjoined_or_other_family_neighbour` case 2, `t5088_two_spreads_past_lane_gap_...`).
  Making crossings nodes would be a save-format change for a placement rule.
- **Known lie (DECISIONS.md, track):** at a very shallow crossing the moved track runs closer than 3.9 m to the
  crossing track for a longer stretch, as any shallow flat crossing the player draws does today (R10). The crossing
  mark and its capacity resource stay at the centre-line crossing point; an outer track moved 6 m crosses the single
  up to 6 m / tan(angle) along from it.

## Trains at the crossing
- `capacity.rs` `build_crossings` reads `Network::crossings` and builds one resource per track and direction of the
  crossed piece (T-4875), loaded by the other piece's trains; a tram gives way to a train (T-3032). The moved outer
  tracks are tracks of the same piece, so trains on them wait at the crossing exactly as before the station. No change.
- It is drawn by `kept.rs` `crossings` / `inactive_crossings` as before (shown when lines use both tracks, T-5204).

## Changes
- **net/spread.rs `spread_clear`:** the crossing list and the per-push skip above. Its doc comment says crossing
  tracks are not neighbours (R72). No other function changes: every reader below gets the rule through it.
- **docs/track-rules.md:** row numbers are assigned (handoff): T-6186 R70, T-6205 R71, this task **R72**. New row in
  "Track placement, offsets and spread", after R59, with backticks around every file and symbol token so
  `checks/track-rules.mjs` resolves them:
  `| R72 | A track crossing a station's moved tracks on one level never stops the spread; they cross it flat, and only a crossing at the platforms is refused. | rule | `net/spread.rs` `spread_clear`; `net/stations.rs` `check_anchor` | `wasm/spread_tests.rs` `t6206_a_crossing_track_never_stops_a_spread` |`
- **Duplicate R65 -> R73.** R65 is used twice: line 89 (agreed way, T-6069/T-6135) keeps R65; line 153 (wrong-way
  40 km/h cap, T-6124) becomes **R73**, the next number free after R72. Its other mentions move with it, all comments
  or doc text: track-rules.md:26 (`R65` in the running-against-the-way summary); sim/src/track/params.rs:79;
  stubturn.rs:10, :40, :56, :348; wasm/wrongway_tests.rs:1, :31, :153, :172; wasm/crossover_tests.rs:1316. The
  agreed-way mentions stay R65 (ways.rs:295, wasm/oneway.rs:86, oneway_tests.rs:489, :537, app blueprintPick.ts:426,
  :448, :484, docs/ui-building.md:969, docs/ui-map.md:453). Notes and ARCHIVE keep their history.
- **docs/track-and-service.md** "Platforms take room", the `NoRoomToSpread` sentence: "a neighbouring track at the
  same level" gains "(a track crossing the moved track flat is not one: the moved track crosses it, R72; a crossing at
  the platforms refuses with `PlatformCrossing`)".
- **app/src/i18n/context.json** `issues.noRoomToSpread` note: "or other track in the way" becomes "or other track
  beside it in the way". English text unchanged.
- No wiki page states the spread room rule (grep of wiki/ for spread, apart, room).

## Readers, from a search
- **`spread_clear`** (the room test): spread.rs:616 `spread_clear_pushes` (called by world/ops.rs:437, held-plan
  pairs); spread.rs:1050 `spread_groups_raw`, reached from `compute_station_spread_with` (spread.rs:510, :516, :529),
  `refresh_stored_spread_s_with` (:564), `spread_of_with_nodes` (:896), `spread_of_members` (:961).
  `stored_subset_pushes` (:999) passes `clamp_room` and never reaches it; `spread_shifts_with_nodes` (:902, the fast
  hover) skips it by design.
- **Their callers** (all get the rule unchanged): world/ops.rs:275, :295, :311, :346, :403, :413, :437, :455, :1238;
  wasm/across.rs:101 (`pick_pushes`, the ghost); wasm/move_plan.rs:626; passing.rs:252 (read only; t6179's file,
  unchanged); spread.rs:1693, :1724, :1732 (pricing).
- **`Network::crossings`** (newly read here; owner derive.rs:225-246 and :432): bench.rs:248, :255; capacity.rs:852,
  :1994; net/costs.rs:91, :172, :204, :235, :287, :323, :368, :409; net/stations.rs:1094, :1157; net/validate.rs:16, :67;
  wasm/kept.rs:1346, :1390, :1412; wasm/crossovers.rs:319; and (from Neon's check) wasm/rebuild.rs:1202,
  wasm/service.rs:614, wasm/snapshot.rs:224, wasm/stations.rs:570, world/history.rs:1498. None changes.
- **Also reaching `spread_groups_raw`** (Neon's check): `edge_add_price` (spread.rs:1799, :1817) and
  `compute_station_spread_with` at spread.rs:1567 (pricing); they get the rule unchanged.
- **Is it current when read?** `apply_spread_updates` runs after the edit's derive (it takes the edit's `Derived`), and
  `crossings` is rebuilt in that same derive with the geometry and grid `spread_clear` already reads.

## Deletes
- None in code. The doc phrase "or cross a neighbouring track" stays for parallel neighbours; only its scope narrows.

## What the player will see
Near a track that crosses on the same level, a station's platforms can go as close to the crossing as the platforms
themselves allow. The curves that move the tracks apart run straight over the crossing, and the crossing stays where
it was, with trains waiting at it as before. A station whose platforms would sit on the crossing is still refused with
"Another track crosses here on the same level. Move the platform or put one of the tracks on another level." (existing
text). Parallel track beside a station still refuses with "No room to spread out tracks here." No new strings.
Changelog: one item (area track, `--fix`), e.g. "A station's tracks can spread over a track crossing on the same level;
only a crossing at the platforms stops the station."

## Edit time and derived state
- **Edit time ok.** One pass over `crossings` per `spread_clear` call (flat crossings are few; kept.rs reads them whole
  per change), filtered to the call's pushed pieces; no whole-world scan inside a loop over stops, pairs or lines; the
  per-push work only drops candidates. The held-plan pair loop (ops.rs:422-445) calls it per pair as today.
- **Derived state: none new.** The crossing list is built per call from the stored crossings.

## Tests and fixture
- **wasm/spread_tests.rs `t6206_a_crossing_track_never_stops_a_spread`** (new), her shape copied: `route(&mut a, 4)`
  (quad along y = 0, x 0 to 4,000) and a single at level 0 crossing it at a shallow angle (about 20 degrees; one
  `add_route` straight, as t5088 adds its neighbour) at x = 2,300. Must show:
  1. Island 4 (`place(.., TEMPLATE_ISLAND, 4, ..)`) at x = 2,000, platforms 1,900-2,100, its S over the crossing: placed
     (0), `moves` has the outer tracks moved 6 m with full-length S (`s160(6.0)`, as t3976's quad case), and the flat
     crossings of the quad piece are the same records before and after (count, `e1`/`e2`, kind Flat).
  2. On master, case 1 fails with `NoRoomToSpread`: run the new test once before the fix and quote its failure.
  3. Island 4 at x = 2,300 (crossing under the platforms): refused, kinds contain `PlatformCrossing`.
  4. Shallow crossing: the same as case 1 with the single at about 10 degrees, crossing so that the moved outer track
     comes within 3.9 m of it more than 56 m from the centre-line crossing (Neon's miss): placed. Run before the fix
     too; with the plain `bbox` (no band) this case must still refuse, which shows the band is what passes it.
  5. Undo case 1, add a parallel double centred at y = -17 m (nearer track 9 m from the quad's outer track, past
     `LANE_GAP_M`, so 3 m after the 6 m move), place again: still `NoRoomToSpread` (the exemption does not reach
     parallel neighbours).
- **Her save (optional, `#[ignore]`, same file):** `t6206_her_tondi_crossing` loads
  `artifacts/trainworld/scratch/t6206/fetched/trainsworld-helsinki-day-113.save` with `mend_tests::load_real`, finds the
  Flat crossing of a 4-track piece and a 1-track piece nearest Tondi (about 24.735 E, 59.414 N, `frame.to_lonlat`), and
  places Island 4 on the quad with its platform end 50 m from the crossing: placed. If the shape is not found in two
  runs, drop it and say so.
- **Stop rule:** all of `wasm/spread_tests.rs` and `wasm/template_tests.rs` pass as on master (they hold every current
  `NoRoomToSpread` case); a newly failing one is reported, not edited.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; the ignored test with `-- --ignored
  --nocapture`; `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" without `--full` (no route or capacity changes; old saves give the same spreads, since
  stored spreads are never re-checked). No figure diff needed. No game run.

## Production files (for --files)
- trainworld/sim/src/track/net/spread.rs#spread_clear
- trainworld/sim/src/track/wasm/spread_tests.rs#t6206_a_crossing_track_never_stops_a_spread#t6206_her_tondi_crossing
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
- trainworld/app/src/i18n/context.json
- trainworld/DECISIONS.md (the shallow-crossing lie, track area)
- R65 -> R73 renumber (comments and doc text only): trainworld/sim/src/track/params.rs#WRONG_WAY_V,
  trainworld/sim/src/track/stubturn.rs#stub_at#wrong_cost (module doc and the comments at :40, :56, :348),
  trainworld/sim/src/track/wasm/wrongway_tests.rs#*, trainworld/sim/src/track/wasm/crossover_tests.rs (the comment at
  :1316). None of these is in a running tree's list.
- **Overlap with running trees: none.** t6186 edits wasm/route.rs and wasm/crossings.rs (`tight_for`), neither read
  here. t6202 is app load bars (context.json is a different key; rebase only if it edits that file). t6179 edits
  passing.rs, which calls `compute_station_spread_full` read only; its signature doesn't change.

## Estimate and builder
- Similar finished work: T-6183 (+38/-4 lines, one rule in a refusal path, Neon) and T-6115 (+10/-8). This is about
  40 lines in one function (the band adds about 10), about 140 lines of tests, three doc lines, and the R73 renumber
  (about 13 comment lines).
- **About 60 minutes, Gemini Neon** (track work).

VERDICT: simplest
edit time ok
derived state: none
visible: stations can sit near a flat crossing, their curves running over it; platforms on a crossing still refused
gaps: none left; Neon's two (shallow-crossing box miss, row numbering) are folded in above, and the duplicate R65 becomes R73 here
