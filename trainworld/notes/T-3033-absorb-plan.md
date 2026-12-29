# T-3033 Dagestan exclaves: absorb rule plan (planning helper, 2026-12-09)

**Call made mid-build, 12-29 11:49 (orchestrator, answering t6033's question 1):** Yes, scratch/t6033/build for the copies and pictures. Leave the diagnosis files beside it as they are. Question: "Brief specifies scratch/t6033build but writable scratch is t6033 only and already contains diagnosis. May I use scratch/t6033/build for copies instead? I recommend this to keep prior work intact."

**Invariant.** No zone's outline holds a detached part of one of its units (not that unit's biggest part) under
`ENCLOSED_KM2` (25 km2) that lies wholly inside the land of one other row's units, holes filled; that part is in the surrounding row's zone.

**Simplest model.** One pure predicate in `osm_units`, `stray_parts(unit, host_shell)`: a unit's parts other than its biggest,
each under `ENCLOSED_KM2` and within `host_shell`. Both sides of a border call it on the same geoBoundaries unit (`gb_source`,
the one copy; `state_units` for Russia), so they agree by construction, the way `_needs_fill` pairs `build` and `held_land`.
Not in the unit layer (plan_sources/state.pkl): the owner's OSM relation still carries the pieces, and a state change moves
every country's plan. Not by `plan_edit`: the pieces are parts of units, not units. RUS.json and plan_edit.py stay as they are.

**Her words vs the hold.** Same pieces. On 11-30 the game named boy "Khasavyurt" and khy "Kizilyurt" (zone-names.json today);
RUS.json renames them Botlikh and Khasavyurt. So "Khasavyurt's exclaves inside Kizilyurt" = boy's pieces inside khy.

**Data (packs and geoBoundaries on disk, read-only).** boy holds 9 pieces inside khy, 0.17-2.5 km2, 8.9 km2 in all: Gumbetovsky 6,
Akhvakhsky 2, Tlyaratinsky 1, all from their OSM relations; geoBoundaries also draws them as unit parts (Gumbetovsky 7 parts,
Akhvakhsky 4, Tlyaratinsky 2), so khy's `enclaves()` cuts them out too. khy has 26 holes: boy's 9, plus Karabudakhkentsky (krb) 9,
Makhachkala (mak) 4, Derbent (urb) 4; krb also has an 18 km2 piece inside mak.

**Code (`pipeline/osm_units.py`).**
- `ENCLOSED_KM2 = 25.0` (the biggest Dagestan piece is 18 km2) and `stray_parts`, pure, beside `_needs_fill`.
- `build`, owner side, right after `held_land`: group `others` by row; host shell = the row's units united, holes filled. Drop every
  outline part (not the biggest) that meets a `stray_parts` result of one of the row's own units and lies within that host shell.
  Print `boy: 9 enclosed pieces, 8.9 km2, N people, left to khy (for its next build)`, people from `_people_many`.
- `enclaves`, host side: a hole piece that is a `stray_parts` result of another row's unit against this row's own units' shell
  stays in. It needs the row's units passed in. Print `khy: 9 enclosed pieces of other rows' units taken in (boy 9)`.
- Unchanged: `held_land` (the pieces sit below its 10% cut), `cut_packs` (build order covers it: the owner first, then the host;
  until the host is rebuilt the pieces are in no zone, as with held_land), and RUS.json and the kit.
- Readers: `tools/zonediff/build.py` (copies held_land's model; it should show these moves for her look);
  `checks/split_zones.py` (counts fewer pieces, no change). Docs: world-run.md "A planned city", Outline bullet. DECISIONS
  (World data and zones): "2026-12-09 (T-3033): a unit's detached part under 25 km2 inside another row's land is that row's
  (osm_units.stray_parts)".

**Smallest test, before any long run.**
1. `pipeline/test_osm_units_held.py`: a 1 km2 part inside the host comes back; the owner's biggest part does not, even when it is
   inside; a 30 km2 part does not; a part across the host's edge does not; `enclaves` keeps exactly what `build` drops.
2. One unit on real data: a scratch plan.json with one row `zgu` (only Gumbetovsky District, `50074027B65812733420621`, boy's
   extracts and that unit's bbox, `test_of: "boy"`). `osm_units.py zgu <scratch plan>` should print 6 enclosed pieces left to khy,
   with the outline down by those pieces. It writes only `data/work/zgu.*`; delete them after.

**World count (upper bound).** A scan of all 4,909 pack outlines: 267 zone pieces under 25 km2 lie wholly inside another zone,
in about 190 zones (207 under 5 km2; most per zone: krb 10, boy 9, wuh 7 into hgh). That count includes pieces that are a
whole unit's land, which the rule leaves alone. The scan script and its output are in the planning helper's scratchpad (absorb/scan.py, scan.json). As things
stand, every later rebuild would apply the rule. So until her look, gate it on `ENCLOSED_ISOS = {"RUS"}`, a single line that
is deleted when she says yes. That look is a zonediff page listing the pieces.

**Queue (`notes/rebuildq.json`), once the change lands.**
- `t3033-ru-plan`: the hold lifts; cmd unchanged.
- `t3033-ru-w1` (boy, jac), then `t3033-ru-w2` (khy, sai): the holds lift and the cmds stay as they are. boy drops its 9 pieces in w1
  and khy takes them in w2, so no publish goes between the two waves. Before lifting, check that t5657-ru has finished:
  its packs are stamped 12-09 04:21. That check covers the join.
- To clear khy's other 17 holes as well: add krb and urb to w1, add a wave with mak alone (it takes krb's piece and gives 4 pieces
  to khy), then khy. That rebuilds three more zones, so it waits for her word.
