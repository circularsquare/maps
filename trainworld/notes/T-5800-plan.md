# T-5800 plan: a line turning beside a through line (2026-12-08, read-only planning helper)

Brief: match live for "single track near S" at a short turnback; changed by Anita 12-08 ~10:20 and ~10:25 to: a line
turning on the through line's track gets a slight drop (about 25 an hour with a Terminal), a line turning on its own
stub or terminal track keeps the full rate ("normal full 30 if it has its own stuff"). Live findings kept below.
Diagnosis this rests on: artifacts/trainworld/review/t5800-diagnosis-2026-12-08.md. No advisor called.

## 1. Which commit live is

Live is **v0.4.7.2**, not v0.4.7.1: tag `v0.4.7.2` = `1270443ae` ("v0.4.7.2 hotfix ..."), published by `08e250c78`
("v0.4.7.2 published (1270443ae, app only, data 2026-11-25)", 12-05). Found from `git tag`, the publish commits on
changelog/v0.4.7.1.json and v0.4.7.2.json, and notes/T-5470-hotfix.md (in 08e250c78), which says the 0.4.7.2 branch
took 13 cherry-picks plus ports on the 0.4.7.1 branch with "No track rework". v0.4.7.1 was published from master at
`6692949a3` (11-26, the T-4367 app fix); 1270443ae descends from it and is not on master.
For this case the two are the same: capacity.rs differs between them only by T-4381's BRT lane cap (33 lines removed).
Live has no stubturn.rs and no throat.rs.

## 2. How live and master count the example

Example (the diagnosis): double track one way each, station Mid, line A turns at Mid, line B runs on past, both stop
at Mid, equal rates, defaults (turnaround 180 s, dwell 30 s, platform and terminus margins 60 s), stub W about 20 s.

### Live (1270443ae, capacity.rs build_sections / build_nodes / turn_at)

- No stub turns. A's run 0 ends at Mid on the eastbound track and run 1 starts at Mid on the westbound one: the turn
  is a switch between runs, with no track between.
- **A's turn**: one Terminus (kind 3, "Turning at Mid"), users A only: `pooled_turn_s(180, 60, turn_places)` =
  max(240, 240) / places. A through station on 2 tracks has 1 place without a Terminal, 2 with one.
  **A: 15 an hour without a Terminal, 30 with one.** B is not on it and is never limited by A's turn.
- **A holds no platform** at its end (T-3107). B's platforms at Mid: B alone, 30 + 60 = 90 s, 40 an hour.
- **Shared track**: A and B run the same eastbound track into Mid and the same westbound track out of it: one
  directed Section each way (kind 7, "Track shared with other lines"), each train 70 s + top speed / 0.6
  (`SECTION_BASE_S`, `SIGNAL_BRAKE`). Both lines together, by top speed over that stretch:

  | top speed | per train | both lines together | each line at equal rates |
  |---|---|---|---|
  | 80 km/h | 107 s | 33.6 an hour | 16.8 |
  | 100 km/h | 116 s | 31.0 | 15.5 |
  | 120 km/h | 126 s | 28.7 | 14.3 |
  | 160 km/h | 144 s | 25.0 | 12.5 |

  So in live, with a Terminal and the two lines at equal rates, the shared track (about 15 each) fills before the
  turn's 30. A reaches 30 only while B runs a few trains an hour. Without a Terminal the turn (15) and the shared
  track (about 15.5 at 100 km/h) are close; the turn names the limit at lower speeds.
- Single track: not involved (its margin was 240 s in live; T-4662 made it 120 on 11-28).

### Master (f8e2d1c8d)

- A's turn is a stub turn (stubturn.rs, arrival flavour): A arrives on the eastbound platform track, turns, runs back
  over W (eastbound track, platform to crossover X) the wrong way, crosses at X to the westbound track at X', joins it.
- **W**: used both ways, and B uses it one way, so `use_dirs` marks it THROUGH and `section_directed` (throat.rs:22)
  returns false: a SingleTrack section (kind 1, "Single track near Mid"). A's arrival, A's wrong-way return and B's
  pass each hold it 20 + 120 s: (2 x A + B) x 140 s = 3600 at **8.6 an hour each line**, with or without a Terminal
  (terminal_stub_rails only divides non-single sections).
- **Terminus at Mid** (kind 3): owner A 240 s / places; since T-5228, B's platform holds on the turn's arrival track
  (all through holds with a Terminal) join as non-owners, divided by places, and B is capped by it too:
  without a Terminal A 240 + B 90 = 330 s per pair, 10.9 an hour each (79% full at 8.6); with one 120 + 45 + 45,
  17.1 each.
- Also new against live: the crossover single (kind 0, A only, never binding) and a merge where A's return joins the
  westbound track at X' (kind 12, same seconds per train as live's shared section; it names the limit only where that
  stretch is tighter than the turn).

| Example, per line, equal rates | live | master now |
|---|---|---|
| no Terminal | 15 (Turning at Mid); shared track about 15.5 at 100 km/h | 8.6 (Single track near Mid) |
| Terminal | 30 turn; shared track about 15.5 each first | 8.6 (Single track near Mid) |

## 3. What changed between live and master for this case

- `beb07a53d` T-4662 (11-28): single track margin 240 -> 120 s.
- `e7f853db2` T-5049 (12-01): turns run over real turnback crossovers; `directed` gains the terminal-throat test.
- `3d8138253` (12-02): mid-corridor termini stop on the opposite platform.
- `0b5702944` T-5228 (12-02, from her Fulton playtest): through trains on a turn's platform track load the
  Terminus and are capped by it.
- `8a205c811` T-5415 Stage 1 (12-03): stub turns, throat.rs, and section 2.5's THROUGH bit, which makes a stub leg a
  through line shares single track even inside the throat. **This is what gives "Single track" and 8.6.**
- `bfa88f2c6` T-5424 (12-04): wrong-way running past 450 m costs `wrong_s`; long stubs single track.
- `5579a239e` / `27cf19ad1` E7, T-5525 (12-06): `terminal_stub_rails` (a Terminal's stub section pooled over its rails).
- `cbe2f11dc` T-5695 (12-08): run ends' turnarounds stored once (no change to the Terminus figure).

## 4. The rule

**Invariant: everything a turn takes at its station is in that station's Turning resource (kind 3), owned by the
turning lines only: standing at the platform (the pooled turnaround, as live), running back over its stub inside the
terminal throat, and, where it stands on a platform track another line runs through, one crossover move over that
line's track (`CROSS_TURN_S`, charged once per turn).** No section holds a short stub's wrong-way legs, and no other
line's trains load a turn.

Two changes, one landing:

1. **Stub legs leave sections** (capacity.rs `build_sections`, throat.rs). When collecting `occ`, skip an entry
   that runs a one-way track the wrong way (`!net.d_way_ok(p)`, which only a stub turn does, R31) on throat track
   (`throat::throat`, made `pub(crate)`, or one helper `throat::turn_holds(net, p)`). W then carries A's arrival
   and B, both its way: directed, joined into the shared approach section as in live. THROUGH, `use_dirs`'s
   `one_way` and the THROUGH test in `section_directed` go (`section_directed`'s first branch becomes
   `return throat(net, k)`). Stub legs past THROAT_MAX_M stay in, so long stubs stay single track (T-5424).
   After this, check whether anything still reaches `terminal_stub_rails` (only a two-way throat track used both
   ways would: an old way=3 stub); if no fixture does, delete it, since the Terminus alone now gives E7's 15/30.
2. **The turn pays for crossing, through trains stop loading it** (capacity.rs `build_nodes`, the T-5228 block at
   lines 825-830). Replace the `users.extend(...)` of through non-owners with: for each turn entry, before the T-4178
   halving, add `CROSS_TURN_S` to its occupancy when `here` (the through platform users at the node) has another
   line on a track the turn stands on: any of them with a Terminal, else the turn's arrival track (T-5228's existing
   selection, `any || t.5 == Some(x.1)`, reused as it is). Added after pooling, so a Terminal's second place does not
   halve it: one crossover move per turn. A partway reversal pays half each way, once per round trip. One new
   constant in params.rs: `CROSS_TURN_S = 25.0` (why: a turnback crossover is taken at about 30 km/h, 8.3 m/s; a
   150 m train plus a 60 m crossover clears the other track's fouling points in about 25 s).

Results, per line:

| Case | live | master now | proposed |
|---|---|---|---|
| Diagnosis example, no Terminal | 15 | 8.6 (single track) | **13.6** (Turning at Mid): 240 + 25 = 265 s |
| Diagnosis example, Terminal | 30 | 8.6 (single track) | **24.8** (Turning at Mid): 120 + 25 = 145 s |
| Turning on its own track: bay or pocket track at a through station (3 platform tracks, no Terminal, 2 places) | 30 | 30 | **30**, no charge |
| Own stub terminus (dead end), or no through line at all | 15 / 30 with Terminal | 15 / 30 | **15 / 30**, no charge |
| Two lines both turning at one station, no through line | each 7.5 / 15 | 7.5 / 15, plus stub section delay | **7.5 / 15**, no charge |

The through line B is never limited by A's turn (as live). The shared track numbers in section 2 apply unchanged:
at equal rates with a Terminal, the shared track (about 15 each at 100 km/h) still fills before 24.8, so the drop to
25 shows only where the through line runs light; without a Terminal 13.6 is usually what names the limit.

Other cases that change, all toward live or to the new rule:
- Termini and partway reversals with no through line: the stub's leg leaves its section. One line alone has no delay
  there and the section never bound (E7), so figures are equal; the map loses that section's dot. Two lines turning over
  one stub lose its shared-track delay (live had none).
- T-5228's Fulton case (through line at a station with a Terminal where lines turn): through trains no longer load the
  turn (live had none); the turning lines pay 25 s per turn instead. The through line gets its old live limit back.
- Kept as they are, though live differs: stubs longer than 450 m stay single track (T-5424, and live had no stubs);
  the crossover single and the merge at X' stay (real track live never had); single track margin 120 s (T-4662).
- A turn past 450 m beside a through line pays both its single track and the 25 s. Rare; left.

Exact parity with live is no longer the goal. The rule keeps live's turn count and adds one charge.

## 5. Readers of what changes

Sections without short stub legs (who reads sections, their kind and edges):
- capacity.rs:249 `each_limit_at` (`single`), :338 `fill`, :172 `wire_kind`, :670 `key_pieces`, :2150 compact
- capacity/places.rs:60 `Tag::Section` -> `key_pieces` (incremental index)
- spacing.rs:230 kinds Section/SingleTrack; spacing.rs:307 `wire_kind(r) == 12`
- world/settle.rs:306, :323 `wire_kind(r) != 12`; :1025 `own_over` reads SingleTrack
- wasm/service.rs:417, :427, :430, :461 `track_edges`, :490, :537, :567, :667 SingleTrack edges, :796 rows
- wasm/crowding.rs:63
- throat.rs `section_directed` / `use_dirs`: capacity.rs:541, :558; stubturn_tests.rs:207-218, :246-250, :275-292
- app: game/capacityKinds.ts (kind -> words), map/capacityMarkers.ts:70, ui/TroubleList.tsx:108, :121,
  ui/inspector/LineInspector.tsx:136; workers/protocolState.ts:515 comment (lists 8 as made: stale)

Turning resource (owners only, new occupancy):
- capacity.rs:280 `turn_limits` (owners only already), `each_limit`, `fill`, `bottlenecks`, `holds_with`,
  `solve_one` (Terminus is one stream), `Capacity::trains` (the station's trains an hour drops B)
- capacity.rs:720 `turn_at` (keeps `arrive`: the arrival track is still read), :750, :795; service.rs:336
  `turn_places` (unchanged)
- tests: capacity/tests.rs:96 `a_short_turn_at_a_through_station_shares_its_arrival_platform_and_crosses_nothing`,
  :688 `a_terminal_at_a_through_station_doubles_its_turns` (rewrite to the new rule), :290-370 E7 tests,
  hours_tests `corridor` figures (T-5228 moved them: round trip 901 -> 990 s, tph 7.99 -> 7.27), stubturn_tests test 12
  and `t5415_use_dirs_through`.

## 6. Checks

**Scene test** (docs/test-scenes.md `double_line()`: West and East with Terminals, Mid 60 m with none, line L: West,
Mid, East). Add line T: West, Mid. Premise first: `net.stub_moves()` has a turn at Mid's node that T's run uses (a
wrong-way entry in T's run 1, or run 0 for the far flavour) and L's run uses that leg's derived edge its own way.
Claims:
- no resource with wire_kind 1 has T among its users near Mid;
- the Terminus at Mid has T as its only user, occupancy `pooled_turn_s(180, 60, 1) + CROSS_TURN_S` (265 s), and T's
  limit there is 3600 / 265 (13.6); L's limit is not set by it;
- with a Terminal bought at Mid: 120 + 25, 24.8;
- with L deleted (no through line): 240, 15.
The own-track case: extend `t5228_third_track_bay_turnback_at_through_station` (crossover_tests.rs) with one capacity
assert: lines turning on the bay pay no `CROSS_TURN_S`. Plus `same_as_global` with the through line added and
removed (the charge depends on another line's platform use at the node; platforms and turns are rebuilt per node
together, as T-5228 relied on).

**Trip figures against live** (her ask: judged against live, not master):
- Saves: live-era saves that both builds load (level 41 or lower, not the -converted copies), in
  artifacts/trainworld/perfbench/saves: `asianita-day568.save`, `asianita-xuzhou.save`, `ref-vienna.save`,
  `ref-amsterdam.save`, `ref-na383.save`, `belgrade-df9whrkk-r1.save`. Master mends their turns on load (lays the
  crossovers), which is what a live player's save meets. The real NYC save is a control only: T-5228's note found no
  line end there at a node another line touches, so this rule should not move it.
- First, on the candidate tree, list the saves' Terminus resources that pay `CROSS_TURN_S` (a throwaway probe):
  only saves with at least one are worth the live run.
- Then three builds on each chosen save: live (`agent-tree.mjs new t5800-live 1270443ae`, its WASM), master, and
  the candidate. Compare total rail trips and per-line riders and trains an hour. Pass: the lines turning beside a
  through line move from master's figure to within a few percent of live's (they now run 13.6 or 24.8 where live
  allowed 15 or 30, so slightly under live is expected, and that gap is the 25 s); the through lines and every other
  line read the same as master (this change is local). Live against master differs on many other lines from three
  weeks of other landings; that part is not this task's.
- Cost: one tree and one WASM build at 1270443ae (about 10-15 min), three loads per save at about 3-5 min each on
  the Asia saves; with two saves, about 40-50 min of orchestrator time, under the core hold. Remove the tree after.

## 7. Files, minutes, what stays guessed

Production files: sim/src/track/capacity.rs (net about -10 lines: the T-5228 extend goes, the charge and the occ filter
come in; it is over the line gate, so net 0 or less), sim/src/track/throat.rs (THROUGH and `one_way` go, about -8),
sim/src/track/params.rs (`CROSS_TURN_S`), tests named in section 5 plus the scene test, app/src/workers/protocolState.ts
comment. Docs: docs/track-and-service.md lines 1221-1224 (T-5228's "through trains share the places" becomes the
crossing charge), wiki/line-capacity.md "Turning" (its last four sentences; draft below), DECISIONS.md (amend the
12-02 T-5228 line; add her 12-08 call), docs/track-rules.md E7 row (code pointer to the Terminus and the leg filter).

Wiki draft for those sentences: "A train that turns on a platform track another line runs through crosses that line's
track to head back, which takes 25 seconds more each turn, so a terminal there turns about 25 trains an hour. Turning
on a track of its own, like a bay platform or a stub, costs nothing extra."

Player string, proposed (for text review, not an ask): capacityKinds.terminusCause, train:
"Each train turning here holds a platform for its turnaround and a minute more." -> "Each train turning here holds a
platform for its turnaround and a minute more, and 25 seconds more where it crosses another line's track." (tram: the
same with tram and stop). If she prefers the hover as it is, nothing else needs it.

Changelog: one item (the 25 s charge is new against live): "a line turning back on a platform track another line runs
through takes 25 seconds longer to turn; a line turning on its own track is unchanged", `--note "supersedes unreleased
T-5415 single-track stub"`. The single-track label and 8.6 were never released.

Minutes: one "Trip figures, sim" agent (median 45 min, agent_tokens stats, n=134); with two changes, the test rewrites
and docs, about 60-70 min. One landing: change 1 alone would show 10.9 (T-5228) under the right label, change 2 alone
would leave the single track.

Left guessed after landing: `CROSS_TURN_S` = 25 s is from crossover physics and her target, not calibrated; the charge
is fixed per turn whatever the through line's rate (the real conflict grows with its frequency; a rate-scaled version
would put B back on the turn, T-5228's model); the merge label at X' for fast lines; long stubs beside a through line
pay single track and the charge.

## Summary

Live is v0.4.7.2 (1270443ae), same track code as v0.4.7.1. Live counted the example's turn alone: A 15 an hour
without a Terminal, 30 with one, B never limited by it; the shared track into and out of the station took about
25-34 trains an hour for both lines together (31 at 100 km/h, so about 15.5 each at equal rates). Master gives both
lines 8.6 an hour as "Single track near Mid" (T-5415's THROUGH bit).
Rule: everything a turn takes at its station is in its Turning resource, owned by the turning lines only. Short stub
legs leave sections (THROUGH deleted), through trains stop loading the turn (T-5228's extend replaced), and a turn
standing on another line's platform track pays one crossover move, CROSS_TURN_S = 25 s.
Proposed: example 13.6 (no Terminal) and 24.8 (Terminal), labelled "Turning at Mid"; own bay or stub track 30 with
room for two (15 plain dead end); no through line 15 / 30, as live.
Files: capacity.rs, throat.rs, params.rs, tests, track-and-service.md, wiki line-capacity, DECISIONS, track-rules E7.
About 60-70 min of one agent, one landing; live figure check about 40-50 min for the orchestrator.

Ask Anita: a line turning on the through line's platform track takes 25 seconds more per turn: 24.8 an hour with a Terminal (live 30) and 13.6 without one (live 15). Is 25 seconds right, or would you like the plain station to stay at 15 and only the Terminal drop?

## 8. How much complexity (her 12-08 ~10:30: "if its a lot, feel free to push back")

The crossing charge is small. It reuses the platform-track match T-5228 already does at the node (`any || t.5 == Some(x.1)`),
in the one place a turn's occupancy is set (`build_nodes`), and it replaces T-5228's `users.extend` there; nothing new is
stored and no other file reads it. Most of the work is the part every option except label-only needs: taking stub legs out
of sections. Options, cheapest first:

| Option | What she gets | capacity.rs + throat.rs + params.rs, net lines | Minutes of one agent |
|---|---|---|---|
| A. Label only (diagnosis fallback) | "Turning at Mid" instead of "Single track", still 8.6 an hour, "build a second track" maths unchanged | about +6 (a node on the section, kind 3 for a stub leg's single track) | about 20 |
| B. Live's count | Turning, 15 / 30, B not limited by the turn | about -15 (leg filter +2; THROUGH and one_way -8; T-5228 extend and its comments -6; TermUse's track field stays) | about 45-55 |
| C. B plus the 25 s crossing charge (recommended) | Turning, 13.6 / 24.8 beside a through line, 15 / 30 on its own track | about -11 (B, plus one constant and about 4 lines) | about 55-65 |

C over B adds one constant, about 4 lines, one test assert, one wiki sentence, and (optional) the hover string, which
then needs the 12+ translations at publish. Without the hover change, C costs about 5-10 min more than B.
A is a second rule beside the real one (a single-track section that says Turning), so it adds a branch to `wire_kind`
and leaves the 8.6; I would not pick it.
