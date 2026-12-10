# T-6019 plan: exact lines break instead of changing what the player set

Read-only round (Opus, 2026-12-09), written against master c28f115ad, on top of T-6017's end state as
notes/T-6017-plan.md describes it (t6017 is building). Audit rows 1, 3 and 4 of
artifacts/trainworld/review/track-consistency-audit-2026-12-09.md. Her 12-09 words: "in exact mode always stay fixed";
"in nonexact mode whatever"; other lines "can switch". Rules enforced: track-rules.md R22 (a pinned stop is never
redirected) and precedence 1 (the player's act). Paths are under `trainworld/sim/src/track/`. Nothing here was run.

## Simplest model and invariant
- **Invariant:** on an exact line, a stop edit hands `commit_line_in` runs that differ from the stored runs only at
  the stop the act names (and its end twin). `commit_line_in` routes them as given: any cycle on existing track,
  whatever it costs, else a crossover offer, else a refusal with its reason. Nothing between the click and the commit
  relaxes a set stop, and no filter refuses a cycle that keeps them. (E21's departing copy stays the one exception;
  it is T-5988's.)
- **The one place already exists:** `commit_line_in` is the single commit path for every rail stop edit, and its Add
  arm already ends in "offer crossovers, else refuse". The three audit rows are detours around it, each taken when
  the strict attempt fails:
  - row 1, `other_end_follows`: turns the far end Auto so the router moves it (after T-6017, `settle_auto` re-pins it
    there, so the move is permanent);
  - row 3, the one-way extension candidates (`ow0`, `ow1` in `plan_click`): drop the old end's stop in one direction;
  - row 4, the `fits` filter in `route_on_track_in`: throws away a cycle that keeps every set stop because it reverses
    partway more often, so a click the track can honour goes to the crossover planner or is refused.
  Deleting the three leaves one path, and no new code.
- **Why nothing simpler:**
  - A guard in `commit_line_in` that compares set stops before and after would be a second copy of the rule, and has
    to know which stop the act named. Deleting the detours is less code.
  - `fits` kept for non-exact lines (`d.exact ||` in the filter) is one more branch, and her 12-09 answer to the audit's
    question 4.1 ("yup! def.") removes it there too (T-6021). So `fits` goes whole here.
  - A click that can't be honoured is refused, not committed broken: that is the audit's section 3 paragraph she
    approved for T-6020 ("a click that can't be honoured is refused with its reason; an edit elsewhere ... the line
    shows as broken"). Committing broken would also need a default slot for a click nothing prices. The "line shows
    broken" half of the Goal is edits elsewhere, which T-6017 already gives exact lines.

## Depends on T-6017
- **Every exact stop is Pinned with side and platform** once the line runs (`settle_auto` fills blanks only, T-6017).
  Without it a station-click stop on an exact line is blank and floats, and "what the player set" has no stored value
  to keep. The new tests assert stored fields, so they need T-6017's pins.
- **Row 1 gets worse after T-6017:** the Auto far end is re-pinned wherever the router put it.
- **Text overlap:** T-6017 deletes the B5 comment in `route_on_track_in`, the line above `fits`, and adds Guard 1 to
  exact_tests.rs. Build after t6017 lands.
- E21's departing copy, pinned at its first run by T-6017, is what keeps `t5971_...` case 1 true here.

## Order with other open plans
- **Land before T-5916.** Its plan (notes/T-5916-plan.md) keeps `fits` as an `OnTrack::Reverses` arm (its step 1.4)
  and rewrites `other_end_follows` (its step 2.4). After T-6019 both steps go, and its "must hold" list takes the
  rewritten `t5971_...`. If T-5916 lands first, this plan deletes the `Reverses` arm instead of `fits`.
- **T-6021** (normal-line reversal caps): its plan should not list `fits`; this landing deletes it. Its other copies
  (E10, E20, `choose_runs`' `base_no_rev`, `route_search` turn offers) stay with it.
- T-6013 and T-6022 also edit `plan_click`; whichever lands second re-greps.

## Changes
- **wasm/platforms.rs**
  - `plan_click` step 2(a): the `other_end_follows` call goes; it returns the moved runs (`pin_with_twin`) as it does
    for non-exact lines.
  - `other_end_follows`: deleted, with its doc.
  - `plan_click` end extensions: each end pushes only its keep-both candidate (`kb`); `ow0`/`ow1` go. `end_exts`
    becomes a plain list of runs that joins `all` through `not_closed`, so the per-end `choose_runs` pre-check goes
    and `kb` is priced once with the rest. Its comment says the old end keeps its stops both ways.
  - `route_on_track_in`: `moved`, `now` and `fits` go; the routing chain takes its first cycle as before, without the
    filter. `old` stays (the `split` test reads it). Its doc loses the "only moves platforms ... never reverse
    partway" sentences.
- **wasm/exact_tests.rs**
  - Helper `others_kept(before, after, station)`: every stop of `before` at another station is in `after`, same run
    and order, with the same node, serves, side, platform and pin. The invariant check, used by the two new tests.
  - **New, row 1:** an exact line on a double with no crossovers, running on one track and turning back at its stops
    (`straight_on(api_no_auto(), 2, ...)` with West, Mid, East). A click on East's platform on the other track is
    either refused (nonzero code, runs unchanged) or leaves a crossover offer; `others_kept` holds for West in both
    runs. If an offer is pending, accepting it leaves West unchanged, East on the clicked platform, the line running.
  - **New, row 4:** an exact line where a mid stop's other platform is reached on existing track only by reversing
    partway. The click returns 0, the line runs, the stop has the clicked side and platform, `others_kept` holds, and
    `runs_partway_reversals` is above the count before the click. Shape is the builder's from docs/test-scenes.md.
  - Both new tests are written and run first on unchanged code: row 1 must fail on West moving, row 4 on the refusal
    or offer. That is their premise.
  - **`t5971_platform_click_past_end_keeps_old_end_both_ways`**: case 1 unchanged. Case 2 (OnePlat, one platform)
    asserts OnePlat keeps a stop in both runs, run 0's with its side and platform, whether the click is refused, offers
    crossovers, or puts Far in one run. Its doc's "one-way terminus fallback" sentence goes.
- **docs/track-rules.md:** R22's Check column adds the two new tests. No new row: none of the three had one.
- **docs/track-and-service.md** "Exact stops": one sentence after the E21 one: on an exact line a click never moves
  or drops another stop; where the track can't keep them all it offers crossovers or is refused.
- **notes/T-6019.md:** results; one line that notes/T-5970-design.md's "both ways unless that can't run" is reversed.
- **Changelog:** one raw item (lines, fix): platform clicks on exact lines no longer move or drop the line's other
  stops.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `other_end_follows` (goes) | wasm/platforms.rs:1119 | platforms.rs:884 (`plan_click` step 2a, exact only) |
| `route_on_track` | platforms.rs:464 | :662 `plan_removal_ops` (stays); :1128, :1133 (go with `other_end_follows`) |
| `route_on_track_in` result (`fits` goes) | platforms.rs:431 | :465 `route_on_track`; :471 `route_existing_in` -> :476 `route_existing`, :564 `choose_runs` pass 1; `route_existing` -> :744 `commit_line_in` Add, route_search.rs:265 `close_offer`, :324 `turn_offers` |
| `choose_runs` (prices `kb`) | platforms.rs:539 | lines.rs:1080, :1087 (`best_runs`); platforms.rs:962, :1099 (pre-check, goes), :1106, :1161 |
| `runs_partway_reversals` | net/validate.rs:696 | platforms.rs:437, :454 (go); stay: runs.rs:772-773 (E20), platforms.rs:556, :567, :594, :616 (`base_no_rev`), exact_tests.rs:2363, :2418, tracksel_tests.rs:61, :87 |
| End-extension candidates | platforms.rs:1056-1107 (`plan_click`) | click: app/src/workers/clockEdits.ts:458 -> `platform_stop` :270; hover: :191 -> `can_platform_stop` :787 (a dry run, so R36 holds); runs_tests.rs:117 |
| `free_passed_ends` (E21, unchanged) | runs.rs:214 | platforms.rs:494 `settle_edit`, from :563, :589, :610, :695, lines.rs:1111 |
| `t5971_...` | exact_tests.rs:2317 | case 2 :2369-2422; T-5916 plan section 9 "must hold" |
| Refusal shown | net.rs:988 `Issue::LinePath` | app/src/game/issues.ts:59 -> en.json:1240 |

## Deletes
- wasm/platforms.rs: `other_end_follows` and its doc; its call in `plan_click` step 2(a); `ow0`, `ow1` and the
  per-end `choose_runs` pre-check in `plan_click`'s end extensions; `moved`, `now`, `fits` in `route_on_track_in` and
  the doc sentences about platform-only edits.
- exact_tests.rs: case 2's one-way fallback asserts (OnePlat dropped from run 1).

## What the player will see
On an exact stops line, three clicks change. Clicking another platform at one end, where the track can't reach both
it and the platform set at the other end: today the other end quietly moves to a platform that works; now the game
offers the crossovers that make both work, or refuses with "No track joins these stations in this order.", and the
other end stays. Clicking a platform past the end, where the old end can't be served both ways: today the old end
silently loses its stop in one direction; now it keeps both, or the click is offered crossovers or refused. Clicking
another platform at a stop that existing track reaches only by reversing partway: today the game asks for crossovers;
now the click is taken and the line reverses there, as it would after any edit. On normal lines a platform click may
also reverse partway when that is quickest (her answer for T-6021). Nothing here leaves a line broken; a line that
can't run shows as it does now: "Broken" in the lines list and "No route between these stops" in its panel. No new
player text. One changelog item. It changes what a click does to a line, so the orchestrator files an ack; her
answers cover it.

## Edit time
Only less work. An exact end click that fails on existing track loses up to two `route_on_track` calls; each end
extension loses one `choose_runs` pre-check, and the click and its hover price `kb` once. A platform-only edit loses
the reversal count of the old line and of each result. No new scan, no skipped cache, no whole-save work.
`edit_scans_real_nyc`'s counts can only drop.

## Derived state
None. Nothing new is stored; fewer writers touch stored pins.

## Production files
wasm/platforms.rs, wasm/exact_tests.rs, docs/track-rules.md, docs/track-and-service.md, notes/T-6019.md,
changelog/next.json (through `tools/changelog.py add`).

## Done command, stop rules, fixtures
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test exact_tests` while working; the two premise runs
  first. If a shape doesn't reproduce its premise in 2 tries, stop and report the shape needed.
- `agent_cargo.py test --full` once at the end (a click may now be taken, offered or refused differently).
  - A failing test asserting an exact line's far end moved or turned Auto after a platform click encodes row 1:
    rewrite it to the far end kept and the click offered or refused, reason in notes/T-6019.md.
  - A failing test asserting a platform-only edit on a non-exact line adds no partway reversal encodes the cap her
    4.1 answer removed: rewrite it to the quickest cycle, reason in notes/T-6019.md.
  - Any other failure: stop and report its first failing assert.
- `agent_cargo.py test edit_scans_real_nyc -- --nocapture`: quote "stop hover" and "stop click". Any count above
  master's recorded figure in scan_tests.rs's comment: stop and report.
- `node trainworld/checks/track-rules.mjs --enforce`; `node trainworld/checks/gates.mjs --change fix`.
- **Fixtures:** wasm/tests/scenes.rs:418 `straight_on` with tests/util.rs:28 `api_no_auto` (row 1); scenes.rs:111
  `double_line` with util.rs:64 `draw_xo` for a crossover where row 4 needs one; exact_tests.rs:2317's setups.
- **Budget:** "Trip figures, sim" with `--full`. No WASM build, typecheck or game run. Load and track-edit rerouting
  don't call `route_on_track_in`, so the NYC figure diff at landing should show no change and can be skipped.

## Estimate and builder
- Similar landings, launch to landing: t6018 35 min (+35/-4); t5971b 38 min (+164/-125, the code row 3 removes);
  t5978c 40 min (+114/-52).
- This task: about -60 production lines, +90 test lines, two doc sentences, two suite runs and the NYC scan test:
  **about 55 min**, one landing. Builder: Gemini Neon, Opus review at Code written.

VERDICT: simplest
