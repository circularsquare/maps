# T-7206 plan: a BRT station cannot be a train line's stop

**Call made mid-build, 12-20 01:17 (orchestrator, to t7206):** Code-written review passed (artifacts/trainworld/review/t7206-review.md; fix any small point it raises). Rebase onto master (agent-tree.mjs rebase t7206), run your full tests (agent_cargo.py test --full) and typecheck, then report. A failing test: fix your code; ask before changing an expected result, loosening a check or changing a rule.

Written 12-20 against master caf532e3c (T-7191 landed). Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run.

**Goals:** none made less true. The new refusal is a line stop edit, which neither Track 4 (drawing track) nor Track 9 (placing a station) covers. A save that already has such a stop never blocks other edits: `apply_checked_core` (world/history.rs) drops problems that were there before the edit (`same_issue`).
**Differs from her words:** no. One note for the orchestrator: track-rules' opening paragraph says "a stop click is refused only for one-way track the wrong way". That was already untrue for ports (T-3911) and tram track (R26). A stop where no track can ever reach is the only sane reading of Track goal 3 ("Trains run only on the track you can see"), so the plan adds no clause (her 12-16).

## What happens today
- `add_stop_with` → `port_clash` (ports only) → `best_runs`, which lets a BRT station through (`is_port` only), finds no slot → `refuse_no_insert` → `finish_stop_click(NoRoute)` commits the line unrouted with the BRT stop. The line shows broken.
- `TrackWorld::check` (world/reroute.rs) refuses only ports. So a new line, `set_stops`, `one_way_stop`, `add_exact_stop_after` and the tier-10 markers all take a BRT station.

## Simplest model and invariant
- **Invariant: a train or tram line never gains a stop at a station with no track.** One predicate decides "no track": `Network::trackless(s)` (net/store.rs), true for a port (berth) or a BRT station (road). It reads the station's stored kind, so nothing is derived or repaired.
- Every place that now asks `is_port` about a rail line's stop asks `trackless` instead, through one helper. Refusals use one issue, `Issue::NoTrackStop { line, node }`, which replaces `PortStop`.
- **The text is the only thing that tells the two kinds apart.** `issue_kind` (wasm.rs) already gets `&Network`. It names the issue `PortStop` for a port and `BrtStop` for a BRT station, so the app keeps one text table entry per kind. The existing port kind string and its tests stay as they are.
- **Why nothing simpler works:**
  - Adding `|| is_brt_station` at the 8 sites grows each check by a branch, and the next trackless kind would miss them all again.
  - A second issue variant `BrtStop` would need a second arm in every issue match (copy.rs, history.rs, platforms.rs). The one-variant version moves the kind split into `issue_kind`, the one place that formats issues for the app.
  - Relying on the `check` backstop alone would leave `best_runs` routing toward a station it can't reach, and the markers would not show the station as refused.
- **Track rules: 0 rows added, 0 removed.** This is a bug fix, and the port rule lives in `docs/track-and-service.md` (Part C: bug fixes leave the page alone). Tests go in `wasm/bus_tests.rs`, which `checks/track-rules.mjs` treats as a buses module (UNKEYED), so no row has to name them.

## Changes
- **net.rs `Issue`:** `PortStop { line }` becomes `NoTrackStop { line, node }`. Its doc comment says "a port or BRT station among a train or tram line's stops".
- **wasm.rs `issue_kind`:** one arm. `NoTrackStop` gives `"BrtStop"` when `net.is_brt_station(node)`, otherwise `"PortStop"`.
- **wasm/lines.rs**
  - `port_clash` becomes `no_track_stop(&self, d, stops) -> Option<u32>`, `pub(super)`. It returns the first stop where `trackless` is true, on a line with no bus and no ferry.
  - `set_stops`, `add_stop_with`: refuse `NoTrackStop { line: id, node }` from `no_track_stop`.
  - `one_way_stop`: its `is_port` block goes through `no_track_stop(&d, &[station])`.
  - `tier_head`: `no_track_stop(..).is_some()` gives tier 10.
  - `best_runs`: `is_port(station)` becomes `trackless(station)`.
  - Doc comments: on `stop_tiers`, "10 a ferry port" becomes "10 a port or BRT station". On `add_stop` and `one_way_stop`, `PortStop` becomes `NoTrackStop`.
- **wasm/platforms.rs**
  - `add_exact_stop_after`: its `is_port` block uses `no_track_stop(&d, &[station])`.
  - `plan_click`: `is_port` becomes `trackless`.
  - `platform_sides`, `platform_sides_for`: drop the redundant `net.is_port(s) ||`, since `trackless` already covers ports.
  - `finish_stop_click`: the kept-refusal match names `NoTrackStop`. Its doc says "port or BRT".
- **world/reroute.rs `check`:** the T-3911 test looks for the first `trackless` stop and pushes `NoTrackStop { line: l, node }`. The comment says port or BRT station.
- **world/history.rs `recheck_issues`, wasm/copy.rs `named`:** the arm is renamed (`NoTrackStop { line, .. }`) and still names the line only.
- **app/src/game/issues.ts `TEXT`:** add `BrtStop: () => t("issues.brtStop")`.
- **app/src/map/stopMarkers.ts:** the "port" tier is renamed "noTrack" (`StopTier` and its doc comment, `NO_CLICK_TIERS`, `TIER_NAMES` and the tier list in its doc comment, the `RANK` key; the doc on the can't-add check, "ferry port", says port or BRT station). One small helper picks the text from the world node: `issues.brtStop` when `brtStation` is set, else `issues.portStop`. `words` (hover) and `activate` (click) both call it, in place of the two copies of the port text.
- **app/src/i18n/messages/en.json:** new key `issues.brtStop`. **context.json:** a note for the new key, and the `issues.portStop` note keeps saying ferry ports. Other languages come through the normal l10n pass (docs/localization.md "Translating"), never by hand.
- **docs/track-and-service.md**, the paragraph with `PortStop`: a train or tram line takes no station without track as a stop, a ferry port or a BRT station (`NoTrackStop`, with both texts). It also corrects "any edit of such a line is refused" to what the code does: an edit is refused only when it adds such a stop, and `set_stops` refuses while the stop stays.
- **Changelog:** one `--fix` item, area lines: "A train or tram line can no longer stop at a BRT station."

## Deletes
- `Issue::PortStop` (replaced by `NoTrackStop`).
- `TrackApi::port_clash` (replaced by `no_track_stop`).
- The `net.is_port(s) ||` in `platform_sides` and `platform_sides_for`.
- The second copy of the port refusal text in stopMarkers.ts `activate`.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `Issue::PortStop` | net.rs:967 (def); wasm/lines.rs:117, :442, :1225; wasm/platforms.rs:475, :1106; world/reroute.rs:453; world/history.rs:508; wasm/copy.rs:97; kind string: wasm/ferry_tests.rs:354, :375; app/src/game/issues.ts:100 | net.rs `Issue` |
| `port_clash` | wasm/lines.rs:116, :813, :1224, :1468 (def) | wasm/lines.rs |
| `is_port` on a rail stop | wasm/lines.rs:441, :1153, :1469; wasm/platforms.rs:52, :83, :474, :1417; world/reroute.rs:452 | `Network::trackless` after |
| `is_port` left as is (ferry's) | ferry.rs:201; wasm/ferry.rs:36-49, :143; wasm/buildings.rs:504 | ferry |
| `trackless` | net/store.rs:704 (def); legacy.rs:313; net/costs.rs:145; net/spread/upgrade.rs:20; net/stations.rs:404; perdir.rs:99, :167, :204; wasm/move_plan.rs:202, :239; wasm/platforms.rs:52, :83; wasm/rebuild.rs:327, :336, :1062 | net/store.rs |
| `issues.portStop` | app/src/game/issues.ts:100; app/src/map/stopMarkers.ts:1191, :1332; app/src/i18n/context.json:1268 | en.json |
| tier "port" | app/src/map/stopMarkers.ts:63-64 (`StopTier`), :94 (`NO_CLICK_TIERS`), :109 (`TIER_NAMES`), :113 (doc), :189 (`RANK`), :1029 (doc), :1191, :1331-1332 | stopMarkers.ts |

## What the player will see
While a train or tram line's stops are being edited, a BRT station's marker shows as unreachable, the same way a ferry port's does. Its hover says "BRT stations are for BRT lines.", and a click shows that reason and changes nothing. Starting a new train line at a BRT station, the line panel's stop list and exact stops are refused with the same text. A line that already stops at a BRT station (made before this fix) loads as it is. Taking that stop off works. Editing the panel's stop list while the stop stays is refused with the reason, as for a port. Other edits and track work are unaffected.

New player text (for review): `issues.brtStop`, new: "BRT stations are for BRT lines." This mirrors the existing "Ferry ports are for ferry lines.", which is reused unchanged.

## Not asked for
- When a save loads, should a train line's stop at a BRT station be dropped automatically, so the line runs again? I'd leave it: a line the player set up shouldn't change without them, and taking the stop off is one click.
- Should BRT stations and ports get no marker at all while a rail line is edited, instead of a refused one? That's less clutter, but the player then gets no reason when they wonder why they can't click it.

## Edit time and derived state
- **Edit time ok.** `trackless` is two lookups. `tier_head` already runs a check per station, and only the predicate changes. `check` scans a touched line's stops, as it already does. No new scans, caches or whole-save work.
- **Derived state: none.** The station's kind (berth or road) is stored, and `trackless` reads it.

## Production files
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/wasm.rs#issue_kind
- trainworld/sim/src/track/wasm/lines.rs#set_stops#one_way_stop#add_stop#stop_tiers#tier_head#best_runs#add_stop_with#port_clash
- trainworld/sim/src/track/wasm/platforms.rs#platform_sides#platform_sides_for#add_exact_stop_after#plan_click#finish_stop_click
- trainworld/sim/src/track/world/reroute.rs#check
- trainworld/sim/src/track/world/history.rs#recheck_issues
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/bus_tests.rs#a_train_line_refuses_a_brt_station_as_a_stop#a_saved_train_line_with_a_brt_stop_loads_and_can_drop_it
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/map/stopMarkers.ts#StopTier#NO_CLICK_TIERS#TIER_NAMES#RANK#words#activate
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/track-and-service.md

## Tests, done command, fixture
- **Fixture:** wasm/bus_tests.rs. Use `rail()` for a built train line, plus a bus line road and `add_brt_station`, as `a_brt_station_serves_brt_lines_only` does.
- **`a_train_line_refuses_a_brt_station_as_a_stop`** must show that each of these is refused with kind `BrtStop` and leaves the line's stops unchanged: a new line at the BRT station (`set_line_with_trains`), `add_stop`, `one_way_stop`, `set_stops`, `add_exact_stop_after`. It must also show that `stop_tiers` gives the BRT station tier 10.
- **`a_saved_train_line_with_a_brt_stop_loads_and_can_drop_it`**, shaped like ferry_tests.rs `a_saved_train_line_with_a_port_stop_loads_as_it_was`: a line set raw with the BRT stop round-trips through a save unchanged. `set_stops` keeping the stop is refused `BrtStop`, and `set_stops` without it applies.
- **Stop rule:** if ferry_tests.rs `a_train_line_refuses_a_ferry_port_as_a_stop` or `a_saved_train_line_with_a_port_stop_loads_as_it_was` changes result, stop and report (CLAUDE.md "A failing test").
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/i18n.mjs`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one `node trainworld/checks/play.mjs` probe: hover a BRT station while a rail line's stops are edited, and show the tag reads `issues.brtStop`.
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "App logic": typecheck plus one game run, no benchmarks. Routes and capacity don't move, so no `--full` and no NYC figure diff.

## Estimate
- The task's own guess was 20-30 min. Renaming the issue, the app text helper, a new string and two tests add to that. Similar small fixes across sim and app: T-7210 (+13/-7, about 60 min launch to landing, with queueing), T-7188 (+59/-35, 20 working min, Astra).
- About 90 lines changed: **about 40 min, Gemini Neon**. One landing.

VERDICT: simplest
