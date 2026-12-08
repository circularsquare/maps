# T-5801 plan: held trains stop half inside an occupied station

Read-only plan (2026-12-08). Her pad 12-08 10:00, artifacts/trainworld/board/20261208-100007-36e9.png (Marble Hill, real
NYC save): the selected train stands with its front part inside the Marble Hill platform box, just behind a train of the
same colour standing at the platform's far end, its back part outside the box.

## What the code does now

Two layers place a waiting train:

1. **The timetable (sim)**. `capacity.rs build_nodes` gives every platform user a wait point `at` (train middle, run
   offset); `holds_with` turns the solved delay into either extra dwell at the stop (stopping trains: `slot.1[u.stop] += d`)
   or a point stand `Hold { s: at, span: 0 }` (`stop == -1`). For a train passing a platform track without stopping,
   `at = run.node_s[k] - hold_back` (capacity.rs:766), `hold_back = train_len/2 + HOLD_MARGIN_M`: its **front 20 m
   short of the station node**. Through a station the platform is centred on the node (track-and-service.md "Stations"),
   so that stand is in the middle of the platform: front half in, back half out, over a stopping train standing there
   (its middle at the node, its back at node - train_len/2). The circle line's first stop (capacity.rs:784) and junction
   moves at a stop node (775, 790) use the same `node_s - hold_back`.
2. **The drawing guard (app, `map/trainGuard.ts`, line trains-drawn: T-1965 follow rule, T-2980/T-3231 places, T-1966
   conflicts, T-3202 single track, T-3264 cleanup)**. The follow rule (update(), lines 722-804) knows trains only, not
   platforms: a follower may come to `GUARD_GAP_M` (30 m) behind the **back of the train ahead** on its track key
   (`cap = m - gapM - off - half[c]`, line 794; `holds()` line 783). A train standing at a platform longer than itself
   + 60 m, or one standing or held off-centre (at the far end, as in the screenshot, e.g. held at something past the
   station), leaves room inside the platform behind it, and the follower is drawn standing there. Only line ends know
   platforms (`holdForPlaces`, `plat = max(bayP(..), 2*half+5)`, line 932). Conflict holds (`sx - h - CONFLICT_BEFORE_M`,
   lines 1018, 1068, 1369) put the front 20 m short of a junction node; at a stop node that is mid-platform too (rare now:
   crossovers on platforms are refused, `CrossoverOnPlatform`).

The screenshot (follower just behind the leader's back, the leader at the far end, no conflict near) reads as case 2,
the follow rule. Case 1 gives her exact words ("front half inside, overlapping") whenever the passing hold's delay is
drawn with no guard hold on top. The fix covers both. A 10-minute look first (below) says which one Marble Hill is.

## The invariant

A train waiting for a platform track another train is on stands with its whole length before that platform: its front
at least the margin short of the platform's near end (GUARD_GAP_M drawn, HOLD_MARGIN_M in the timetable). No two trains
are on one platform track at once, unless the second was already inside when the first came onto it (never moved back).

## The one owner

Where a platform lies along a run: a new sim function `Run::platform_span(net, k) -> (from, to)` (service.rs, beside
`stop_s`): through a node station `node_s[k] -+ platform_len/2`, at a dead end the platform's own reach from the node
(as build.rs:196-203 places the stop), only where `net.stop_point_as(n, side_in, track, running)` says this run's track
has a platform there (the same test build_nodes uses at capacity.rs:756). Everything that places a train short of a
platform reads it:

- sim: the wait point of a platform user that does not stop (capacity.rs:766, 784) becomes
  `span.from - hold_back(lines, l)`.
- app: exported whole as one flat array `guard_platforms()`, the way `guard_conflicts()` and `guard_singles()` are
  (read in clockMain.ts:634-635, `ClockState`, network.ts:410-411, `NetworkBuffers`, the guard).

## Every reader of a hold point (searched, pasted)

`rg -n "hold_back\(|HOLD_MARGIN_M" sim/src --glob "!*tests*"`:

    capacity.rs:503: fn hold_back(lines: &[LineSvc], l: usize) -> f64 {
    capacity.rs:504:     lines[l].train_len / 2.0 + HOLD_MARGIN_M
    capacity.rs:665:     users.push(User { ..., at: entry - hold_back(lines, l as usize), stop: -1 });      (section entry: no platform)
    capacity.rs:749:     let at = stand - (net.platform_len(n) as f64).max(ls.train_len) - HOLD_MARGIN_M;  (turn partway: already short of the platform)
    capacity.rs:766:     None => (-1, run.node_s[k] - hold_back(lines, l), PASSING_S),                     (passing a platform: CHANGE)
    capacity.rs:775:     moves.push((n, pa, pb, l as u32, r as u8, run.node_s[k] - hold_back(lines, l)));  (junction move at a stop node: CHANGE when the node is a station)
    capacity.rs:784:     let at = run.stop_s.last().unwrap() - hold_back(lines, l);                         (circle's first stop: CHANGE)
    capacity.rs:790:     moves.push((n, pa, pb, l as u32, r as u8, run.node_s[k_last] - hold_back(lines, l))); (circle junction move: as 775)
    capacity.rs:794:     let at = run.stop_s.last().unwrap() - reach.max(ls.train_len) - HOLD_MARGIN_M;    (turn at an end: already short)
    capacity.rs:905:     let at = run.seg_off[o.4 as usize] + a - hold_back(lines, o.2 as usize);          (overtake: not a platform)
    capacity.rs:1200:    let at = run.seg_off[o.4 as usize] + a - hold_back(lines, o.2 as usize);          (overtake: not a platform)
    params.rs:617: pub const HOLD_MARGIN_M: f64 = 20.0;

Then `holds_with` (capacity.rs:2215, 2234) -> `profile.rs` `Hold` / `plan_holds` (no change: they take `s` as given).

`rg -n "GUARD_GAP_M|CONFLICT_BEFORE_M|HOLD_TOL_M" app/src checks`:

    trainGuard.ts:46:   export const GUARD_GAP_M = 30;
    trainGuard.ts:62:   export const CONFLICT_BEFORE_M = 20;
    trainGuard.ts:722:  const gapM = GUARD_GAP_M;                                       (follow rule: CHANGE, with holds() at 783 and the registration at 746)
    trainGuard.ts:932:  short = L - plat - TURNBACK_M - GUARD_GAP_M - half[c];             (line-end places: already platform-aware)
    trainGuard.ts:946:  behind = Math.min(behind, L - (meta[q*4+3] - sNew[x] + half[x]) - GUARD_GAP_M - half[c]);  (places "going": reads the leader's back, use the same helper)
    trainGuard.ts:1022, 1068, 1344, 1369: conflict and single-track hold points (sx - h - CONFLICT_BEFORE_M)  (no change unless the look finds a conflict at the stop node)

The renderer has no hold point of its own: it draws `lag` (rendererShaders.ts `trainDist`, `endClear` for ends).

## The simplest fix

1. **Look (10 min, one game run)**: real save, Marble Hill at the screenshot's view, a few game hours at 4x;
   for the held train read its guard state (`lag`, `gapped`, `waitRes`, `singleWait`, its profile's phases at its
   place). Held by the follow rule (gapped, no waitRes) or standing in its own timetable (lag 0, a phase with v = 0
   at node - hold_back): both are covered below; a conflict wait (waitRes >= 0) at the stop node adds 775/790 to step 2.
2. **Sim**: `Run::platform_span`; capacity.rs:766 and 784 (and 775/790 when the node is a station) wait at
   `span.from - hold_back`; wasm `guard_platforms()` in wasm/service.rs beside `guard_singles()` (line 663): for every
   running rail line's live runs, packed `[rows, then per (line, run) row: span count, from, to, ...]` in that run's own
   offsets (the guard's `cs`). A capacity test on a library scene (sim/src/track/wasm/tests/scenes.rs): a passing line's
   platform hold lies before the platform.
3. **App plumbing** (as `singles`, one line each): clockMain.ts `const platforms = a.guard_platforms()` and into the
   returned state; `ClockState.platforms?: Float64Array` (protocolState.ts:617); `NetworkBuffers.platforms`
   (networkTypes.ts:251); `platforms: s.platforms` (network.ts:411). The guard builds a (line, run) -> first-span index
   when the array's identity changes (in `setNetwork`) and reads spans per frame; nothing to patch (T-4460). Like
   `guard_singles` it is worked out whole on each state: a loop over the running lines' platform nodes, small beside
   what the state already reads. Being read with every state, it is never stale after a platform edit, unlike a
   per-line cached copy (`readHeavy` is cached per line and `clockPatchLines.ts` patches lines without it).
4. **Guard follow rule**: a train whose body overlaps a platform span of its run occupies back to that span's near end:
   register it from `min(back, from)` (line 746) and have `holds()` return that extended back. A follower whose front was
   already past that near end last frame (`prevS`) keeps the old cap behind the body (no jump back); every other follower
   is capped at `from - GUARD_GAP_M`. One helper (`occupiedBack(c)`) for `holds()` and `holdForPlaces`'s `behind`; the pass
   keeps two running minimums per track (body back, platform back) in place of the one `m`.
   Update the file's head comment (T-1965 paragraph) to say the platform is one block.

Not in scope: zoomed out, trains are drawn at a minimum on-screen length longer than their real one
(rendererShaders.ts:1441), so two trains of one line can still look overlapped from far out; the guard works in metres.

## Files

sim/src/track/service.rs (or service/build.rs), sim/src/track/capacity.rs, sim/src/track/wasm/service.rs,
sim/src/track/capacity/tests.rs; app/src/workers/clockMain.ts, app/src/workers/protocolState.ts,
app/src/map/networkTypes.ts, app/src/map/network.ts, app/src/map/trainGuard.ts; checks/t3264-overlaps.mjs;
docs/track-and-service.md (the passing hold point, one line); wiki line-capacity page if it says where a held train
waits.

Simplicity check (Neon, artifacts/trainworld/gemini/t-5801-simplicity.md) took: the first draft sent spans per line
through `line_plat_s`, `readHeavy`, `ClockLine.platS` and networkLines.ts; the guard-data pattern above replaces all
of that, and that route could go stale after a platform edit.

## Check

- **One game run**: t3264-overlaps.mjs `layouts` with t1965's track given platforms 120 m longer than the train, plus a
  new count "standing in an occupied platform" (a train with v = 0 drawn with its front inside a platform span of its
  track key while another train is on that span): 0 after, above 0 before. Real save scenes in the same run must not
  regress against BASELINE, and the t1965-follow lag numbers (longest drawn lag) must not grow past a quarter.
- Sim: the capacity scene test above; `cargo test` for the capacity and timing tests (run times move by seconds where a
  passing hold exists).
- Gates: `node trainworld/checks/gates.mjs --change fix`.
- Changelog: one `--fix` item (trains area): "Trains waiting for a platform another train is at now wait before the
  station." (raw item; she reviews on the board).

## Estimate

About 65 minutes of one agent: 10 the look, 20 sim (helper, three call sites, `guard_platforms`, test), 5 plumbing,
20 guard rule, 10 the check. Medians from tools/agent_tokens.py: app logic 18 min, sim 45 min; this spans both plus a WASM build.


## Edit time (review 12-08, artifacts/trainworld/review/edittime-plans-other-2026-12-08.md): risk, fixed in this plan
guard_platforms() (wasm/service.rs:663, called from clockMain.ts:634-635) as planned scans every running line's runs on every edit, rowsOnly included. Build it so it skips rowsOnly edits and keeps each line's platform spans in wasm/kept.rs (as guard_conflicts does), recomputing only lines whose Run or whose stations' platform lengths changed.
