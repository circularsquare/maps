# T-7255 plan: the reach tool follows trains, turning back included

Her words, 12-20: "this looks ok but i want it to work with turnarounds. like it should highlight all track that is
reachable by any train from the starting point. should follow the same turning / other requirements as trains
otherwise its not that useful". Written against master 4c65180e9. Paths under `trainworld/sim/src/track/`. Nothing
here was run.

## What is wrong today
`reach_from` (wasm/reach.rs) builds its own step list: `moves_from` everywhere, `turns_from` where `turn_point`
holds, and drops stub turns and shunts on purpose (T-7205 plan; docs/ui-building.md "It excludes shunts and stub
turns"). On double track every track is one way, so a line turns back only by a stub turn over the scissors or a
shunt past a branch (T-7205 diagnosis on `double_line()`). The tool leaves the whole return track grey there, which
is her complaint. It also reads `table_d`, which drops a stub turn's wrong-way legs that the router walks (`entry_d`).

## Simplest model and invariant
- **One step function for built track, shared by the router and the reach tool.** `Pass::next` (net/cycle.rs) is
  where the router decides what a train arriving on an entry may do next: moves (`moves_from_bent`), turns
  (`turns_from`) where it may turn, stub steps (`stub_steps`, a reversing one only where it may turn, the
  `stub_shunt_out_ok` ones skipped right after a shunt), a shunt's wrong-way ways out (`shunt_out`) right after a
  shunt, and shunts (`shunts_from` + `shunt_walk` + `shunt_back`) where it may reverse partway, all filtered by
  `FarTurn::barred` and `entry_d`. That composition moves out of `Pass` into `Network::train_steps` (new
  `net/steps.rs`) with its lazy per-entry cache. `Pass::next` prices its steps in seconds and adds the line's
  candidate crossovers; `reach_from` prices the same steps in metres. No second copy of the rules exists.
- **"Any train"** is the router's own permissions for an open normal line with an Auto stop wherever one fits:
  - it may turn back wherever `turn_point(p)` holds. That is exactly where the router lets a line turn: an Auto stop
    matches `stand_at`, which is `stop_point` on the arriving track and side, the same test `turn_point` makes, and
    track ends are in both;
  - it may shunt anywhere `shunts_from` offers (a normal line may reverse partway, and only circle lines lock it);
  - its train is the shortest there is, one car: `shunt_m(&[])` = 20 m + 2 x 20 m = 60 m in. Shunts walk with no
    own stops (`shunt_walk(.., &[], ..)`).
  - its kind is the start piece's (`FarTurn { tram, mirror: &[] }`), as today.
- **Invariant:** a track part is reached in a direction exactly when some sequence of `train_steps` from the point
  gets a train onto it that way, turning where any train may. Every entry a routed line runs on is therefore
  painted, and nothing is painted that no step leads to.
- **Why nothing simpler works:** adding stubs and shunts inside reach.rs is the copied rule set she ruled out (the
  `from_shunt` exits, the stub filter, the barred filter and the turn gate would all exist twice). Building a dummy
  `Pass` for a fake line drags in layers, lends and stop matching that "any train" doesn't have.
- **Two known gaps, by design:**
  - candidate crossovers (`cands`, `into_cands`) stay out: they are track that doesn't exist yet;
  - the router's whole-path check `stubs_use_single` (two Ys offering opposite halves of one stub turn) isn't a
    step rule. A stub leg reached only through such a half turn can show reached. It's rare, and DECISIONS.md
    records it.

## What "distance" means now, and the colouring
- Distance is the **shortest train path in metres** from the point. A turn back adds 0 m. A stub turn adds the
  wrong-way legs it runs (their `entry_len`). A shunt adds its run in and back out: 2 x 60 m = 120 m for the
  one-car train. The colour ramp, the grey for unreached track, the readout and the row format all stay as they
  are. The app does not change.
- A shunt's partial legs are not painted. Its in-leg is ordinary track that is reached anyway when a move leads
  onto it, and the train runs only 60 m of the way back. After a shunt the search sits on a separate state keyed
  by entry: those states feed the router's after-shunt exits and give no row.

## Changes
- **New `net/steps.rs`:** `StepCache` (moves, turns, ways_out, stubs, shunts per stop set; the five built-track
  fields of `Successors`, which keeps `candidates` plus one `StepCache`), `StepRules` (may turn, may shunt with
  its stop-set slot, `shunt_m` and stops, after a shunt, the `FarTurn`), `Step { q, time_s, kind }` with kind Move
  {bent}, Turn, Stub {rev, slow_s}, ShuntOut, Shunt {secs, metres}, and `Network::train_steps(&self, &mut
  StepCache, p, StepRules)`. Its body is `Pass::next`'s built-track part, moved, with the same laziness. `time_s` is
  the `entry_time(q)` the cache holds today (the `Exit` pair), computed once when the cache fills.
- **net/cycle.rs `Pass::next`:** calls `train_steps` and maps each kind to the seconds it has today, reading
  `time_s` from the step (no `entry_time` call on a cache hit, and the same arithmetic, `tc + total - time_s` for a
  shunt, so costs stay bit for bit). The tuple it returns, and so `search`, are unchanged. `Successors` loses the
  five fields to `StepCache`. Candidates still come after the built steps; the order can't change, since candidates
  need a stop or turn point and shunts need neither (Neon's check).
- **net/propose.rs `cands`, `into_cands`:** they take `&mut Successors`. Only the field path changes, if any.
- **wasm/reach.rs `reach_from`:** steps through `train_steps` with the "any train" rules above. Metres per step as
  above. `dist` is keyed by `entry_d`. Shunt arrivals get their own small best map: a Shunt step pushes `(q,
  after shunt)` at metres so far + the step's `metres` (120 m), never + `entry_len(q)`. A popped heap item whose
  metres exceed its state's best is stale and skipped, so no state is expanded twice. `track_reach` is unchanged.
- **docs:** ui-building.md, the reach paragraph: "allows turns at served platforms and track ends where the routing
  tables permit them. It excludes shunts and stub turns." becomes "turns back, shunts and makes stub turns wherever
  a train with a stop there could, by the router's own steps." DECISIONS.md gets one line for the two gaps.
  code-map.md gets a line for `net/steps.rs`.
- **Track rules:** 0 rows added, 0 removed, 0 rewritten. R27's Check column gains the new test names. The tool now
  obeys R27 whole instead of a part of it.

## Readers of what moves (grep, master)
| Thing | Readers | Owner after |
|---|---|---|
| `Successors` built fields | cycle.rs:530-536, :710, :781, :817, :822, :826, :830, :854, :990-991 | `StepCache` (steps.rs) |
| `Successors.candidates` | propose.rs:103, :105, :260 | stays in cycle.rs |
| `Pass::next` | cycle.rs:814 (def), :994 (only caller) | cycle.rs, built part from `train_steps` |
| `FarTurn::barred` | shunt.rs:45, cycle.rs:795-796 | shunt.rs (now also read by reach) |
| `reach_from` | reach.rs:8, :59 | reach.rs |
| `track_reach` rows (format unchanged) | app workers/clockQueries.ts:32; map/trackReach.ts:93-96, :109-112 | reach.rs |
| other searches composing the same calls | wasm/order_table.rs:85-86, :176-180 (hop-time bound for stop order: moves, turns at track ends, stubs; no shunts) | left as is: a lower bound, not a route. Named for the code health review |

## Deletes
- reach.rs: the inline `turn_point(p).then(|| turns_from(p))` + `moves_from` step list and the `table_d` read.
- cycle.rs: `Pass::next`'s inline lazy fills for moves, turns, ways_out, stubs and shunts (moved, not copied).
- ui-building.md: "It excludes shunts and stub turns."
- reach_tests.rs `reach_double_line`: the assertions that the westbound track stays unreached (the comment "Neither
  one-way rail can reverse there by turns_from" and the `r[5].is_nan()` check). Her ask reverses them; this plan is
  the approval for that expected-result change.

## What the player will see
In the eyedropper mode, track a train can reach by turning back is coloured as well. On double track she'll see the
return track coloured past the first station where trains turn, and the far side of a junction coloured where a
train can shunt past the switch. Grey now means no train at all can get there from the point. Distances count the
extra run of a shunt (120 m) or a stub turn's wrong-way stretch, so the colour can jump a little at those places. No
new control, text or setting.

## Not asked for (out of the build until she says yes)
- (Counting crossovers the game would lay: answered no, 12-20. The tool shows built track only; DECISIONS.md keeps
  the note.)
- **Colour by travel time instead of metres**, with the turnaround times in. It would show that a turn back costs
  minutes. It's a different tool from her "distance" one, so I'd leave it.
- **A small mark where the path turns back**, so a gap that only a turn bridges is easy to spot.

## Edit time, hover cost, derived state
- **Edit time:** nothing new runs on an edit with the mode off. The router's step list keeps its per-entry cache
  and laziness, so `search` does the same work. Stop rule: `agent_cargo.py test --full` passes with no expected
  result changed outside reach_tests.rs, and one `edit_bench` NYC run against master in the same run (the
  orchestrator's builder) shows no step change.
- **Hover/click cost:** one search per new start part (as today), now reaching both directions of most track, plus
  a shunt check at each branch. Guess 2-3x today's search: a few tens of ms on NYC, a few hundred ms on her Asia
  save (about 40k directed parts per seed). It runs in the clock worker, with one ask in flight and the latest
  winning, so the map doesn't freeze; "Calculating" shows meanwhile. An ignored test prints the native time on
  `T-007-real-nyc.save` and `asianita-day568.save` for the report. That is reporting, not a gate.
- **Derived state:** none. Nothing is stored. The app's answer stays keyed by world snapshot.

## Tests (wasm/reach_tests.rs; fixtures `double_line()`, `single_loop()` from wasm/tests/scenes.rs)
- `reach_double_line` (rewritten): from the eastbound track at 1000 m, the westbound track is reached after East's
  stub turn, and the eastbound west of 1000 m after West's. Seed A stays empty (one-way).
- `reach_paints_every_line_entry` (new, the invariant): on `double_line()`, start on the first entry of line L's
  `line_path`. Every entry of that path that is not a shunt's partial leg is reached in the way L runs it.
- `reach_shunts_past_a_switch` (new): the branch and Spur set up as `her_r3_reverse_right_past_a_switch` does. From
  the branch heading to the switch, the main east of the switch is reached at the switch's distance + 120 m.
- `reach_gap` and `reach_single_loop` stay unchanged and must pass.
- Ignored `t7255_reach_time_real_saves`: prints ms and rows per save.

## Production files
- sim/src/track/net/steps.rs (new: `StepCache`, `StepRules`, `Step`, `Network::train_steps`)
- sim/src/track/net.rs (mod line)
- sim/src/track/net/cycle.rs#Successors#Pass::next
- sim/src/track/net/propose.rs#cands#into_cands (field path only, if needed)
- sim/src/track/wasm/reach.rs#reach_from
- sim/src/track/wasm/reach_tests.rs#*
- docs/ui-building.md (reach paragraph), docs/track-rules.md (R27 Check column), docs/code-map.md, DECISIONS.md

## Done command and budget
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the router's hot path moves), the ignored
timing test (`-- --ignored --nocapture t7255`), `node trainworld/checks/gates.mjs --change feature`. Budget row "Trip
figures, sim", plus the `edit_bench` NYC run above (the orchestrator's call). No app change, so no WASM build or game
run is needed. An optional screenshot on her Warsaw save (docs/test-scenes.md, Line 3 near Legionowo) would show the
return track coloured. Changelog: one raw item, area build, `--note "extends T-7205"`: "The track reach eyedropper
counts turning back, shunts and stub turns, as trains do".

## Goals check
Serves Track 3 ("Trains run only on the track you can see, and turn back only where that track lets them"): the
tool now shows exactly that. Performance 1 and 2 must not get worse: the router keeps its cache and the edit_bench
stop rule checks it. No refusal or rollback is added. The plan does what she asked, laid track only (her 12-20 call
via the orchestrator).

## Neon's check (notes/T-7255-check.md), finding by finding
Both fixes taken: `Step` carries the cached `time_s` (Changes, steps.rs and `Pass::next`), and `reach_from` pushes
shunt arrivals at + 120 m and skips stale pops (Changes, reach.rs). Its step-order and readers findings agree with
the plan; `FarTurn::barred` is also called at shunt.rs:227, unchanged. None rejected.

## Estimate and builder
About 160 lines (steps.rs 80, cycle.rs -50/+25, reach.rs +30/-10, tests 70), sim only. T-7205's sim landing was
planned at 40-50 min for 140 lines, and this one adds the router refactor and its full suite: **60-75 min. Builder:
Neon** (sim/ only).

VERDICT: simplest
