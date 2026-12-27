# T-7977: a hover the player has left stops working

Track lead, 12-26, from the code on master. Read, nothing run. **Rewritten the same night after its first check** (kept as `T-7977-check1.md` once there is a second): it stops between two *places* and never inside one, trial builds aren't cut up, and nothing is remembered from a map that is sketched on. **Start when T-7973's part A is on master. It needs nothing of part B**, but both change `price_slots`: one after the other, in either order, never at the same time. Claude Opus, about 120 min. No rule row, no new text.

## 1. Today

A hover's question (a stop, a waypoint, a platform) is one call into the track code, and the worker hears nothing until it returns: 57 s for line 28 at 573, about a minute for waypoints on line 227 (T-7805). The page keeps only the newest question waiting (`OneRead`), but the one that runs goes to its end, and a click behind it waits. `editWaitsBehind` is asked once, before the start.

A flag that the track code reads while it works needs `SharedArrayBuffer`, whose headers GitHub Pages can't send. So the call has to come back by itself.

Nearly all of the long ones go through places one after another, with nothing sketched on the map: the station's or platform's places (`price_slots`, 100 at 573), the waypoint's (`price_vias`).

## 2. The rule

**A hover works for half a second at a time and stops between two places. Then whatever waits goes first. If the pointer is still there, the hover is asked again and goes on at the next place.**

**Holding still must still get an answer.** The simplest version would give up for good after a second or so. I don't want that: the 2 to 10 s hovers on big saves would lose their drawing and their platform badges, and those players are the ones who wait for them.

## 3. The track code

1. **What is remembered: the result of each place, whole.** In `price_slots`: the candidate line with its limits in, its price and route out. In `price_vias`: the place with its `reach` and limit in, the trip out. Same input, same output, so nothing about a single search (its cut, its disabled crossovers) has to be kept or put back. Also remembered, since each is dear and the same every time: the answer of `cut_off`, the floors, and a place's filled-in line (`StopPlaces::line`). `cut_off` alone is 5.6 G on 5515, over a second.
2. **Where:** on the network, in a `RefCell` that is empty except for one hover's question (line, target, turnback setting). Another question empties it, so does a finished answer, and it is dropped where `StopMemo` is dropped. A click on the same target may read it, nothing else.
   **It is closed from the first trial build of a call on** (point 5) until the call ends: a trial or a sketch changes the map, and what is priced after a failed one (`try_places`) is worked out afresh each time and never pauses. So the map behind each remembered place is the real one, and nothing sketched needs a key or a count.
   It works as a cursor over the places, with what each one gave: a plain list in the order asked. It isn't one counter, because a platform's question runs several loops (the station's places, the ends, then the pinned places) and a waypoint's goes over its places up to three times with a growing limit (`limits`). Each entry keeps its input and is used only where that is equal; the first one that isn't cuts the list off there.
3. **The pause.** The wrapper round `dry` for `click_path`, `via_path`, `platform_reach_at` and `exact_drop_at` notes the time. The place loops in `price_slots` and `price_vias`, and the filling in of lines, look at it **before a place that isn't remembered**: over half a second, and at least one new place done in this call, they set `paused` and return none. Clicks, loads and all other callers never pause.
4. **Nobody takes that none for an answer.** After every call that can pause, the caller looks at `paused` and returns at once, storing nothing. That is a short list, since only these can return it: the `past_ends` loop and `choose` in `StopPlaces`, `stop_pick` (before it stores), `best_runs` and `nearest_runs`, `plan_click` (before it goes on to the pinned places), `pick_best_runs`, `best_or_nearest`, `via_slot` (before its second try) and the `via` memory in `vias.rs`. The `Bound::Check` comparisons in these skip a paused answer. Go through the callers of `price_slots` and `price_vias` once more and name any I missed.
   So `pick`, `via` and `outcome` only ever hold finished answers, and nothing has to be put back.
5. **Before a trial build**, the wrapper pauses once if half a second is over. The place picked is kept by then (`pick`). The trial build itself runs in one piece.
6. The answer says "not done" by a getter (`pointer_paused()`).

The loop tiers stay as they are. Give me the longest one on the big save, in G.

## 4. The app

1. `handleQuery`: call; while "not done", let the worker's messages in (`editYield`); if **any** message waits in the queue, answer `skipped`, otherwise call again. `editWaitsBehind` counts edits only, so the queue needs a count of all its messages (`enqueue` up, the start of each one's work down). A save, a panel's question or leaving the game goes first too.
2. `SKIPPED_QUERY` does the rest already: `OneRead` asks again if the pointer is still there, behind what waited, and the remembered places carry over.
3. **The pointer has moved on:** `OneRead` only posts the next question once the running one is answered. When it gets a newer target or is dropped while one runs, it posts an empty message (`pointerMoved`). That waits in the queue like any other and ends the hover, so the worker needs no question number.
4. A click on what is being pointed at finds the places done so far. The click doesn't pause, so it takes what was left to do.
5. What runs between two calls is the timers (the tick, waits, the saved figures, `lineProfile`) and messages answered outside the queue (`clock`, `account`, `outlines`). `dry` has taken its trial back by then. Whatever changes the track goes through the queue; if you find one that doesn't, it has to drop `StopMemo`.

What the player sees: pointing or clicking somewhere else no longer waits for the last hover. The answer of a slow hover comes no sooner.

## 5. Expected

The longest a click waits is half a second plus one place, or one trial build:

| Hover | Today, s | After, s |
|---|---|---|
| line 28 at 573 (big save) | 57 | about 1 |
| line 60 at 5515 (Boston) | 60 | about 10: its trial build after T-7970 and T-7973 |

Stopping inside a trial build or a search isn't in this task. If those are still over 2 s after T-7970's landing 2, I plan it from its counts.

## 6. Tests and done

- **The one that matters:** a test switch beside `Bound::Check` pauses before every new place. With it on, the tests that point at something (stations, platforms, waypoints) ask until done and get today's answers. Run the suite once with it on and once off.
- In `t6972_accepted_click_after_hover_replays_its_op`: pause a hover, edit another line, ask again: as asked fresh. Pause a hover, click its target: same line, price and undo as with nothing remembered.
- `agent_cargo.py test --full`; an expected result that changes is a stop.
- `agent_cargo.py wasm`, then, with your own copies (`worker_copy.py`), `tree.mjs` on the four hovers of T-7973's table, asked until done: same answers; the total over all calls at most 10% above one call; and the longest single call in G. `edit-work.mjs`, typical and big: no step over 5% more.
- Typecheck, and one game run on the big save: point at 573 with line 28 in hand, move away, click a stop near the line. The line changes while 573 would still be running. No timing.
- What is remembered on 573: how many places and bytes, beside what master's `StopMemo` holds.
- Changelog: "the game no longer waits for a stop you pointed at before", `--area performance`.
- T-7805 stays open: its hovers take as long as before but hold up a click for one place only. Give the longest place of its two cases.

## Production files

- `trainworld/sim/src/track/net.rs#Network`
- `trainworld/sim/src/track/net/cut_off.rs#cut_off`
- `trainworld/sim/src/track/wasm/edits.rs#dry`
- `trainworld/sim/src/track/wasm/lines.rs#click_path#dry_click`
- `trainworld/sim/src/track/wasm/platforms.rs#price_slots#plan_click#platform_reach_at#exact_drop_at#pick_best_runs`
- `trainworld/sim/src/track/wasm/stop_places.rs`
- `trainworld/sim/src/track/wasm/vias.rs#price_vias#via_slot#via_path`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`
- `trainworld/app/src/workers/oneRead.ts`
- `trainworld/app/src/workers/clockQueries.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/clockState.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/docs/architecture.md`, only if it says how hovers are asked

## Fixes from the second check (T-7977-check.md, 12-26; they win over the text above)

- **Fix 1 — paused `None` checks missed in plan 3.4:**
  - In `price_vias` ([vias.rs]): bail out of `limits.iter()...find_map` on `paused` (don't advance to the next `reach`), check `paused` between `run_pass1` (line 408) and the `propose_cycle` loop (line 414) so a paused pass 1 doesn't run pass 2, and pause/remember inside that `propose_cycle` loop too.
  - In `via_slot` ([vias.rs]): check `paused` after both `price_vias` calls so a paused second try doesn't fall through to `ViaSlot::Unrouted`.
  - In `plan_click` ([platforms.rs]): also check `paused` after `pick_best_runs` in `unpassed_one_way_places` (line 1793), after `pick_best_runs` (line 1803), and during `places.all().flat_map(pinned)` (line 1806) so a paused `StopPlaces::line` fill doesn't call `quickest` on a truncated `cands`. (Plan 3.4 names `stop_pick`; the function is `best_runs` at [stop_places.rs].)
- **Fix 2 — pre-trial pause on `platform_reach_at`:** Plan 3.5 assumes the pick is in `stop_memo.pick`, but `plan_click` never writes `stop_memo.pick` ([stop_places.rs]). Keep the hover memory open when pausing *before* a trial build (close it only when the trial build actually enters) so `platform_reach_at` replays `plan_click` from memory on the next stretch.
- **Fix 3 — `pointerMoved` handling in worker and `OneRead`:** Short-circuit `pointerMoved` in `enqueue`'s `.then` before `dispatch` ([clock.worker.ts], [clock.worker.ts]) so pointer moves don't flush `followUp` or bump `todayState.todayGen`, and pass the `pointerMoved` hook only to `pointerRead` (not `trackReach.ts`'s `OneRead` at [trackReach.ts]).

## Accepted by the orchestrator, 12-27 08:18

- A paused hover keeps its shared search tables (`HopBounds`, `net/aims.rs`, `hover.rs`; 42 MB at 573) between its stretches, until the next stop or track
  is pointed at, the hover is done, or an edit. Without them the pauses cost 15-25% more work, over section 6's 10%; with them at most 0.8%.
- Code moved from `platforms.rs` to `wasm/slot_price.rs` for the line limit; `order_table.rs`, `kept.rs`, `store.rs`, `service.rs`, `load.rs`,
  `lineToolAhead.ts`, `stopMarkers.ts`, `clockFollowUpOrder.ts` and `checks/lib/edit-steps.mjs` are touched too.
- Clicks still over 2 s (5515 and its platforms, the first two places of 227:5248) are searches inside one place: T-8006.
