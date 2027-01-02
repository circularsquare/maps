VERDICT: simplest

1. **Simpler model & rule:**
   - rule: When two trains of a line could take the same departure, the one that came last takes it, and the earlier one goes out of service at the end of its own turnaround; exceptions: a train held across an edit keeps its departure (`from[w] > ready[w]`, keep — without it, a train standing at a line's end vanishes at the player's click, T-3645).
   - No new state, no parallel model, ~4 lines in [`Service::hand_over`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1552-L1558).

2. **Edit time:** edit time ok
   - Same single pass over `events` in [`Service::hand_over`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1521-L1572), one extra branch and no new scans or allocations.

3. **Derived state:** derived state: none
   - `Service::hand_over` stays the single owner of `end`, `next`, `next_prof`, reading no new inputs, so [`service/tripkey.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/tripkey.rs#L1-L4) needs no change.

4. **Visible & controls:** visible: as asked; controls: none new
   - No new strings or controls. Players see trains finish turnaround and leave service instead of blocking the platform for 20+ minutes, and shorter turnaround bars on the timetable chart (`line_trips`).

5. **Limits:** limits: ok
   - No fixed speed/memory stop rules, no penalties/refusals/test limits removed, 0 track rule rows touched.

6. **Gaps:** gaps: missed production reader `gap_pass.rs` (and `built.moves` scope in `timing::floor`); minor `wait` replacement detail and `count.js` caveats
   - **Missed reader — [`gap_pass.rs:694, 775-784`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L694-L785):** calls `svc.line_trips_plain` (which calls `hand_over`) and reads `t.next` and `t.takes(&trips[u])` to set `trs[i].next`, `trs[u].prev`, and `trs[i].room = (d0[u] - d0[i] - dur - stand).max(0.0)`, which bounds shift range `[l, h]` at [`gap_pass.rs:194-199`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L194-L199). Swapping to the later-arriving train shrinks `room` for `u` (and frees `i1`), so 90 s gap / auto-space moves on shared-track or auto-spaced lines can change during train-cut hours.
   - **Scope of `timing::floor` ([`timing.rs:905-954`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L905-L954)):** `built.moves` is `svc.moves.clone()` ([`timing.rs:419, 512`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L419)), which includes `gap_pass` moves as well as player moves. So the plan's "the one way a figure can change" and landing figure-diff note should list `gap_pass` too, not only player moves.
   - **Queue replacement detail:** in [`service.rs:1552-1558`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1552-L1558), replace `wait[0] = i` in place (`*wait.front_mut()`) rather than `pop_front` + `push_back`, so if an edit-held train ever sits behind `wait[0]` (exact `ready == e.until` tie), it is not reordered.
   - **Commands, allowlist, budget, docs, tests:** verified `agent_cargo.py`, `play.mjs`, `changelog.py` (`scheduling` area at [`changelog.py:60`](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)) against [`worker_allowlist.py`](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L542); [`docs/track-and-service.md:2676`](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2676) has `#### Trains on a running line`; budget addition (1 big-save game run) is explicit; 2-try stop rule is present; no file overlap with T-8234 (`trainGuard.ts`), T-8704, or T-8748 (`timing.rs`, `nudge.rs`).

## Goals
- No goal tag on T-8797 ([`TASKS.md:522`](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L522)).
- goals: none further away (checked all sections of [`GOALS.md`](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

## Brief's specific questions
- **Figures:**
  - *Departures run, fleet owned, running costs:* unchanged in `hand_over` itself (same `*count` decrement at the same event, same non-empty `wait` at every departure).
  - *Timetable, riders, moved trains:* `station_departures` is unchanged unless `gap_pass` shifts a departure; timetable chart (`line_trips`) shows shorter stands for the train that stays and no long stand for the one that leaves; `move_train.rs:151` tightens the earlier-move bound `lo` (right, since the later train runs it); `gap_pass` and `timing::floor` can shift shared-track / auto-space / moved departures slightly, which could nudge riders on those lines.
  - *Exact departures:* safe — `early[r]` ([`service.rs:759-768`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L759-L768)) is checked inside `can()`, and at `Event::Depart` (`service.rs:1559`), `wait.pop_front()` runs before `coming[r]`.
- **Train arriving too late for that departure:** if it arrives after `D`, `D` has already departed (`wait` is empty); if `early[r] < HANDOVER_TOL_S` and `D < from[i] - early[r]`, `takes(i)` is false and it does not replace `wait[0]`.
- **Lines sharing a platform:** freeing a line's own platform earlier helps other lines sharing it; cross-line waits (another line's train holding the shared platform) remain as the plan notes (18 of 31 waits > 5 min at 13:00).
- **First/last trains of the day & bus depots ([`bus-depots-plan.md:81-84`](file:///C:/Users/anita/projects/maps/trainworld/notes/bus-depots-plan.md#L81-L84)):** first trains start with `wait` empty (unchanged); after the last departure `takes(i)` is false (unchanged); for depots, the earlier bus finishes its turnaround and drives to the depot immediately instead of blocking the end for 20 minutes while the later bus takes the next trip — cleaner and consistent with `nexts` NaN.
- **What the player sees:** makes sense — Train 1 arrives, empties (`stationLife.ts:293` sees `next` NaN so riders disembark), finishes its short turnaround, and goes out of service before Train 2 arrives to take the empty platform for the next departure.
- **Repeatability of `count.js`:** [`artifacts/trainworld/scratch/track-lead/t8797/count.js`](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/track-lead/t8797/count.js#L1-L47) exists and is runnable via `play.mjs do --file`. Two caveats to note for the worker: (1) line 12 computes `ready(i)` from moved `t.draw` (`tr[i*2+1]`), not unmoved `t.ready`, which can cause false-positive `swaps > 0` on moved trains (covered by the plan's "explain train by train"); (2) line 10's 8 s wait loop can time out on a loaded machine if the hour's trips haven't settled yet.
- **Builder:** **Astra** — localized change in one function, clear tests and count, with standard review after.

## Fixes before launch
1. Add `sim/src/track/gap_pass.rs:694, 775-784` (`line_trips_plain`, `t.next`, `t.takes` -> `room`) to "Who reads it", and update the figure-change / landing-diff note to include `gap_pass` moves (and `built.moves` in `timing::floor`).
2. Specify replacing `wait[0]` in place (`*wait.front_mut() = i`) in `hand_over`.
3. Note `count.js`'s `t.draw` vs `t.ready` caveat so the worker knows why a moved train could appear in `swaps`.

CHECK: PASS WITH FIXES
