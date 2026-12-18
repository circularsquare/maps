**T-6934 review: shared crossover room test (xo_room)**

The core model holds up. One room test shared by the proposer and the placer is the simplest fix for a mismatch between them. Nothing is derived and then repaired after edits, and the memo lives only inside one search, so there is no case for "redo simpler". I found two real problems and one edit-time risk.

**What I checked and found sound**

- **(1) Is `xo_room` the placer's test?** It is an upper bound on any spot either pass of `spot_on_piece_ex` can find.
  - The aggressive free spans are the same function (`free_between` over `busy_spans_aggressive`).
  - Both ends of a laid crossover must pass `split_point_ok`, which calls `split_blocked_by_other_platform` (crossovers.rs:527 and :386). `xo_room`'s lo/hi shrink (xo_room.rs:165-174) gives exactly the smallest allowed start and the largest allowed end in each free stretch. I checked chained and overlapping spans.
  - The normal pass is stricter: its busy spans cover the aggressive ones (BRANCH_CLEAR 20 ≥ SPLIT_ROOM 5, PLAT_TURNOUT_CLEAR 5 ≥ 1.5, plus the not-hit platforms). Its least is longer too: S_LEAST_V gives r ≈ 112 m against a 50 m maximum `min_radius`, and v_cap is at least 40 km/h.
  - So the early return at crossovers.rs:831 is a pure shortcut for every caller, including `spot_on_side_ex` (:1068) and `lay_far_end`.
  - Only through candidates reach `lay_on_part` (turns.rs:360). `spot_past_split`, `plan_manual_crossover` and `branch_end` take no proposer candidates.
  - Apart from the memo-key bug below, the proposer drops nothing the placer would have laid.
- **(2) The moved functions** behave the same for every old caller. `split_blocked_by_other_platform` now uses spans (-1, c) and (len-c, len+1), which match master for any s in [0, len].
- **(3) `propose_on` reuse is exact.** The loser's `without` search used `off.disabled ++ [loser]` with the same `mid` and `any_room`, which is exactly the set after the push. `search` resets `settled`, and its caches (successors, room, xo_room) are pure. The `capped` and `cut` flags were already set by that same search. The both-infinite case returns None, as master did.
- **(4) Plan path.** `plan_crossovers_for_edit_inner` gives the same outcomes as master's `or_else(short_room)` in the cases I traced. `detour.rs`, `mend.rs`, `try_turns` and crossovers.rs:1940 pass `refuse=false`.

**Findings**

1. **[important] The `xo_room` memo key leaves out the window, so a piece with blueprint nodes gets a wrong, order-dependent answer.**
   - The key is `(e, path_part(p), lo, hi)` (propose.rs:150). `path_part` masks the span bits (net.rs:1550-1551: `part_field(p) & 255`).
   - But `xo_room` depends on p's own `d_window`. On a piece with blueprint nodes, `window_parts` (derived.rs:138-158) makes sub-windows that share one `path_part` and have different s0/s1. The search builds through candidates from those spanned entries (cycle.rs:550 `windows_ahead`, then :870 `cands(st.p, false)`). `Successors` is keyed by the full `PathEntry`, so each spanned entry calls `build_cands` separately and reads the shared memo.
   - Failure: the first entry memoised is a short sub-window. A later full-part entry on the same slot pair then reads `xo_room < xo_least` and drops a crossover the placer would lay. A click master accepted can come back refused or priced on other slots.
   - The opposite case keeps doomed candidates. That only costs the old wasted rounds.
   - Fix: key on the window itself, `(e, w0.to_bits(), w1.to_bits(), lo, hi)`, or on `part_field(p)`. No plan change.

2. **[important] PLAN CHANGE: `name_short` in the committed path (crossovers.rs:1372, `refuse_room`) skips the crossover-planner retry that NoWayBack used to trigger.**
   - In master, a committed edit whose line closes no cycle was refused NoWayBack by the commit's check (validate.rs:566, no back run) or at crossovers.rs:1382. Two callers treat NoWayBack (and OneTrackStop) as "ask the crossover planner":
     - vias.rs:84-85
     - platforms.rs:1077
   - Now `lay_input` returns Err from `name_short` (turns.rs:556-557) before the commit. The refusal becomes NoRoomForCrossovers, so neither caller retries.
   - For vias this changes the result. The planner's Via input is `inp.without_plats()` (crossovers.rs:1851), which can close where the committed input cannot. A via edit master answered with an Offer (auto-laid, or NeedCrossovers) is now refused "No room for crossovers".
   - For platforms.rs (the Seoul stop-click path) the planner's input is close to the same, so skipping the retry is mostly a speed-up. Still, the plan's "What the player will see" covers only LinePath → NoRoom, not NoWayBack → NoRoom.
   - The plan check's refuse-flag fix did not cover these two consumers of NoWayBack.
   - Simplest fix: use `name_short`'s answer in `run_line_turnbacks_kind` only where master's commit would have given LinePath (the line goes broken). Leave the NoWayBack/OneTrackStop results alone so the retries still run. Or add NoRoomForCrossovers to vias.rs:84's retry set only; that adds a planner run on via refusals.

3. **[edit time, on the edge] Each new (piece, window, slot pair) in every Pass runs a fresh geometry fit.**
   - `xo_room` calls `busy_spans_aggressive(.., true)`, which calls `ramp_spans(e)`, which refits the piece (paths.rs:514-516). It also makes two `platforms_on` spatial queries.
   - Master's through gate cost one `corridor_run` per piece. On a 12-track piece that is up to 66 pairs times its parts, and it runs for every multi-track entry the search builds candidates on, whether or not the candidate is used.
   - The aggressive placer pass now fits twice (`xo_room`, then `free_spans_ex`).
   - It is not a whole-network scan, but the plan's edit-time section did not count it. Check it in the after-timing. If it shows up, memo the slot-independent parts per piece in Pass (at least `ramp_spans`). No plan change.

**Nits**

- Station resize (stations.rs:1571, `refuse=joined`) now names the stations from `name_short` instead of the `(node, …)` fallback. This is the intended reason fix but is not listed in the plan.
- On the priced path, a `lay_input` that runs out of its 32 rounds with nothing refused now gives Unreachable, where master's `short_room` could name NoRoom. This is rare.

**Simplicity:** PASS. One shared room test is the simplest model. `xo_room` mirrors the placer's span and split rules as a cheap upper bound, and both build on the same functions, so drift is limited to the shrink loop. Calling the placer's real spot search from the proposer would be exact but costs a `split_plan` and a fit per candidate, so the bound is justified.

VERDICT: FIX - 3 findings (PLAN CHANGE: keep the vias/platforms NoWayBack planner retry by using name_short only where master's commit gave LinePath)
