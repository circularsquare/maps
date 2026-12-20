**Review of T-7212 (tree t7212): taking out the 6-minute cap on Space trains evenly**

The change deletes `REACH_S` (360 s) and both clamps that used it. After that, the only bound on an auto-space move is `Model::range`: the train's stand at each end, its own line's order, and at most 30 minutes (`SHIFT_MAX_S`). As written, the code change is the simplest way to do what the plan asks. The problem is that the 6-minute cap was also quietly hiding a quirk in the score at the start and end of each service period. Nothing here was run; everything below comes from reading the code.

**1. PLAN CHANGE (important, plausible, not run): the day's first and last trains get pulled inward, now by up to 30 minutes**
- `sq` caps any gap at `GAP_CAP_S` = 5,400 s (`trainworld/sim/src/track/gap_pass/auto.rs:19-22`). For the first train, the gap before it is the night, from the previous day's last train (or nothing at all on Saturday). That gap always scores the same 5,400², however far the train moves.
- The only gap that still costs anything is the one after it:
  - at the line's own stops, the "alone" term `sq(after - mine)` (`auto.rs:219-225`);
  - at a shared hop where it is the first departure, `split` scores only the gap to the next one (`auto.rs:25-32`, and the `_` branch at `:265-269`).
- So the cheapest place for the first train is always later, and for the last train always earlier. Going later, the first train is bounded only by:
  - its next departure plus `room`, which is the end wait (`trainworld/sim/src/track/gap_pass.rs:192-194`);
  - the next train of its line minus `own_gap` (`gap_pass.rs:203-205`);
  - 30 minutes.
- Before this change `REACH_S` held that to 6 minutes. Now a ticked Headway line with spare end time (exactly the lines this task is for) can start its day up to 30 minutes later and end it up to 30 minutes earlier. The same happens around any pause between periods longer than 90 minutes.
- The plan says "the first and last trains of the day, up to 30 min" as if that were a gain. It doesn't say they move inward, so the service day gets shorter.
- Possible fixes, all of which change the score or a rule the plan sets, so this needs a decision: hold a train whose gap on one side is past the cap, or score that capped side so it is not flat, or keep a cap for those trains only.
- How to confirm it: in `auto_space_uses_a_trains_end_waits`, print the 40-minute line's first and last weekday departures with auto-space on and off. If the first comes out more than 6 minutes later, or the last more than 6 minutes earlier, the finding holds.

**2. The new test doesn't prove what it claims (nit)**
`gap_pass_tests.rs:327-329` asserts only that some auto move is over 360 s. A first or last train pulled inward (finding 1) would pass that assert on its own. The test doesn't show a mid-day train using its end wait.

**3. Midnight and the weekend boundary (already true before this change, now 5x the exposure; on the edge)**
- **Midnight.** The trains of the days either side are in the model as fixed at a shift of 0 (`gap_pass.rs:731`, `!in_day`). In the game they get their own shifts from their own copy of the model. Two trains either side of midnight can each move toward the other's unshifted time, then swap order or break a stand.
- **Friday to Saturday.** The row filter at `gap_pass.rs:684` keeps only the model's own kind of day, so Friday's trains are not in the weekend model. Saturday's first trains have no previous train and no `before`, so they can move up to 30 minutes earlier with nothing from Friday checked.
- With the cap at 6 minutes, two trains could close in on each other by about 12 minutes at most. Now it's about 60. This only matters for lines running through midnight with the option ticked.
- The Gap moves already had this exposure, and the plan lists it under "Not asked for". So I'm not counting it toward the verdict, but the "Auto-space" entry in `docs/track-and-service.md` should carry the same midnight caveat as the Gap entry.

**4. Wording and plan claims (nit)**
- The wiki's "A train moves only as far as it waits at the ends" and "trains on a line set by train count barely move" are both wrong for a period's first and last trains. They have no previous or next departure, so moving outward (first earlier, last later) is bounded only by the train after or before (`own_gap`) and by 30 minutes. This holds on count lines too.
- The plan says trips change on ticked lines only. A weekday partner train on an unticked line moves with its ticked partner (`range(g)` and `shift`, `auto.rs:187` and `gap_pass.rs:282`), and can now move up to 30 minutes where it was held to 6.

**Readers checked, all fine**
- `REACH_S`: nothing is left in `sim/` (searched). The live docs are updated. Only archived notes still mention it.
- `space_one` (`auto.rs:187`) and `autospace_noop_reason` (`auto.rs:410`) both read `Model::range` with no clamp, so "packed" still means exactly what the search can use.
- `Model::range` does bound every move inside one day's model, partners included: it takes the overlap of both trains' ranges, and `shift` moves both. `clear_shift` then searches within the same ±30 minutes, so a train's total shift never goes past 30 minutes.
- Daily lines and circle lines stay fixed; buses and ferries are excluded.
- These all stay sound with moves up to 30 minutes: the `Seen::new` pad (2 × `SHIFT_MAX_S` + 2 × 90 s + 60 s), `unchanged`, and the trip window in `build_row` (it reads the player's moves only, so the pass doesn't read its own output).
- The search grows from up to 49 places to up to 241, as the plan already says. Timed pairs pay for each extra place across every hop they score; the cost isn't measured.

VERDICT: FAIL. PLAN CHANGE: with the cap gone, the score's 90-minute gap cap pulls each ticked line's first and last trains inward by up to 30 minutes. That needs a rule for trains at the edge of a service period, which the plan doesn't have.
