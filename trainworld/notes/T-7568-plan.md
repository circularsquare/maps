# T-7568: a copied line's headway after a quick second click

Read from the code on master (12-24, after e1f95fac1). Nothing was built or run.

**Recommendation: close the task.** The fault is in the code, but what it leaves behind is what the same two clicks
leave when made a second apart, by a rule Anita agreed to (T-7517). The goal as written, "runs the headway it was
copied with, wherever it fits", can only be met by changing that rule. A small fix for the code fault alone is planned
below, in case the orchestrator wants it.

## What happens

1. Copying a line is answered at once and its trains are worked out afterwards, in four pieces (`settle_owed_step`):
   services, weekend copy, rates and departures, timing. The clock worker lets a click in between pieces.
2. The third piece sets a line the edit made to what full track gives it (`snap_once`). On full track that can be no trains
   and no headway. It writes this over the line's own headway.
3. A click that joins after the third piece makes the work begin again. `put_back_run` first puts lines back, but it
   skips a line that wasn't there before the copy (`!snap.line_ok(id)`). So the copy starts again from the lowered headway.
4. Nothing raises it later: `snap_once` only lowers.

The headway the copy asked for is still at hand, in `Owed.set_rates`. T-7318 took out the branch for new lines as
unreachable; T-7236 then made new lines answered at once, which made it reachable.

**The edit and the moment.** The copy has to be on full track, and the second edit has to free room there, be answered at
once, and join after the third piece and before the fourth ends. The clearest case: copy a line, then delete the original.
Dropping stops from the original can do it too. A second edit that frees no room changes nothing, since the copy would be
lowered to about the same figure again.

**Who can meet it.** A copy doesn't take the original's headway. It takes the player's default for new lines
(`clockEdits.ts` copyLine, `headwaysFor`), and rail has none until the player presses "Set as default". Without one a
copied rail line starts with no trains, so there is nothing to lower.

## Why the player can't tell

| When the original is deleted | The copy ends with |
|---|---|
| before the third piece is done | its full headway (both clicks worked out as one edit) |
| after the third piece, before the fourth ends (the fault) | the lowered headway |
| after the work is done | the lowered headway, by the rule |

The rule is in docs/track-and-service.md, "The boxes hold what runs": a line's headway becomes the one it runs, and room
freed later goes to the next edit that asks. Anita, 12-22: "yes new line on full track can get no trains". The fix moves
the change from row 1 to row 3 a little later. The player sees no sign of the pieces either way.
docs/architecture.md already says a quick run of clicks on shared track can end differently from the same clicks made slowly.

## Designs weighed

| Design | Verdict |
|---|---|
| The lowered headway never stored as the line's own: the asked headway kept and saved beside the one that runs | Meets the goal in all three rows, but trains would come back by themselves when room frees. That reverses T-7517, adds a saved field, and is Anita's call. Not proposed. |
| The lowered headway stored only when the work ends | The settle reads back what it lowered, round by round, and the timing settles again, so it would need a second table through the whole settle. More code than the fault. |
| Rates saved just before the third piece | A click after it may be built from the lowered line, so `set_rates` is still needed. Nothing is saved. |
| **`put_back_run` treats new lines like the rest** | Smallest. Below. |

## The fix, if wanted

**Invariant: when a run of clicks begins again, every line starts from what the run's clicks set it to, or else from what
it was before the run.** Today this is false only for a line made in the run.

- `put_back_run` (world/history.rs): a live line missing from the snapshot starts from a new line's blank rates with its
  `set_rates` entry on top, as existing lines do from the snapshot. Without an entry it is skipped.
- The blank is what `line_rates_of` reads for a line no table reaches (zero rates and pacing, `SPLIT_NONE`, nothing kept, no
  end stands). Make it one function that owns those defaults, in history.rs.
- docs/architecture.md, the paragraph naming `put_back_run`: add that a line made in the run goes back as its edit made it.

**Readers** (one owner each: `Owed`, written by `commit_local`):

```
world/history.rs:721  collect_set_rates(..., &mut o.set_rates)     the only writer
world/history.rs:974  self.put_back_run(&o.snap, &o.set_rates)     the only reader of set_rates
world/history.rs:896  set_rates.iter().find(|e| e.0 == id)         inside put_back_run
world/ops.rs:154      collect_set_rates
```

## Deletes

Nothing to delete. The skip for new lines goes.

## What the player will see

Nothing they would notice. If they copy a line onto full track and delete the original while the copy's trains are being
worked out, the copy keeps its headway for a moment longer into that wait than it does now. No text, no changelog item.

## Not asked for

None.

## Edit time, derived state, rules, goals

- Edit time: one lookup per new line, only when a run begins again. No scan is added.
- Derived state: none.
- Track rule rows: none added or removed. No refusal is added. No goal becomes less true.

## Test

One Rust test in `wasm/t1071_tests.rs`, beside `t7517_a_second_line_on_full_track_gets_none`, on the same `long_line`
fixture. The original runs every 2 minutes, which fills the track. A copy with a 5 minute headway is stepped until the
rates piece is done, and the test shows its headway was lowered by then. The original is deleted and the rest worked out.
A twin gets both edits before any piece runs. Both must have the same headways, trains and save, and two undos must give
back the original's figures. On master the copy should stay lowered and the twin should not; if that doesn't show in 2
runs, stop and report.

Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` once (rates move), no game run, no benchmark.

## Production files

- trainworld/sim/src/track/world/history.rs#put_back_run#blank_rates (blank_rates is new)
- trainworld/sim/src/track/wasm/t1071_tests.rs#t7568_a_quick_second_click_keeps_a_copys_headway (new)
- trainworld/docs/architecture.md

**Open trees.** t7505 also changes history.rs, in `owed_worked` and `trains_read` only, so either can land first. t7617, t7460,
t7596, t7623, t7552 and t7558 don't touch these files. Nothing waits for t7617.

**Estimate:** about 30 minutes for one agent, most of it the full suite. Builder: Gemini Neon.

VERDICT: simplest
