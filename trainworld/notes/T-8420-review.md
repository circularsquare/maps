I read the diff over the working tree, not `git show`, because my role bars commands. Lines in changed code are the branch's; the rest are master's. Nothing was run.

**Faults**
1. **FIX, `wasm/turns.rs:1280` (called from `wasm/crossovers.rs:324`).** `earlier_xos` runs `turnbacks_unwanted(own, Some(l))` on every Terminal platform click with unbuilt crossovers, before anyone knows whether a platform lacks a way.
   - It searches ways for every other line whose Terminal ends reach those crossovers. The old cleanup stops once the line itself claims them, but this call leaves that line out.
   - At a Terminal shared by many lines, a player could see slower platform hovers and clicks with nothing missing. I can't size it.
   - Fix: pass only the `end_xos` list, and ask `turnbacks_unwanted` in `lay_afresh` after the check at 1321. Then run the typical and big counts, which the plan requires and the notes say were not done.
2. **Minor, not blocking.** Scene 24 costs US$65.9M to 84.9M depending on click order, so the plan's "no more crossovers than at once" doesn't hold. The plan's cost stop allows this, but tell Anita.

**Answers**
1. **Condition: right.** It needs changed platforms at a Terminal, earlier unbuilt crossovers there, and a platform still without a way. It can't loop: `lay_afresh` calls `lay_edit_used`, never `lay_edit`. Built, hand-drawn and other lines' crossovers are filtered out by `is_blueprint_turnback` and `turnbacks_unwanted`. Crossovers elsewhere must match exactly (1348). One edge: a crossover accepted from an offer with automatic crossovers off counts as the game's own once they are switched on, so it can go while unbuilt.
2. **1 and 6 first:** hover and click both say "No room for a turnback crossover at {station}.", which is misleading, and the line stays as it was. The likely cause is that `turn_tries` (`net/turn_end.rs:222`) only starts from platforms that lack a way, so 2 and 5 never offer their places. Trying with 2 and 5 lit for a moment means a third laying on every refused click, so it isn't small. Accept it: clicking 2 and 5, then the refused one again, works. File a follow-up.
3. **`world/ops.rs:1238, 1252`: this is the root.** The plan compared a new piece with the deleted one that had its number. Both ways of deleting are covered, and split halves stay excluded by `split_new`.
   - **On master:** possible in principle where an edit deletes before it lays: removing a proposed crossover (`turns.rs:1770`) or lengthening a platform over one (`stations.rs:1426`). Normal clicks lay first and clean up after. The builder's tries never showed it.
   - **Existing networks:** stored spreads aren't rewritten, and undo doesn't use this plan. Load repairs do (`mend.rs:151`), but I found none that deletes before laying. A save already bent stays bent.
4. **They agree.** Everything is one batch, so one undo restores it, and the test compares the encoded save. Freed numbers leave `from.own` (1335) and return if the first laying does. Hover and click share the path, and a paused hover isn't remembered. Leaving Edit stops charges only for crossovers the line still uses. Accepted offers pass an empty list, so they never lay twice.
5. **Cost:** 4 percent is shown only for 50 clicks in small scenes. It is unproven on player saves (fault 1).
6. **Rules touched, none reworded:** D1, R93, R63, R25, R33, R36, R102; for the spread change R3, R8, R90; and E32 through the lengthening path.

**Simplicity:** one retry with nothing stored is the simplest model that works. Always laying afresh costs scenes 6, 7, 9 and 27 a crossover more.

VERDICT: FIX 1
