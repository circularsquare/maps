# T-8284: the price and the edit agree at Al Fanniyah St now

Replaces the plan of the same name written at 253e5262e. **Recommendation: close without code.** Small; nothing to land in 0.6.

**What a player saw.** On the big save, Al Fanniyah St (node 11397) showed a price for Passing tracks, and the click was refused (`SplitPoint`, notes/T-7667.md).
It was one of 4,708 priced stations there. Nobody reported it and no money was lost.

**What happens now (run, master's WASM of 12-31 23:38, save in memory only).**
- Al Fanniyah St: priced 7.5, and the edit goes through. The price took 10 ms, the edit 1.4 s.
- A spread of 763 named places on the same save, in 6 minutes: 611 have a price, and the edit goes through at all 611.
- Not run: the other 5,100 or so named places, and the typical save (510 of 510 agreed in T-7667).

**Why it went away.** Not traced. Cuts and added tracks were rewritten since T-7667 (`net/paths.rs`, `addtrack.rs`, `passing.rs`; 50591bd5c lets a cut stand close to a junction).

**What is still true in the code.** The two can still disagree in principle. `passing_cost` (`wasm/upgrades.rs:291`) prices a station on two or more tracks with
`passing_quote` (`:304-306`), which tests each cut alone and never lays the tracks. The click runs `passing_ops` (`passing.rs:165`), which does.

**The rule that should hold.** A price is shown only where the edit's own plan goes through. The quick sum may work out the amount, never whether it can be done.

**Why not enforce it now.** No station is known to break it, and the cost is real: line crowding asks for the price of every station on a line, and the full question took
46 ms a station when T-3972 took it out. If one turns up again, the change is small:
1. In `passing_cost`, where `passing_quote` is finite, also run `passing_ops(node, false)` and release the ids it took. Refused: NaN, so the button isn't offered.
2. Time `upgradeCosts` for the line with most stations. Over 100 ms more: only the station panel asks the plan, line crowding keeps the quick sum.
3. Tests: `t6554_passing_tracks_keep_old_rails_and_quote_equals_charge` also checks that asking a price leaves the save as it was; `assert_passing_refused` keeps its answers.

**Left out.** `flyover_cost` (`wasm/edits.rs:1357`) answers 0 where the edit is refused, so a junction's panel would say a flyover is free. No such junction is known. It
is one word (`NAN` for `0.0`) plus a blank price in the panel. Do it when that file is open for something else.

**Rules and old saves.** No rule row changes, and no line moves or stops.

## Production files
None if closed. If it comes back:
- `trainworld/sim/src/track/wasm/upgrades.rs`
- `trainworld/docs/track-and-service.md`
