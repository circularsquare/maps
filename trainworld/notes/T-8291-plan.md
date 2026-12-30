# T-8291 plan: holidays and rush days work the same on the largest networks

**Call made mid-build, 12-30 05:38 (orchestrator, answering t8291's question 1):** Your recommendation is right: code, docs, the filtered test and the check now, and stop there. The Japan save's memory and riders are measured from outside before it lands; the plan's step 1 is not yours any more. Say in your report which function decides the peak, and which kinds of day change on a network past 8,192 stations by reading, so the measuring knows what to look at. Question: "T-8291 plan requires Japan before/after figures and +25% peak stop, but brief forbids figure diff and extra measuring, with Code written stop after one filtered test and check. demand_mem --lines only outputs weekday boardings, no day variants. Should I do code and docs plus filtered rush_days_lean_towards_smaller_places and check now and leave Japan measurement to landing (recommended given budget), or run Japan before edits here and if so how to get day breakdown?"

**What a player sees now.** On a connected network past 8,192 stations: on superholiday rush days the trains' long trips don't lean from big places to small
ones and back; and Holidays has no part of its own on lines and stations, only one Long trips part (T-7842). Bubbles, selections and the trip explorer do lean
and do split there, so the two disagree. Cause: `intercity/pass.rs`, `lean_on = s * s * 4 <= LEAN_OD_BYTES` (`costs.rs`, 256 MB). It guarded a table of every
station by every station. That table is gone (T-1545, notes/T-1169.md "Not done").
**Rule.** Holiday and rush-day loads are worked out for every network, whatever its size. Exceptions: none.
**Change.**
1. Delete `LEAN_OD_BYTES` and `lean_on`. In `pass.rs` the weights' columns (`wcol`), `wl` and `wts` are always there, `mwl` when `windowed`.
2. `r_avg` in `logsum.rs` stays an array of `Option<Loads>`: `exports.rs` reads it and is changed in t8411's tree. Only its comment changes. The comments in
   `pass.rs` that name the limit go too.
3. The app needs no change: `lean_loads` answers with nine blocks and `demandWorkerMarket.ts` adds them as on any network. `allLong` and `splitFilter` stay, for
   figures an older build kept in the browser.
**Stays the same.** Every network under the limit, to the bit. On the largest ones, an ordinary day's trips, riders and fares: the weights only add columns beside the
loads.
**Cost, from the code.** Each destination's walk carries 3 more numbers per station, and each station with trips in hand holds 12 bytes per station (24 in a
window) during the pass. That is what a network of 8,000 stations pays today: with 2,000 in hand (all of Japan, the comment in `pass.rs`) 196 MB at 8,192
stations and 244 MB at 10,171, the largest whole country we hold. It grows with stations, not their square. No edit work: only the calculation in the
background, on networks past the limit.
**Step 1, before the clean-up:** find a network we hold whose market part passes 8,192 stations (whole Japan, notes/T-737.md; Belgrade with bus stops, 8,512,
notes/T-8083-plan.md, may have no market) and run it once natively on master and on the tree with the pass's own `stats` and the counting allocator
(`bin/demand_mem.rs --network`, unchanged). Report both peaks and pass times. If the tree's peak is more than a quarter over master's, stop and report: then
Anita decides, since the limit was there for memory. If none has a market part that big, say so and give the bound above.
**Proof.** `rush_days_lean_towards_smaller_places` and `t7842` pass unchanged. No new test: a network of 8,193 stations is too slow for one, and the branch is
gone. `agent_cargo.py test --full`, typecheck. No game run.
**Docs, strings, changelog.** docs/demand-market.md: the two places naming the limit ("A superholiday's lean and the zone pairs", and the line about a network
"over the station limit" under the holiday share, where only an older build's kept figures remain). docs/ui-inspectors.md "Riders by purpose": drop its last
sentence. No strings. Changelog, demand, `--fix`: "holidays and rush days now show on networks past 8,000 stations".

## After the check (this wins over the steps)
- Step 1 is run with `agent_cargo.py figures --player artifacts/trainworld/t737-japan.save` and its market ids, before and after the change in your own tree; read the peak memory from it, or say how you got it. More than a quarter above master: stop and report.
- Figures move on networks past 8,192 connected stations only, but on more days than the rush days: weekends, days away and the Average day too, since `lean_on` also gates `pair_tour`. Give the shift for the Japan save: all riders, the ten lines that change most, each kind of day. A plain weekday must stay the same.
- `r_avg`'s Options stay for now (T-8411 changes exports.rs); name them in the report as the clean-up left.

## Production files
- `trainworld/sim/src/demand/intercity/pass.rs`
- `trainworld/sim/src/demand/intercity/costs.rs#LEAN_OD_BYTES`
- `trainworld/sim/src/demand/intercity/logsum.rs`
- `trainworld/docs/demand-market.md`
- `trainworld/docs/ui-inspectors.md`
