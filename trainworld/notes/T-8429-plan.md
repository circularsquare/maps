# T-8429 plan: one city's bad data no longer drops its neighbors' trips

**Call made mid-build, 12-30 08:00 (orchestrator, to t8429):** Good. An Opus review runs beside you; its points come as a message. Your part: gates, the demand crate's full Rust tests (agent_cargo.py test demand), and the loads hash of player-typical with --market against master: the same to the digit. World data's pack check is another task (T-8430); keep out of pipeline/. Then report done.

**Call made mid-build, 12-30 08:01 (orchestrator, answering t8429's question 1):** Skip the figure diff: the landing runs it against master with the save's market, as CLAUDE.md's budget says; my note asked too much. Finish the gates and the demand tests, take the review's points if any come, then report done. Question: "The figures tool requires a comma-separated list after --market and the brief restricts builds to this tree. Can you supply the master loads and market loads hashes and matching market IDs and rounds, or run master alongside me? I suggest the six open city IDs on --player typical with --rounds 3 so both runs exercise its local market."

**Call made mid-build, 12-30 08:02 (orchestrator, to t8429):** The Opus review is in: C:/Users/anita/projects/maps/trainworld/notes/T-8429-review.md, two faults, one fix; check each in the code first. In MarketPacks::add, check the pack against its place's row: zone id, country, landmass (road) and zone count, so (1) a pack whose country or landmass differs no longer fails in build_for and takes the batch with it, and (2) a stale pack holding another town's old number is refused by its zone id instead of replacing that town. A place-to-row index in place of the counts table, not a second table beside it if that can be avoided. The check in build_for stays for direct compositions. Tests: a wrong country and a wrong zone id, each beside a good pack that opens. Correct the old comment at demandWorkerPacks.ts:85. Then gates and the demand tests, and report done; the landing does the figure diff.

From notes/T-8428-diagnosis.md, fix 2 (read "Cause" and "What is lost" there first). When one market pack names a place or zone that isn't there, `build.rs` returns an error for the whole set, so every pack that arrived with it is refused. A game load sends them all together: on 12-30 40 packs that didn't fit cost 275.

**Rule.** A pack that doesn't fit the world is refused alone and named; every other pack opens.

**Steps**
1. `MarketPacks::add` checks each pack when it comes in: its own zone count, and every place and zone its commutes and everyday trips name, against the places the world has. A pack that fails is not kept, and the answer names the pack, the place number and what was wrong.
2. The page gets the list of refused packs and shows and logs each as it does now for one (pack.unreachable, the same message, no new string). The one retry is for the refused pack alone, not for the ones that came with it.
3. The check in `build.rs` ("invalid commute between zones") then can't be reached from packs. Take it out if nothing else can reach it; otherwise leave it and say who can.
4. Commuters to a place the world doesn't have are never left out quietly: the number may belong to another town, and that would hide a wrong match.

**Look at before writing:** packs that arrive later than their neighbor (is a pack checked against places or against packs already there? it must be places); a pack replaced by a newer one; the everyday trips' own arrays; how many times each pack is checked in one load (once).

**Figures** don't change where all packs fit: the loads hash on player-typical with `--market` is the same before and after.

**Test,** in `intercity/tests.rs`: two packs in one call, one naming an unknown place: the good one opens with its trips, the bad one is named. Extend an existing test of a refused pack if there is one.

**Docs.** The sentence on refused packs in the demand docs, if there is one. No strings. Changelog: none, no player has met it. About 40 minutes, Opus review.

## Production files

- `trainworld/sim/src/demand/intercity/build.rs`
- `trainworld/sim/src/demand/intercity/tests.rs`
