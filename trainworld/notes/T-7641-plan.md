# T-7641 plan: a crossover on imported track crosses only what its track crosses
**Corrected "before" (12-24, orchestrator; replaces proof 2's 157 and 1,838)**: 286 crossings, 1,832 of 1,838 lines running (the six stopped are T-7549's), and the 41 hashes in T-7641.md. After: 0 crossings, the same 1,832 running, the same 41 hashes.
**Rule**: track laid between the tracks of a separated piece is separated too. The mark (`EdgeData.sep`) keeps one owner, the host piece.
A crossover's is read from its host each time crossings are worked out, never stored.
- Why read: storing it needs a write wherever a crossover is laid and a new save step for games already converted. Crossings aren't
  saved. Every load works them out again, so reading clears those games too. No track moves.
- **Correction to T-7641.md's first count.** It counted the 25 crossings that loading adds. 132 more are already in the shipped
  networks that were last built with crossovers. In all **157 crossings in 22 of 41 networks**, and at every one a crossover lies over
  other track: sai 33, mos 29, ber 28, osa 17, hon 9, tyo 7, tor 6, chg fuk lon nyc 3, cho hij par seo shz 2, gua mad nan ned ngo qin 1.

## The change
The function is byte for byte the same in `.tw-trees/r051`, master and `.tw-trees/t7617`, so one patch fits all three. t7617 changes
`find_crossings` further down (from line 569) and a parameter in `crossovers.rs`. Its `crossings.rs` is about adding tracks and has nothing to do
with this. In `sim/src/track/net/derive.rs`, `crossover_pair_exempt` (538), replace line 543 (`let cf = self.host_run(f);`) with:

    let cf = self.host_run(f);
    // A crossover lies between its host's tracks, so what passes over an imported host passes over it too.
    let apart = |p: u32, run: &Option<crate::track::compile::HostRun>| self.edge_sep[p as usize]
        || run.as_ref().is_some_and(|r| r.chain.iter().all(|h| self.edge_sep[h.piece as usize]));
    if apart(e, &ce) && apart(f, &cf) {
        return true;
    }

Seven lines, not compiled yet. Line 557 stays: it is the cheap way out for two plain imported pieces.
Edit time: no new search, both `host_run` calls are already made for these pairs.

## Which pieces
- **A crossover the player adds: same rule.** It lies in the same place whoever laid it. `crossover_single_data` makes both kinds.
- **Turnbacks** are crossovers. **A single joining a double to its tail** runs between its host's tracks, and `host_run` covers it.
- **Passing tracks and added tracks** are more tracks on a piece, and a split or joined piece copies the mark. Nothing to do.
- **The real boundary**: track the player draws (`wasm/draw.rs` 686), flyover legs and pasted copies lie somewhere new and stay unmarked,
  so they cross imported track as now. So does a crossover on the player's own track. Player-laid level crossings stay.
- A crossover crossing its own host's middle tracks is counted elsewhere (`crossover_diamonds`) and stays.

## Docs
- `docs/track-rules.md` R10 never named the imported exception. Old: "Two tracks whose drawn rails cross on one level where their pieces cross without a
  branch make a flat crossing that trains run straight over." New (29 words): "Two tracks whose drawn rails cross on one level where their pieces
  cross without a branch make a flat crossing, except where both are real-network track or its crossovers."
- `docs/track-and-service.md` 6.2, line 1152. Old: "(two edges of an imported real network, `EdgeData.sep`, never make one, T-1751)". New: "(two edges
  of an imported real network, `EdgeData.sep`, or crossovers on them, never make one, T-1751)".
- Changelog, a fix: "Real networks no longer have level crossings where a crossover passes over another line."

## Proof
1. Test `t7641_a_crossover_on_imported_track_crosses_only_drawn_track` in `wasm/diamond_tests.rs` (`add_crossover`, `edge_over`; R10 has five
   tests, so its comment cites docs 6.2): two marked doubles cross where one has a crossover: no crossing. Unmark the other double: they cross.
2. `wasm/real_start_tests.rs`: `measure_starts` also prints flat crossings and hashes each line's path with its stops. Run
   `agent_cargo.py test t6335_real_starts_run --ignored --nocapture` before the edit and after. Before: 157 crossings, all 1,838 lines run. After:
   **0, all 1,838 run, same hashes**. If "before" isn't 157, stop. If any are left, list what crosses and stop.
3. One-off script on `par.save`, tree's WASM: line 11 runs with no wait of kind 5 at Chatelet in `line_delays` (306 s now).
4. `node trainworld/checks/held-saves.mjs --new <tree WASM>`: no line stopped or moved, nothing pinned again. Then the full Rust suite.
- **The one risk**: imported track on a ramp could make the game refuse a crossover until now, and it would be laid after this. Then a line could turn
  elsewhere, and the hashes in 2 show it. If they do, stop and report the lines. There is no smaller part to ship.
- Players will see shorter waits, and some full lines may run more trains on these networks.
**The 302 to 306 s waits**: not a cap but a full crossing. Trains are cut to exactly 100% full, where `capacity.rs` 315 `kingman` gives 19 x 0.2 x 0.67 x 120 s =
304 s for three equal streams of trains. A choice, in docs 6.2. The player's 5:28 fits a full crossing with more streams.
**Hotfix**: yes, the same patch, test and proof on r051.

## Production files
- trainworld/sim/src/track/net/derive.rs#crossover_pair_exempt
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json

## Settled after the check (12-24, orchestrator)
- The new assertion goes into R10's existing test in `diamond_tests.rs` (`t5121_s4_scissors_crossover_diamond_and_parallel_non_crossing`), as its own block; no new test name.
- Run `held-saves.mjs` once on master's WASM first and report both results. Build the tree's WASM before proofs 3 and 4.
- Changelog: `--area track --fix`.
- R10's new wording is with Anita (a-2026-12-24-16). The fix may land first with the docs' 6.2 line; the row changes on her yes.
