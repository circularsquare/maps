The plan is buildable as written. All four gaps from the second check are closed, and I found nothing that blocks the launch.

## The four gaps from the second check

1. **The stale "Production files" block is fixed.** Plan lines 51-56 now list only the files this fix touches:
   - `ways.rs#crossover_through`
   - `oneway_tests.rs#t7112_ways_after_an_edit_match_a_reload#t7253_sao_paulo_line2_reaches_its_middle_stop`
   - the fixture
   - the R55 code cell in `track-rules.md` and the "Her saves" section of `test-scenes.md`

   `crossover_shape`, `mend_tests.rs` and the held-save pin removal are gone. `overlap.mjs declarable` (`checks/overlap.mjs:236-252`) drops the two docs, keeps the new fixture as a whole file, and notes the new helper name as left out (it is not on master yet). That is expected.
2. **The test now checks something that is false on master.** Plan line 23 says `edge_way` is 0 for E1744 and E1741 (master gives 1). Plan line 24 says there is no reversal at Santos Dumont, N1049. Both fail on master, and line 27 makes the builder show those failures before changing any code. Line 22 checks the premise: E1745 is stored as way 2 and E1743 as way 1.
3. **The fixture copy is named.** The source file exists at `artifacts\trainworld\feedback\discord\bug-reports\1581360765879713963-1-trainsworld-sao-paulo-day-925.save`. The plan names the target, `checks/fixtures/t7253-sao-paulo-day-925.save`, which is where `load_fixture_save` reads from (`wasm/mend_tests.rs:10-19`). Nothing is there yet, as you'd expect before the build.
4. **The R55 test is named.** It is `t7112_ways_after_an_edit_match_a_reload` (`wasm/oneway_tests.rs:303`), which R55's test list already names (`docs/track-rules.md:71`). The new helper has no `#[test]` mark, so R55 stays at its limit of 5 tests (`checks/track-rules.mjs:9`). The edit check that can fail is in (step 5: E1745 set to automatic and back, then compared with a reload).
   - I checked that step 5 can pass with only the ways.rs change. After a way edit, the ways are worked out again starting from the nodes around the edited piece (`net/derive.rs:152-190`, `ways.rs:499-504`), so E1744 at N1748 gets redone.
   - Everything the test calls exists: `mend_tests::load_fixture_save`, `set_load_level` (`wasm/saves.rs:206`), `edge_way` / `set_edge_oneway` (`wasm/oneway.rs:24`, `:52`), `stubturn_tests::all_ways` (`:76`), `Network::back_path` (`net/paths.rs:299`), `scenes::station_named` (`tests/scenes.rs:110`).
   - The save is in the held-saves list (`checks/held-saves.mjs:311`), so the pin at landing works as written: `agent-tree.mjs finish <tree> --pin "trainsworld-sao-paulo-day-925.save:17" --why "T-7253: one-way branch chords end automatic runs"`.

## Two wording fixes (not blocking; each could make the builder stop by mistake)

- **Plan line 24, "enters N1764 over E1745 or E1743", is not literally true.** Those two chords end at N1743, and the last piece into N1764 is E1720 (appendix, plan line 73). Suggested wording: "passes E1745 or E1743, then E1720, into N1764".
- **Plan line 24 looks the end stops up by name, but the plan spells the names without accents** ("Praca XV"). `station_named` matches the exact string and panics otherwise. Either give the exact names from the save, or use the probe's node ids (N1756, N1769) and check the names as part of the premise.

## The six plan-check questions

VERDICT: simplest. It is one condition in `crossover_through` (`ways.rs:397-418`) that reads the stored `oneway_of` (`ways.rs:29`). Nothing is worked out and then repaired, and `mark_old_branches` is untouched.

VERDICT: edit time ok. It adds one O(1) `oneway_of` read per crossover candidate inside walks that already run. No new scan or loop.

VERDICT: derived state: none.

VERDICT: visible: as asked. Line 2 reaches Teleferico da Providencia from the west again. Elsewhere, automatic single track next to a one-way crossover can come out two-way, which her yes covers (a-2026-12-20-38).

VERDICT: limits: ok. R55 keeps its 5 tests and its wording, and the held save gets an added pin, not a removed one.

VERDICT: gaps: none blocking. All readers are listed and match the code: `flip_reversals`, `past_crossover` → `way_step` → `track_trace` and `run_through`, and `single_junction` (`ways.rs:638-641`). The tests that could move are named with the stop-and-report rule. The done command is set (`agent_cargo.py test --full`, `gates.mjs --change fix`), and the task has no goal tag. The two wording fixes above are worth making before launch.

VERDICT: PASS
