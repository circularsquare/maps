I read the code and ran nothing. Both gaps from review 4 are closed, and I found no new fault that needs a fix. Paths are under `trainworld/sim/src/track/`.

**1. Both gaps: closed**
- **A:** `relay_old_ends` (`wasm/saves.rs:406`) runs before both moves (409, 413) and the detour pass (415), so lines only those steps touch get nothing laid. They still reach `light_old_ends` (420).
- **B:** `move_lines_once` records moved lines minus restored ones (`saves.rs:266`). `reroute_against_ways` doesn't go through it, but its lines are recorded when they are laid again (384).
- **Mended first, moved later:** the crossovers were laid for the old platform. If the new one has no way to its pair, `nearest_open` gives the nearest platform with a way, often the old one. At worst a free crossover stays unused.
- **Mended first, then the detour pass:** the new trip is kept only if quicker and shorter, and the line is recorded again.
- **`build_old_returns` now runs after the laying:** harmless. Lines that were built are repaired on built track only, so they have no planned return left to wait for.

**2. Opening twice: stable**
- The same old file takes the same steps in the same order, as the sets are ordered.
- Once saved, the file is at the current level, so every step here is skipped. The lists are stored, nothing is laid again and the card doesn't return.
- The laying goes through no purchase. I didn't check upkeep.

**3. Fewer platforms than before landing 6: no path found**
- Master makes the same moves, lays nothing for the second platform and keeps only the pair. This tree does the same or better.
- One case stays as on master: a line that only moved, with no way to any other platform, ends with one. `light_old_ends` clears its list (`save/migrate_runs.rs:65-68`), so the line shows no reason and the next edit lays nothing. The card speaks only if over half its trains go. The player has to add the platform by hand.

**4. A crossover deleted by hand: not the same as master on opening**
- On master a load repair can bring back only a crossover for the round trip, never one for the second platform. Here it can bring back both, for a repaired line with a Terminal end. With the setting off, that means mended lines only.
- It does match how edits treat a current save. Spots dropped from a proposal are still respected (`wasm/turns.rs:1571`). It happens once per save, so I don't count it, but the report should say "as an edit does", not "as today".

**5. Tests**
- I don't have the builder's report, so I judged each new row against the review 4 code:
  - **No Terminal** (`term` false, `turns_tests.rs:490`): would pass there too. `nearest_open` was already asked only for a missing crossover or no room. It guards review 3's fix.
  - **`check_saved_detours`, on and off** (669): should fail there, because the old order laid for line 0. That depends on its end really lacking a platform, which the test never asserts. One assert on `ends[..].why` before saving would settle it.
  - **`passloop_tests.rs:975`:** would fail there, as moves weren't recorded. It moves a middle stop and checks only the record, not a line end's platforms.
- Two new conditions have no test:
  - The setting-off check at `wasm/mend.rs:226`. The detour case no longer reaches it, since that pass now runs later.
  - The skip for ends the player set (`mend.rs:225`).

**6. Docs**
- `docs/track-and-service.md` matches the code.
- The note's "Other lines ran and get none" is wrong for two groups: lines sent against their track's way (`saves.rs:353`) and broken lines routed after the cut joins (`saves.rs:400`). They didn't run, aren't in `mended`, and get none with the setting off. Master lays none for them either, so only the sentence needs fixing: "Lines routed again on track that is there get none."
- The test comment at `turns_tests.rs:1095-1096` says opening a save doesn't ask the setting. It now does, for lines not mended.

**Simplicity:** laying a second time is needed only because the first mend runs before the joins are stored. Moving that mend would change how every old save opens, so I'd keep this.

None of the wording or test points blocks landing.

VERDICT: PASS
