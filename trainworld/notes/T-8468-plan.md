# T-8468 plan: wide rivers mostly become bridges

**Call made mid-build, 12-30 15:44 (orchestrator, to t8468):** Opus's review: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8468-T-8468-code-written-20261230153225103162-opus.md. Check each finding against the code first. The orchestrator and the track lead changed the plan for 1 and 2: only drawing goes to 90 m counted (SMALL_WATER_COUNTED). The check on track already laid (net/validate.rs#check_edge) goes back to its old 125 m, SMALL_WATER_M + 2.0 * WATER_STEP, so nothing laid before is refused, left out of a copy or stuck as a blueprint. The doc line about edits getting 20 m goes back to 100 + 25. The plan's 'Dragging, after' figures no longer hold: the note says dragging is as today, up to 156 m drawn. The test changes made for the 110 limit go back to master's, wet_branch included; keep only those the 90 m drawing limit needs. Add one row for the gap the review names: laid flat track counted between 110 and 125 m can still be cut and its blueprint built. 3, in wasm/bridges.rs raise_end: only the water span that reaches the end being lifted is raised, with one row (a 90 to 100 m creek on the piece). If that needs more than a condition or two, leave the case as it is and name it in the report. Also mend the two stale texts the review names (wasm/bridges.rs:31-32, docs/track-and-service.md:843). The tree is rebased onto 97bbc40b5 and its gates pass: don't rebase. Then: the bridge and other filters of the modules you changed, the Rust compile check, WASM, typecheck, gates, edit-work typical and big, and the Harlem picture from the plan (40.8428, -73.9300). Claim cores with --min 2, T-8466 goes first. No full suite, the landing runs it. List each changed setup and expected result, old and new. Report ready to land, with Fate.

**Call made mid-build, 12-30 16:29 (orchestrator, answering t8468's question 1):** The former: the landing agent counts the edits' work (typical and big) after its rebase, on the matching base. Finish the Harlem picture and the gates, then report done, with one line saying the counts are left for the landing. Question: "The requested node trainworld/checks/edit-work.mjs t8468 --saves typical,big failed before counting with agent_cargo.py sim-tree failed, no further error. Master also moved ahead of 97bbc40b5 in five sim files including net/cycle.rs, so edit-work.mjs lines 349-352 will reject this comparison even if the stamp check works. You said do not rebase. Can you run the counts at landing on the matching base or do you want to rebase the tree yourself and resume me for a new WASM build? I recommend the former. I will complete the Harlem picture and gates here."

**Call made mid-build, 12-30 16:46 (orchestrator, answering t8468's question 2):** Yes, one more run for the picture: close the loading card (or wait for it) and have the whole bridge and both banks in view. Question: "The Harlem probe placed a 776.7 m track and verified levels 0 and 1. The first try stopped before the shot on a probe API typo, then the corrected run passed but the screenshot has the Loading city data card covering the river. May I do one extra game run to replace the picture after the loading card closes, with the same track and assertions? I recommend yes as the bridge is obscured."

Track lead, 2026-12-30, the small version. Anita, 12-30: "i think flat water isn't like... something we absolutely have to get right necessarily. idk. is there a simple way to definitely improve it? if not we can maybe just leave it as it was?" No check needed. The full design is in git (348b22dbf), if it ever matters more.

**Changed 12-30 after its review (the orchestrator's call, agreed):** only drawing goes to 90 m counted. The check on laid track stays 100 + 25, since 90 + 20 could refuse a cut near a bank, leave a piece out of a copy, or stop a blueprint from being built. So change 3 and the 20 m in change 4 are off, tests keep master's numbers for laid track, and dragging stays as today (the "Before" column).

**Why it happens:** the game counts a river about 15 m narrower than it is drawn, and 12 to 15 m more or less depending on where the line starts. So a river counted at 100 m can be drawn up to 136.

**Change:** two numbers, no new reading.
1. `params.rs`: `SMALL_WATER_M` stays 100, it is what players read (refusal text, wiki). Beside it `SMALL_WATER_COUNTED` = 90, the most water the game may count, with one comment on why it is lower.
2. `bridge.rs#water` compares with 90 in place of 100.
3. `net/validate.rs#check_edge` allows 90 + 20 in place of 100 + 25. The 20 is what cutting a piece can add, measured below; its comment says so.
4. `docs/track-and-service.md` "Water, bridges and ramps", first bullet: 90 m counted stands for about 100 m drawn, and edits get 20 m. No wiki, string, rule row (R120) or changelog change.

**Tests**, `wasm/bridge_tests.rs`. New rows in `t8272_small_water_is_crossed_flat`, on a pack raster of 25 m cells (`RunMask::pack`), each from five starts 2.3 m apart: a channel of 5 cells (125 m) is never crossed flat (on master some starts are: run it there first), one of 4 cells (100 m) always is.
Approved setup changes, since these bands lose nothing and now count too wide; no expected result changes: `t8272_crossover_in_small_water` 1455..1545 becomes 1462..1538; `wet_branch` host band 1000..1100 becomes 1000..1075 and radius 88 becomes 65, and the long branch calls it with 65 in place of 90; the joint row 1399..1599 becomes 1424..1574, compared with the new number; `an_end_on_track_over_water` 1020..1140 becomes 1030..1125, with its comment. Anything else that changes: stop and report.
Done: `agent_cargo.py test --full`, the typecheck, `edit-work.mjs` typical and big (same work), one picture of flat track drawn at 40.8428, -73.9300 (Harlem, 120 m) as a bridge.

**What stays wrong:** some rivers a bit over 100 m can still be crossed flat, from some clicks and not others: 13 of the 96 wide crossings from at least one start, the widest 126 m. Dragging track is looser than drawing it, up to 138 m. The 409 big, thinly settled regions with 50 m water squares count a river about 30 m narrow, so more gets through there. Flat track already laid on 8800 stays as it is.

**Files:** `sim/src/track/params.rs#SMALL_WATER_M`, `sim/src/track/bridge.rs#water`, `sim/src/track/net/validate.rs#check_edge`, `sim/src/track/wasm/bridge_tests.rs`, `docs/track-and-service.md`, all under `trainworld/`. Astra or Neon, about 30 minutes.

## Measured, kept in case it matters more later

142 crossings straight over the Harlem River, Newtown Creek, the upper Hackensack and the Bronx River mouth: 96 drawn over 100 m, 46 not. Each from 25 starts; a fraction is a crossing allowed from only some of them. Scripts and output: `artifacts/trainworld/scratch/t8468/` and `artifacts/trainworld/scratch/track-lead/t8468/` (`final.py`, `cuts_today.txt`, `cuts_two.txt`, `rules.txt`).

| Flat though drawn over 100 m | Before | After |
|---|---|---|
| Drawing, all four rivers (of 96) | 20.3, widest 136 m | 8.8, widest 126 m |
| Drawing, over 115 m (of 84) | 10.0 | 2.2 |
| Drawing, Harlem (of 43) | 10.0 | 2.4 |
| Dragging, all four rivers (of 96) | 45.6, widest 156 m | 21.0, widest 138 m |
| Dragging, over 115 m (of 84) | 33.6 | 10.6 |
| Dragging, Harlem (of 43) | 30.2 | 10.5 |
| Small water refused flat when drawn (of 46) | 0 | 0.1 (narrowest 89 m) |

- **Why 90:** the count goes in steps of about 12.5 m, so 90 means seven samples. 80 (six) leaves 0.7 wrong but refuses 7 of the 46 small ones, from 83 m.
- **Why 20 for edits:** a line drawn flat, then cut, can count longer. Of 348 lines, straight and slanted, none is refused by one cut or by two near the banks at 110. At 102.5 two cuts could refuse 14 of the 156 drawn flat.
- **The full fix:** reading both ends of a piece, finding each bank to 1 m and adding back what the mask takes off gives 3 wrong drawings and at most 6 wrong edits.
