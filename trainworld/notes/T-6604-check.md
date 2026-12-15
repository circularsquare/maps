VERDICT: simplest
Fixing the interaction between `settle_old_joins` and `mend_one` at its source on the load path ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L247-L311), [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L751-L882)), rather than adding a post-hoc route repair pass, is the simplest model.

2. edit time ok
Only the one-time old-save load path ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L191-L246), [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L751-L882), [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L119-L311)) is in scope; `keeps_mend` is also called by interactive `retry_legacy` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L375)), which is single-line and user-triggered, not part of normal edits, previews, or trials.

3. derived state: none
No new cached or derived state is added; it only fixes how existing stored joins and cycle mending interact on load.

4. visible: as asked
The rewritten plan preserves A1 `link_broken` crossovers (Helsinki days 118/121, Shanghai) and A1/A2 fake-link route updates while restoring the 56 faulty C/D/E lines and their turnback crossovers; no unasked player-visible change or new text.

4b. limits: ok
No fixed speed or memory stop rules are used; route/length checks compare against pre-T-6551 baseline on the 41 held saves (`classes.tsv`), sections 2–4 compare against master's current counts, and no penalty, rule, or test limit is removed.

5. gaps:
- **Ambiguous "master" baseline after T-6551 landed (`a4458a453`):** The plan refers to "master's load" / "master's route" ([T-6604-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6604-plan.md#L8), [L17-L18](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6604-plan.md#L17-L18), [L34-L37](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6604-plan.md#L34-L37)), which now means **pre-T-6551** master (`artifacts/trainworld/scratch/t6604/old.json` / `wasm-old`, baseline `ead7812584be`), whereas sections 2–4 ("Berlin steps 0 faulty, add table 0, passing tracks 37") are post-T-6551 master. Clarify this so the builder does not diff against `HEAD`.
- **Missed callers in Readers table:** `keeps_mend` is also called by interactive `retry_legacy` at [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L375) (outside lines 119–311, tested at [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L272), [L293](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L293), [L322](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L322), [L352](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L352)); `mend_old_cycles` and `relay_load_lines` are called at [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L217) and [L246](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L246) (and [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L119), [L572](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L572)); `conns_old` is also read at [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L171) and [L191](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L191). If the fix changes step order on load, [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L190-L218) belongs in Production files too.
- **Un-named verification scripts in Done when:** Name the scripts for the 41-save comparison (`artifacts/trainworld/scratch/t6604/` e.g. `cmp.mjs`/`xo.mjs`) and sections 2–4 (`artifacts/trainworld/scratch/hotfix0503/`) alongside `held.json` and `classes.tsv`.

6. goal T3 still untrue: T-6604 only repairs T-6551's old-save load regressions; new wider-to-narrower track still fans differently from loaded saves ([T-6604-paths-2026-12-14.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/T-6604-paths-2026-12-14.md#L67-L68)) and legacy turnback ends remain on old saves; held by nobody (T-6604 is the only open `{goal:T3}` task in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L799)).
goals: none further away

CHECK: PASS WITH FIXES
