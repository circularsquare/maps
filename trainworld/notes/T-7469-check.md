1.
VERDICT: simplest
Storing `running?: number[]` once in `SaveHeader` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L109-L196)) during the existing `lines_info` read ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L49-L58)) and converting older saves on open removes the v0.4-only card branch ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L840-L844)) without touching Rust or raising the save level. The v0.4 money-record rule remains only as a load-time conversion because v0.4 saves lack the field.

2. edit time ok
`savedLines` reuses the single `a.lines_info()` call that `modelNow` already makes per whole copy ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L56-L58)). Journalled edits ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L112-L120)) and previews do not call it; loads add one linear pass over `lines_info`.

3. derived state: none
`SaveHeader.running` is written at save time (or taken alongside `kept.net` in `modelNow` and replaced with it), never synced on edits, and consumed once during `openSave`/`restart`.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L703-L706) ("Show the same card for every save. Needs text she reviews."). Showing free crossovers and lost passing tracks on early v0.5 saves follows directly from using the same card for every save; unasked extras (clickable line names, per-line reasons) are left out. The open question for pre-update v0.5 saves is flagged for Anita before building.

5. limits: ok
No fixed speed or memory numbers in stop rules; no penalties, rules, refusals, or test limits removed or loosened; 0 track rule rows changed.

6. gaps: two minor inaccuracies in the plan text
- **Stale translations ([T-7469-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7469-plan.md#L92)):** the plan states "Other languages show the English opening line until the next translation batch." On master, [i18n/index.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/index.ts#L62-L64) only falls back to English when a key is `undefined`; because `toolNotes.changesLead` already exists in all 15 non-English locale files, other languages will keep showing their old v0.5 translation until the next translation batch (`checks/i18n.mjs --stale` tracks it without failing `checks/i18n.mjs`).
- **Optional validator ([T-7469-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7469-plan.md#L31)):** [sharedSave.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/sharedSave.ts#L55-L74) (`FIELDS`) must validate `running` as optional (`opt(arr(num))`), not required, so older shared saves without `running` are not refused as `"bad"`.
- **Verified ok:** all readers and owners in Section 3 match master; `docs/architecture.md` ([L866-L867](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L866-L867)) and `save.rs` ([L417](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L417)) confirm no save level file is needed (and [publish.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/publish.md#L21) does disagree); `saveNetKey` ([demandCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L90-L95)) ignores `running`; `forShare`/`copyFromShare` pass it through; `c995` exists in [next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L43) and `track` is a valid area in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58); `acrossLine` ([checks/lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L230)) and `craft` ([checks/t1826-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1826-saves.mjs#L72)) exist, the 2-run stop instruction and master results are present, the budget row (App logic) matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186), and all four done commands plus `changelog.py` and the scratchpad `.mjs` run are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L335).

## Goals
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L703-L706) has no goal tag.
goals: none further away (no new refusal, rollback, or edit-time regression against any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

CHECK: PASS WITH FIXES
