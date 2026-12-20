VERDICT: simplest
Storing `release` once on the server's share record when shared (`shareGame` in [community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts#L288)) and reading the `v0.4`/`v0.3` series from `row.at` for pre-change shares is the simplest model: nothing in the drawing or share record holds it today, and reading the save header would miss copy-off shares, cost a download, and still be empty for every 0.4 share. Reusing `ReleaseTag` ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L130-L136)) and keeping `shareRelease` beside `releaseOf` in [release.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/release.ts#L33-L38) keeps one owner per rule.

2. edit time ok
Nothing runs on track or network edits, trials, or previews. `runningRelease()` is called once when sharing ([community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts#L288)), and `shareRelease` scans `visibleUpdates()` (~26 entries in [updates.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/updates.ts#L64-L847)) once per opened Community detail.

3. derived state: none
The release is recorded once per rev on the server when shared (replaced/cleared on Share again); the pre-change series fallback is a pure read of `row.at` against `UPDATES`, not stored or repaired state.

4. visible: as asked
Matches Anita's 12-20 ask ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L704-L706)) and the orchestrator's pick: appends the existing saves-menu tag (` · v0.5.0.5`) and reused hovers ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2016-L2017)) to the opened detail's counts line ([Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx#L255)), with no new strings and browse cards untouched.

4b. limits: ok
No fixed speed/memory threshold in the stop rule (compares `ReleaseTag` look against master), no removed penalty/rule/test limit, and 0 track rule rows added or rewritten.

5. gaps: `shonei-server` is outside this workspace (`read_file` denied), so server-side readers (`twRowOf`, `twShare`, `twShareRow`, `commit`, `handleCommunityShare`), line numbers, and `TestCommunityGameTitle` are unverified here; on the app side, importing `ReleaseTag` from [SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L130) into [Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx) introduces a circular import with [SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L34) (`import { CommunityButton, ShareButton } from "./Community"`), which works for a hoisted function but can be avoided by placing `ReleaseTag` in a small shared UI module if preferred.
All app readers match `git grep`: `ReleaseTag` is only called at [SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L105) and [SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L350), `releaseOf` only at [SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L131), `.save-release*` is global via [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L15) → [style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L132-L136), and done commands/budget match [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L182).

6. goals: none further away
No goal tag is on [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L704), and nothing in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true (no refusal added; malformed `release` values are dropped server-side).

CHECK: PASS
