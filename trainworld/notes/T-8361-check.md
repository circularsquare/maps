VERDICT: simplest
1. Reuses `Icon.star` ([icons.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/icons.tsx#L225)), `tip.ts`'s existing control-char pattern (`\u0014`, unused across `app/src`), and `sprite` in [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L167), moving `open` up one component in [AchievementsView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AchievementsView.tsx#L90-L148) with no parallel system or fallback.
   rule: Every achievement point count is shown as a number followed by a star, the shop opens from the square button beside the total, and the shop previews each hat on three smiling riders; exceptions: none

2. edit time ok
   Pure UI and canvas sprite rendering ([AchievementsView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AchievementsView.tsx), [tip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/tip.ts), [GoalTicks.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/GoalTicks.tsx), [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts)); nothing runs per edit, trial, or preview, and `tip.ts` only rebuilds DOM when `data-tip` changes ([tip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/tip.ts#L268-L273)).

3. derived state: none
   `Points` and `tipPoints` render directly from existing `total`, `unspent`, `price`, `awards`, and `GOAL_POINTS`; `open` is plain UI state moved from `Shop` to `AchievementsView`.

4. visible: as asked
   Matches Anita's request in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L494) (star points icon, `Total 41 ★`, `Unspent 31 ★`, three smiling faces in three tones with long/short hair, square shop button right of total, extra space under title) and leaves out her unfinished "also clicking" sentence ([T-8361-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8361-plan.md#L19)).

5. limits: ok
   No speed/memory stop rule, penalty, test limit, refusal, or track rule is added or loosened.

6. gaps:
   - **`crown` has `hair: true` on master**: [T-8361-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8361-plan.md#L15) lists `crown` among `hats`' `hair: false` entries and says no rider on the map has both. In [shop.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/shop.ts#L45-L49), only `conductor`, `cowboy`, `frog`, and `wizard` have `hair: false`, while `crown` has `hair: true` (`line 49`), and `pickLook` ([faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L140)) spawns map riders with hair under `crown`. Fix step 5: key clipping off `!hat.hair` from `hats` (leaving `crown` unclipped as on the map), or explicitly decide to clip `crown` too (noting it also changes map riders with `crown` + hair).
   - **Screenshot wording**: [T-8361-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8361-plan.md#L27) asks for "one screenshot of the open shop, light, all eight hats on the three faces, with a medal's hover", but `.shop-preview` ([AchievementsView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AchievementsView.tsx#L98-L100)) shows only the one selected `preview` hat on the three faces at a time. Clarify whether to take one panel shot with the hover (and check the other hats in-page or via a composite).
   - **Verified**: `goalTicks.points` is read only by [GoalTicks.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/GoalTicks.tsx#L27) (and exists only in `en.json`/`context.json`); `shop.*` keys are read only by [AchievementsView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AchievementsView.tsx#L33-L146); `GOAL_POINTS[0]` is `1` ([goalRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/goalRules.ts#L10)); notices show no points ([Achievements.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Achievements.tsx#L218-L222)); all commands (`npm run check --prefix trainworld/app`, `venv/Scripts/python.exe trainworld/tools/wiki_build.py`, `node trainworld/checks/gates.mjs --change feature`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L290) and fit the UI budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)).
   - **Collision with `.tw-trees/t8345`**: Comparing [T-8361-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8361-plan.md#L29-L42) with [T-8345-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8345-plan.md#L158-L171), overlap is strictly `en.json`, `context.json`, and `docs/ui-windows.md` (strings and docs only).

## Goals

No goal id in T-8361's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L493)).
goals: none further away

CHECK: PASS WITH FIXES
