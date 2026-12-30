1.
VERDICT: simplest
Storing `look: Look` directly on `Rider` in [OneRider.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/OneRider.tsx#L23-L27) gives the portrait the exact lifetime of the sampled rider with no extra state, cache, or sync effect.
rule: A selected train's Random rider box shows a random head-only rider portrait beside From, To, and Purpose, rolling a new face whenever a new rider is drawn; exceptions: hidden when Faces is turned off in display settings (keep — honours the player's existing Faces toggle).

2. edit time ok
UI-only changes in [OneRider.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/OneRider.tsx), [style.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style.css), and [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts); no edit-path hooks, world scans, or save-wide work.

3. derived state: none
`look` is picked once when constructing `Rider` ([OneRider.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/OneRider.tsx#L52)) and preserved by object spread through purpose correction ([OneRider.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/OneRider.tsx#L65)); no cached or synced copy is introduced.

4. visible: as asked
Matches Anita's request in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L254) (head only, with hat and hair, in a box roughly 3 lines tall to the right of From/To/Purpose).

5. limits: ok
No fixed speed/memory numbers, no removed penalties or refusals, and no track rules touched.

6. gaps: post-T-5266 drift in `faces.ts` (`sprite` signature/size and `pickLook` bought hats), stale line refs, and a refused test command / over-budget browser checklist.
- **`sprite()` signature and size changed in T-5266**: `SPRITE` is now `84` (with `FACE_Y = 55`), not `64` ([faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L38-L39)), and `sprite(look, c = document.createElement("canvas"))` ([faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L167)) already takes a canvas as its 2nd argument, used by [AchievementsView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AchievementsView.tsx#L81-L87). Adding `size` as the 2nd parameter would break that caller; make `size = SPRITE` the 3rd parameter (scaling by `size / SPRITE`) and render `<canvas ref={...} aria-hidden="true" />` directly like [AchievementsView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AchievementsView.tsx#L83-L86).
- **Shop hats need `bought` passed to `pickLook`**: `pickLook(mood, rand, country, bought = [])` ([faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L126)) defaults `bought` to `[]`; [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L505) passes `moneyState.peek()?.bought`. Update Build step 3 (which cites pre-T-5266 `T-5266-plan.md:91`) so `OneRider.tsx` passes `moneyState.peek()?.bought` to `pickLook`.
- **Stale line citations**: [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts) shifted (`35–36` → `38–39`, `78–95` → `81–96`, `122–139` → `126–145`, `161–192` → `167–197`, `486–501` → `485–514`, `580–585` → `582–590`), and [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts) shifted (`81,382` → `83,390`).
- **Worker command allowlist & test budget**: `npm run test:ts` from `trainworld/app` is refused by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L210) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L850-L851); workers run `npm --prefix trainworld/app run check` for typecheck and `npm run test:ts --prefix trainworld/app src/<path>.test.ts` (or `node trainworld/checks/ts-test.mjs` for all TS tests). Also the browser checklist ("all locales ... both themes and 1×/2× screens" plus 8 states) exceeds the `UI, text, CSS` budget (`typecheck + 1 screenshot (about 5 min)` in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)); trim to one browser check/screenshot.
- **Minor**: `## Changelog` omits `--area` ([changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L9)); `stopsById(w)` would also resolve country for bus-line stops (since [TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L151) renders `OneRider` for all vehicles), though `stationsById(w)` + `null` fallback is safe.

## Goals

No goal id is listed in T-8315's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L253)).
goals: none further away

CHECK: PASS WITH FIXES
