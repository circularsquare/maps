VERDICT: simplest
1. Small direct fix (no old system kept beside a new one; `compass` stays only for saved English station names in [stationNames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationNames.ts#L349-L350), per [localization.md](file:///C:/Users/anita/projects/maps/trainworld/docs/localization.md#L97)). Two design notes below on `side` wording and multi-line wait averaging.
   rule: Each junction end is named by the station it leads to or its compass direction in the player's language, with a side tag when two ends share a name, and each route row shows the combined trains, average wait, and crossings of all lines on it; exceptions: station auto-names stay English (saved data, keep), and a line passing the same junction twice in different rows may attach its wait to either row (existing limit, keep).

2. edit time ok
   `junction_info` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L284)) and `parseJunction` ([JunctionInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/JunctionInspector.tsx#L35)) run only while the junction card is open; `search.ts#direction` and `commuterView.ts` are UI-only reads.

3. derived state: translated port names cached in `useClockQuery` state ([JunctionInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/JunctionInspector.tsx#L99), [useClockQuery.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/useClockQuery.ts#L27-L28)), which only re-runs on `[node, w?.version]` and goes stale on a language switch ([localization.md](file:///C:/Users/anita/projects/maps/trainworld/docs/localization.md#L58)). Format port names during render (or include `language.value` in `deps`) instead of inside `parseJunction`.

4. visible: as asked
   Matches T-8100 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L166-L168)); the new side words and shorter `sub` go in Anita's text review list (landing does not wait, [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L34)).

5. limits: ok
   No fixed speed/memory numbers, no removed penalties/refusals, no track rule rows touched.

6. gaps:
   - **`junctionInspector.sub` breaks `checks/i18n.mjs` and runtime if left stale in other languages.** The plan says "`sub` goes stale and shows in English until it is translated" ([T-8100-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8100-plan.md#L44)), which is false: [i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L203) fails with 15 faults (`{ports} is not in the English`) when `en.json` drops `{ports}` while `messages/<lang>.json` still have it, and at runtime the stale translation is still selected without `ports` passed. Fix: `node trainworld/checks/l10n.mjs drop junctionInspector.sub` (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L89)) and re-add the key (or use a new key).
   - **Cached translations in `parseJunction`**: see #3 above.
   - **4+ ends in the same direction collide on `"middle"`**: step 2 ([T-8100-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8100-plan.md#L21-L22)) labels every end between first and last `"middle"`, breaking its own rule ("Two ends never share a name while there is a way to tell them apart").
   - **`search.ts:192` still joins `${hit.city}, ${way}`** in code rather than `tSeries` or a message ([localization.md](file:///C:/Users/anita/projects/maps/trainworld/docs/localization.md#L48)); minor.
   - All other claims verified: `n.ports` has no broken readers, `junction_inspector_and_delay_split` ([blueprint_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#L397)) is extended (no new track test), and `checks/i18n.mjs` is worker-allowed.

## Hardest-look checks

- **Strings vs [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md):**
  - `junctionInspector.sub`: `Level {level}` / `Level {level}, with a flyover` — **keep** (keeps existing wording, drops wrong count, no period; update [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L1345) to drop `ports`).
  - `places.compass`: `east`, `northeast`, `north`, `northwest`, `west`, `southwest`, `south`, `southeast` — **keep** (reused words, now translated).
  - `junctionInspector.endWhich`: `{name} ({which})` — **keep** (same English, lets CJK/RTL localize parentheses).
  - `commuterView.farPlace`: `{distance} {way}` — **keep** (same English, one message per [localization.md](file:///C:/Users/anita/projects/maps/trainworld/docs/localization.md#L36)).
  - `junctionInspector.side`: `north side`, `south side`, `east side`, `west side`, `middle` — plain English, no style violations, **but** see below.
- **Does `"southeast (north side)"` read clearly, or is simpler wording better?**
  - Because `JunctionMap` ([JunctionInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/JunctionInspector.tsx#L60-L95)) has no port labels on the SVG, `"north side"` / `"south side"` helps a player map the row to the top/bottom track on screen. However, pairing a diagonal with a cardinal side (`southeast (north side)` vs `southeast (east side)`) flips arbitrarily near 45° and collides when 4+ ends share a direction (two `"middle"`s). Numbering (`southeast 1`, `southeast 2`, matching [stationNames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationNames.ts#L353)) adds 0 new words and never collides, at the cost of no north/south map cue. If keeping sides, add a numeric fallback for 4+ ends (or number all when > 3).
- **Multi-line row when waits differ a lot:**
  - Train-weighted averaging keeps `"Waiting it saves"` ([JunctionInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/JunctionInspector.tsx#L120-L122)) exact, **but** on a multi-track piece where Line A (12 tph, 0 s wait, crosses nothing) and Line B (4 tph, 60 s wait, crosses branch) share a row, the card will show `[A] [B] ... | 16 | +15s | Crosses ...` — misleadingly attributing a 15 s wait and a crossing to Line A and hiding Line B's 60 s wait. Splitting rows by `(in_port, out_port, res)` (deduping route names in `Crosses`) avoids averaging altogether and shows true waits and crossings per group; if keeping one row per piece-pair, note this tradeoff explicitly.
- **Every other place building a direction in English:**
  - `places.ts#compass` (8-way): `JunctionInspector.tsx:40,43`, `search.ts:213`, `commuterView.ts:1162` (all 3 covered by plan), and `stationNames.ts:349-350` (saved station names; CJK/Korean use [nativeNames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/nativeNames.ts#L128), others intentionally English).
  - `trackShare.ts#compass` (4-way `Bound`, re-exported via `oneTrack.ts:11`): `stationTool.ts:678`, `stopMarkers.ts:1257`, `PlatformPicture.tsx:340`, `StationTimetable.tsx:305`, `StopChip.tsx:39` — **all 5 already translated** via ICU `select` in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2519); `stopCircleLayout.ts:186` is internal only. No other untranslated UI direction builders found.

## Goals

- No goal in T-8100's head tag.
- goals: none further away

## Fixes needed before launch
1. Drop `junctionInspector.sub` from all language files via `l10n.mjs drop` (or use a new key) so `checks/i18n.mjs` and non-English runtimes don't break on removed `{ports}`.
2. Move port-name translation out of `parseJunction` into render (or key `useClockQuery` on `language.value`) so language switches update the open card.
3. Handle 4+ ends with the same direction without duplicate `"middle"` labels (e.g., fall back to numbering when > 3, or number duplicates directly).
4. Decide whether to split `(in_port, out_port)` rows by conflict resource `res` so non-crossing lines aren't blended into a crossing row's wait and `"Crosses"` list.

CHECK: PASS WITH FIXES
