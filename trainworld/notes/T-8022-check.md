VERDICT: simplest

1. **Simplest model:** Merging `buys: "trains"` and `vehicle` into `Buys = Vehicle | "construction"` in [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L168-L232) avoids making ~30 track/station callers pass an unused vehicle, while dropping `"train"` defaults on the remaining functions and defaulting `termLabel` ([tripText.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/tripText.ts#L100)) to `"ride"` covers every `vehicle = "train"` default in `app/src` without keeping any old path beside it.
   rule: every panel, hover and refusal names the vehicle the line actually runs; exceptions: none (this refactor changes no player-visible text; three pre-existing wording gaps are held out for Anita's yes).

2. **edit time ok**
   Argument and type changes only in app UI/formatting helpers; no scans, caches, WASM work, or per-edit work added.

3. **derived state: none**
   No cached or duplicated state is introduced.

4. **visible: as asked**
   No player-visible text changes; the three wording changes noticed while planning (`weekendShareAll` money refusal, `today.shortStretch` tutorial hover on bus/boat, and `tripInspector.diffTerm`) are explicitly kept out of this build under "Not asked for" ([T-8022-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8022-plan.md#L64-L67)).

5. **limits: ok**
   No fixed speed/memory numbers, no removed penalties or test limits, no loosened refusals, and no track rule rows added or rewritten.

6. **gaps: none** (one minor note for step 4)
   - Readers: `git grep` across `trainworld/app/src` confirms every caller and line number listed in [T-8022-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8022-plan.md#L39-L51) and confirms no other `vehicle = "train"` defaults exist in `app/src`.
   - Commands and budget: verified statically against [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L210) (`ts_test_form`), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L309) (`i18n.mjs`, `play.mjs`, `gates.mjs`), and [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L17) (`--change refactor`). Could not run `worker_allowlist.py` directly under read-only command rules. The single `play.mjs` run on `player-typical` matches the "App logic" budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118), and `i18n.mjs --no-scan` master result (0 faults on 12-27) matches [T-7674.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7674.md#L6).
   - Minor note for step 4: switching [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L116) from `tram ? "tram" : "train"` to `vehicle` means hovering a bus/boat line's crowding cell in `LinesTab` when `guideVerbose` is true and a short stretch is crowded will pass `"bus"`/`"boat"` into `today.shortStretch` ([today.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L178), rail-only in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2632)), triggering the dev console error in [i18n/index.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/index.ts#L74). On master, [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L276) already does this while `LinesTab.tsx` did not; worth noting so the worker recognizes `today.shortStretch` as the known out-of-scope item rather than a regression.

## Goals

- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L221) (`{L:small-fixes}`).
- **goals: none further away** — no track, line, performance, save, or demand goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is affected, and no refusal is added or changed.

**Worth its size for a player?** Yes — at ~40 lines and ~25–30 minutes with no risk to edit time or saves, it closes the remaining silent `"train"` fallback hole left by T-7674 so future vehicle types (like cable cars) won't quietly show "train" wording in capacity, issues, or crowding.

CHECK: PASS
