VERDICT: simplest

1. **Simplest model:** Keeping a mod as one HTML string served in a sandboxed iframe (`app/public/mod-box.html`, `sandbox="allow-scripts"`) and routed only through `modBox.ts#answer` -> `bridge.ts#METHODS` remains the simplest model that isolates sign-in/saves and runs inline scripts.
   - rule: A mod page runs in a locked frame with no internet access and can only call the game's fixed bridge methods (read network, rename/recolor) and receive a daily event; exceptions: browsers without Trusted Types run nothing inside the box — keep (Trusted Types is part of the sandbox).

2. edit time ok
   - No per-edit or per-preview work and no world scans ([T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L109)). Only `dayPassed` checks the clock hour while a mod is on, and `answer` rate-limits calls (1 in-flight, 100 ms gap, max 100 queued).

3. derived state: none
   - `METHODS` is exported from [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L816) as the single list.

4. visible: as asked (Landing 1 shows the player nothing).
   - controls: none new.

5. limits: ok
   - No fixed speed or memory stop rules, no removed rules/penalties/test limits, no track rule rows touched. Name cap (80) and line letter cap (12; [LineTitle.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineTitle.tsx#L60-L76) still has no `maxLength`) are new input guards in `answer`.

6. gaps: **Stale places in [T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md) to fix before launching the builder:**
   - **`acorn` is already installed:** [T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L7) says `"It waits for Anita's yes to installing acorn"` and [:79](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L79) still has the `"If Anita says no..."` fallback. Now on master: Anita approved it on 01-01 ([her-words-orch14-2026-12-30.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/her-words-orch14-2026-12-30.md#L530)), and `"acorn": "8.19.2"` is installed in [package.json](file:///C:/Users/anita/projects/maps/trainworld/app/package.json#L24) and [package-lock.json](file:///C:/Users/anita/projects/maps/trainworld/app/package-lock.json#L10). Drop the wait and fallback wording (keep "the builder leaves both alone").
   - **`NOTICE.md` is already updated:** [T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L89) lists `trainworld/tools/opensource/files/NOTICE.md` in `Production files` and [:93](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L93) asks to add a row for `acorn`. Now on master: `| acorn 8 | MIT |` is already at [NOTICE.md](file:///C:/Users/anita/projects/maps/trainworld/tools/opensource/files/NOTICE.md#L137). Remove `NOTICE.md` from `Production files` and line 93.
   - **`ways.mjs` copy instruction in `Done when`:** [T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L3) notes copying `ways.mjs` and `servers.mjs` into the worker's own scratch folder (`artifacts/trainworld/scratch/<tree>/`), but [:99](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L99) still reads as if running `ways.mjs` in place (refused by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L695-L696)). Repeat the copy step in line 99 so a builder doesn't trip the allowlist.
   - **Verified unchanged on master (no reasoning changed):**
     - [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L816-L819): `METHODS` is unchanged (same 9 methods, exact lines 816 and 819).
     - `bridge` readers: [modded.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modded.ts#L16) & [:49](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modded.ts#L49), [reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L646) — all exact matches.
     - CSP & iframes: [index.html](file:///C:/Users/anita/projects/maps/trainworld/app/index.html#L43) still has `script-src 'self' 'wasm-unsafe-eval' https://accounts.google.com; worker-src 'self' blob:`, [worker.js](file:///C:/Users/anita/projects/maps/trainworld/tools/sharepreview/worker.js#L50) still strips it, and `app/src` still has 0 `iframe` references.
     - Deploy & public files: [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L509-L514) copies `app/public/mod-box.html` automatically.
     - Scratch inputs: [box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html), `ways.mjs`, and `servers.mjs` are still present in `artifacts/trainworld/scratch/modsplan/`.
     - Docs & existing mod files: [modding.md](file:///C:/Users/anita/projects/maps/trainworld/docs/modding.md#L1-L43) (no `"Mods that are a web page"` heading yet), [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L202-L204), [NewGame.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/NewGame.tsx#L165-L169) (`MODS_SHOWN = false`).
     - Anita's 01-01 decisions ([her-words-orch14-2026-12-30.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/her-words-orch14-2026-12-30.md#L415-L417)): no internet in v1, file-opened mods (Landing 2 UI; `readPage` in Landing 1 accepts raw HTML files as well as fenced text), and read/draw/rename/normal-price-build mods stay ranked (`moddedWhy`/`markModded` untouched) — all aligned with Landing 1.
     - Worker allowlist & budget: `npm run test:ts --prefix trainworld/app src/game/modPage.test.ts` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210)), `npx tsc --noEmit` ([:853](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L853)), 1 dev-server game run, and `ways.mjs` from the worker's own scratch folder are all allowed and fit the App logic budget.

## Goals

- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L283-L287): `T-3377` has no `{goal:...}` tag in its head.
- goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

CHECK: PASS WITH FIXES
