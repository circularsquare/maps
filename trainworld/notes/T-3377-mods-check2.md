VERDICT: simplest

1. **Simplest model:** Keeping a mod as one HTML string in `app/public/mod-box.html` (`sandbox="allow-scripts"`), mediated only by `modBox.ts#answer` -> `bridge.ts#METHODS`, stored as `{id, name, page, on}` in localStorage, with three static example files plus `for-an-ai.txt`, is the simplest model across all three landings.
   - rule: A pasted or opened HTML mod runs in a locked panel with no internet access and can only read your network and rename or recolor it; exceptions: phones and browsers without Trusted Types hide the Mods section and open no boxes — keep (phones lack panel space; Trusted Types is part of the sandbox).

2. edit time ok
   - No per-edit or per-preview work and no world scans in any of the three landings ([T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L107), [T-8724-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8724-plan.md#L81), [T-8725-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8725-plan.md#L68)). Only one hour check per game hour in `dayPassed` and rate-limited `answer` calls.

3. derived state: none
   - `METHODS` is exported from [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L816) as the single list; open boxes follow the stored switch list in `mods.ts`; `mod-examples.mjs` holds `for-an-ai.txt` to `METHODS`.

4. visible: Landing 1 shows nothing. Landings 2–3 still include the two unasked visible items from check 1 — error text with Copy error ([T-8724-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8724-plan.md#L79)) and the three examples pre-populated in everyone's Settings list ([T-8725-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8725-plan.md#L66)); both plans note the orchestrator kept them, though under `docs/orchestrator.md` unasked visible extras wait for Anita's yes if she hasn't given it.
   - controls: Landing 1 = none new. Landings 2–3 = all matched ([T-8724-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8724-plan.md#L16-L25), [T-8725-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8725-plan.md#L26)) against [SettingsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L41), [AdvancedFares.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/AdvancedFares.tsx#L98), [FeedbackPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/FeedbackPanel.tsx#L1), [NewGame.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/NewGame.tsx#L167-L175), [Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx#L51-L65), and [Guide.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Guide.tsx#L36-L40) (minor note: `.guide-head`/`.guide-x` rules live in `style.css`, not [guide.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/guide.css#L1-L3)). Fold button was cut.

5. limits: ok
   - No fixed speed or memory stop rules, no removed rules/penalties/test limits, no track rule rows touched.

6. gaps:
   - **Landing 1 (`ways.mjs` allowlist):** [T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L97) asks the worker to run `ways.mjs` in `artifacts/trainworld/scratch/modsplan/`, but [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L14) and [:695-696](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L695-L696) restrict `node` to relative paths in the tree or the worker's **own** scratch folder (`artifacts/trainworld/scratch/<tree>/`). Either have the worker copy `ways.mjs`+`servers.mjs` into its own scratch folder or have the orchestrator run `ways.mjs`.
   - **Landing 2 (`Production files`):** Missing `trainworld/docs/code-map.md` if new `game/mods.ts`, `ui/ModsSection.tsx`, `ui/ModPanels.tsx` are listed there (Landing 1 lists `code-map.md` for `modPage.ts`/`modBox.ts`). Everything else verified: [style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L423-L427) owns `--ui` zoom and `html.ui-hidden` (F2), [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L324) mounts map overlays, [SettingsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L237-L251) has Performance, [docs/ui-windows.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-windows.md#L451) has **Modded games**, [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2124) has `newGame.modSize`.
   - **Landing 3 (`Production files`):** Missing `trainworld/checks/landing-checks.mjs` — [T-8725-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8725-plan.md#L24) says `mod-examples.mjs` runs only when `bridge.ts`, `modBox.ts`, `mod-box.html`, or `mods/` change, which is wired in [landing-checks.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/landing-checks.mjs#L90-L130) (not [checks/INDEX.md](file:///C:/Users/anita/projects/maps/trainworld/checks/INDEX.md#L3), which is generated by `python trainworld/tools/checks_index.py`). Also `tools/changelog.py add` ([T-8725-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8725-plan.md#L45)) writes `trainworld/changelog/next.json` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L3-L50)).

## Brief's specific questions

- **Are the gaps from [T-3377-mods-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-check.md) closed?**
  - Yes: `DOMImplementation.createDocument`/`createHTMLDocument` deleted ([box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html#L10)), `worker-src 'none'` and `!window.trustedTypes` stop added ([box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html#L1-L3)), `METHODS.includes` and `<script>` type handling specified ([T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L66-L68)), `NOTICE.md` + `docs/modding.md` heading **"Mods that are a web page"** added to Landing 1 ([T-3377-mods-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-mods-plan.md#L87-L91)), and all new controls in Landings 2–3 matched to existing components.
- **Can a mod still switch the rules off by replacing built-ins (`Array`, `String`, `Reflect`, `Proxy`, `Function.prototype.call`, `Symbol.replace`)?**
  - **Before they are read:** No — `box2.html`'s IIFE runs before `document.write` injects the mod ([box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html#L2-L28)).
  - **After they are read:** No bypass found in [box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html#L5-L20):
    - `Array`: `[ok(n)]` literals have own `0`/`length`; `Reflect.apply` uses indexed `Get`, not `Array.prototype[Symbol.iterator]`.
    - `String`: `ok(n)` uses `'' + n` (coerced once, ignores `window.String`); Trusted Types coerces `createHTML`'s `h` to a primitive `DOMString` in WebIDL; `String.prototype.replace` is locked non-writable/non-configurable ([box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html#L7)).
    - `Reflect` & `Function.prototype.call`: `Reflect.apply` is captured as `apply` ([box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html#L5)) and used everywhere, never `.call`/`.apply`.
    - `Proxy`: `Proxy` as `this` fails native `Document`/`CustomElementRegistry` brand checks; as `n` it is coerced once by `'' + n`.
    - `Symbol.replace` / `exec` / `test`: `Object.freeze(RegExp.prototype)` ([box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html#L6)) freezes all `RegExp.prototype` properties at once, and `tag`/`name` are unreachable closure variables.
  - Note for the Landing 1 builder: capture `performance.now` / `postMessage` / `Map` / `Promise` in the same IIFE before `document.write` when adding `game` and the loop check to `mod-box.html`.
- **Is the list of rules bigger than one general rule would be?**
  - No. [box2.html](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/modsplan/box2.html#L5-L20) already uses both general rules (closed IIFE before the mod + freezing `RegExp.prototype` and locking `String.prototype.replace`) in 16 lines. The remaining deletions (`RTC*`, `DOMParser`, `XSLTProcessor`, `createDocument`, `*HTML` sanitizer methods) and 3 wrappers (`createElement`, `createElementNS`, `CustomElementRegistry.prototype.define`) are separate browser surfaces that bypass Trusted Types or CSP `connect-src 'none'`; no single browser rule covers them all.
- **Are the `Production files` blocks of all three complete?**
  - Landing 1: **Complete** (just fix the `ways.mjs` runner path in Done when).
  - Landing 2: **Complete** except `trainworld/docs/code-map.md` (if `mods.ts`/`ModsSection.tsx`/`ModPanels.tsx` are added there).
  - Landing 3: **Incomplete** — missing `trainworld/checks/landing-checks.mjs` (for the conditional trigger in [T-8725-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8725-plan.md#L24)) and `trainworld/changelog/next.json` (written by `tools/changelog.py add`).

## Goals

- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L296-L306): `T-3377`, `T-8724`, and `T-8725` have no `{goal:...}` tags.
- goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

## Per-plan verdicts

- `T-3377-mods-plan.md` (Landing 1): **CHECK: PASS WITH FIXES** — clarify how `ways.mjs` runs under `worker_allowlist.py` (copy to worker's own scratch folder or orchestrator runs it), and capture loop-check/`game` globals in the pre-mod IIFE.
- `T-8724-plan.md` (Landing 2): **CHECK: PASS WITH FIXES** — add `trainworld/docs/code-map.md` to `Production files` if updated; confirm Anita's yes on the unasked error + Copy error UI if not already given.
- `T-8725-plan.md` (Landing 3): **CHECK: PASS WITH FIXES** — add `trainworld/checks/landing-checks.mjs` (and `trainworld/changelog/next.json`) to `Production files`, regenerate `checks/INDEX.md` via `checks_index.py` instead of hand-editing, and confirm Anita's yes on pre-populating the three examples in everyone's Settings list.

CHECK: PASS WITH FIXES
