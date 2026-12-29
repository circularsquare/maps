1. **Simpler model**
VERDICT: simplest
- Storing only `bought?: string[]` (omitted when empty) in the save header and computing `total` and `unspent` from `achievements` + `bought` + one shared shop table in `game/shop.ts` is the simplest model: no stored balance, no transaction history, no old-model path, and nothing to repair after network edits.
- rule: Achievements earn spendable points for this game that you can spend on rider hats in the Achievement shop and return anytime for your points back, with no free hats in sandbox or modded games; exceptions: sandbox has no achievements or shop (keep — matches Anita's words and existing sandbox rule in [clock.worker.ts] and [Achievements.tsx]); repricing an achievement or hat keeps owned hats and floors unspent points at 0 until earned or returned (keep — avoids storing historic prices).

2. **Edit time**
edit time ok
- No track, demand, or whole-save work is added to edits. Shop buy/return mutates a small `Set<string>` in the clock worker and calls `sendMoney()`; `pickLook` in [faces.ts] only runs when a face spawns (at most `MAX_ALIVE = 36`).

3. **Derived state**
derived state: none
- Both counters (`total`, `unspent`) are pure functions of `achievements` and `bought` in one shared `game/shop.ts` helper called by both the clock worker and the UI. The existing sprite cache in [faces.ts] already keys on `lookKey` (including `acc`).

4. **Visible extras**
visible: as asked
- Matches Anita's 12-29 words in [asks-log.jsonl] (spendable points, total and unspent counters, costs 10–50, return for points back, per game, no free hats in sandbox/modded, hats no longer cost money). Note: the 8 per-hat spawn chances (6.25% down to 0.5%, 25% total) were proposed in [asks-log.jsonl] and went unobjected when she approved the drawings at line 3630, though not explicitly confirmed.

5. **Limits**
limits: ok
- No fixed speed/memory numbers, no removed penalties/refusals/test limits, and no track-rule changes.

6. **Gaps**
gaps: five fixes needed before launch
- **Sprite canvas clips 6 of the 8 hats and speech bubbles overlap tall hats:** [faces.ts] uses `SPRITE = 64` with face centre `(32, 36)` ([faces.ts]), leaving only 36 px above `my` and 32 px left/right. Six drawings in [hats.js] extend outside that box (`bunny` and `wizard` reach `y - 49`, clipped by 13+ px; `crown` `y - 40.2`; `cat` `y - 39`; `cowboy` `x ± 33.2` and `y - 37`; `frog` `y - 36.4`). Also [faces.ts] anchors speech-bubble tails at `FACE_R + 10 = 30` sprite px above `my`, stabbing into the taller hats. The plan's file table ([T-5266-plan.md]) must include enlarging `SPRITE` (and adjusting `my`, `SPRITE_SCALE`, and the bubble offset at lines 35–36, 169, 583–585).
- **Save field `bought` vs live 0.5.2.1 and Community copies:** Live 0.5.2.1 *will* refuse T-5266 saves in both `decodeSave` ([saveFile.ts]) and `sharedSave.ts` ([sharedSave.ts]) because master already raised `SAVE_LEVEL` past 0.5.2.1 (e.g. `sim/save-levels/T-8198.level`), and T-5266's own `forShare`/`copyFromShare` ([sharedSave.ts]) keep `bought` once listed in `HEADER_FIELDS` and `FIELDS`. **However**, without adding `sim/save-levels/T-5266.level`, any build at master's current `SAVE_LEVEL` (before T-5266) silently drops `bought` in `sharedSave.ts:115-117` (which the plan notes at [T-5266-plan.md]) and cloud sync's `newerThere` / 409 check ([cloud.ts]) only compares `SAVE_LEVEL`. Add `sim/save-levels/T-5266.level` if `bought` must never be silently dropped by any pre-T-5266 Community copy or cloud sync. Also deduplicate/sanitize `h.bought` into a `Set<string>` on load in [clockSaveOpen.ts].
- **Use `markEdited()`, not bare `saves.dirty = true`, and guard sandbox:** [T-5266-plan.md] says "mark the save dirty", which in [clock.worker.ts] does not set `saves.edited` (unsaved-tab warning in [slots.ts]) or bump `saves.editAt` (cloud sync in [slots.ts]). Explicit player edits (`lineShape`, `drawings`, `sandbox`) call `markEdited()`; the shop handler should too, and should ignore requests when `mode === "sandbox"`.
- **Verified ok (requested checks):**
  - *Repeated Buy clicks:* Safe — the clock worker handles messages sequentially on one thread, checks `!cs.bought.has(item)` and `unspent >= price` against `cs.bought`, mutates once, and ignores already-owned or unaffordable requests.
  - *Nothing else in save or edit history needs to know:* Verified — `saveNetKey` ([demandCache.ts]), `currentZones` ([saveFile.ts]), `drawSummary` ([clockSaveOpen.ts]), and Rust `TrackApi` undo/redo do not read `achievements` or `bought`.
  - *Award counts:* Verified exact — 91 steps (17 tiered + 18 visible firsts + 8 corridors + 1 Europe + 21 nations + 26 crossings), 1,112 total points, 8 hats totaling 205 points and 25% spawn chance (leaving 11% existing accessories untouched).
- **Commands, checks, and test comments:**
  - [T-5266-plan.md] says "Exercise the applicable existing save checks" without naming which check(s) (e.g. `checks/t1826-saves.mjs`) or giving their master result.
  - [T-5266-plan.md] does not name the new TS unit test path(s) (`npm run test:ts --prefix trainworld/app src/<path>.test.ts` per [worker_allowlist.py]) or the docs headings their comments will cite (`docs/ui-windows.md` "Achievements", `docs/ui-map.md` "Faces").
  - Done command: use `npm --prefix trainworld/app run check` from maps root per [worker_allowlist.py]; `wiki_build.py` and `changelog.py add` are allowed. Budget matches the App logic row in [CLAUDE.md].

## Goals

- No goal tag in [TASKS.md] head.
- goals: none further away

CHECK: PASS WITH FIXES
