VERDICT: simplest

1. Simplest model: one data module (`map/facePhrases.ts`), ~40 lines in [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L432-L552), no new setting or save state.
   rule: about one face in 25 rising at a station gets a short speech bubble in a local language matching its mood; exceptions: faces with a rare expression stay silent (keep — avoids sleeping/knocked-out faces talking), at most one talking face per platform at a time (keep — prevents overlapping bubbles), talking faces live 3.5 s instead of 2 s (keep — needed to read), unlisted countries stay silent (keep — avoids wrong languages in multilingual countries like India).
2. edit time ok — only runs on zoom ≥ 14 arrival animations in [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L463-L551), zero work during edits.
3. derived state: `bubble(text)` canvas cache in `Faces` derived from `(text, dpr, loaded font)` — clear it on `tw-fontchange` ([fonts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/fonts.ts#L16), as [labelLayout.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/labelLayout.ts#L129) does) and when `dpr` changes so late Zen Maru Gothic slices or DPI changes don't leave stale bubble widths cached.
4. visible: as asked — matches Anita's 12-08 words in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L398-L400) and follows the existing Faces switch with no new UI controls.
5. limits: ok — no fixed speed/memory stop rule, no removed penalty/rule/test limit, no track rules touched.
6. gaps: two small implementation details to note in the plan:
   - [i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L286) checks `i18n-ignore` only on the literal's own line or the line immediately above it (not a whole-file or block pragma), so each Latin-script row in `facePhrases.ts` needs `// i18n-ignore` (or `facePhrases.ts` added to `SKIP`).
   - Clear the `bubble(text)` cache on `tw-fontchange` and `dpr` change (see #3).
   - Verified clean: only [stationLife.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationLife.ts#L24) imports `faces.ts` (signature unchanged); `countryAt` ([holidays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/holidays.ts#L39-L42)) returns ISO-2 codes matching [faceTones.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faceTones.ts#L35-L49); `tripView.ts` reads `getComputedStyle(map.getContainer()).fontFamily` ([tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L127)); `schematic` is a valid changelog area ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)); `"Faces"` is the bullet under `## Life at stations` ([ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L854-L864)); all worker commands (`npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs`, `play.mjs`, `changelog.py`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L295) and fit the `UI, text, CSS` budget row.

## Goals

No goal id in task head tag (`{L:map-look}`).
goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

## Phrase table & country mapping

**Phrases** (most are natural and spelled right; tweaks to consider):
- **yue**: `好逼啊` → `好逼呀` (more idiomatic Hong Kong Cantonese spelling).
- **pt**: `chegamos!` / `que lotado` are Brazilian (`lotado` is rarely used in Portugal; `quanta gente` works in both BR and PT, though BR-first is fine).
- **ar**: `بهذه السرعة؟` reads stiff/formal MSA; `وصلنا بسرعة!` or `بسرعة!` is more natural while staying pan-Arabic.
- **vi**: mixes Northern `đến rồi!` with Southern `nhanh ghê` / `mãi mới tới`; `tới rồi!` (all Southern) or `mãi mới đến` + `nhanh quá` (pan-Vietnamese) is more consistent.
- **tr**: `nihayet` is fine; `sonunda` is slightly more everyday casual.
- All other rows (`en`, `ja`, `ko`, `zh-Hans`, `zh-TW`, `es`, `fr`, `de`, `it`, `nl`, `pl`, `ru`, `id`, `th`) are natural, idiomatic, and spelled right.

**Countries**:
- **CA (`en, fr`)** and **CH (`de, fr, it`)**: uniform random pick gives 50% French in Toronto/Vancouver and 33% Italian in Zurich/Geneva, which will feel off. Either weight the list (e.g. `["en", "en", "en", "fr"]` for CA, `["de", "de", "de", "fr"]` for CH) or leave CA as `en` / CH as `de, fr` until region-level.
- **BE (`nl, fr`)**: reasonable at country level (Brussels is bilingual; ~60/40 split), same caveat in Flanders/Wallonia.
- **SG (`en`)**: fits well — English is the common transit language.
- **HK, MO (`yue`)**: spot-on.
- **MA (`ar`)**: appropriate (Arabic is the majority spoken language).
- **KZ, UA left out**: right call — avoids showing Russian in Ukraine or Russian-only in Kazakhstan without Ukrainian/Kazakh in the table.

CHECK: PASS WITH FIXES
