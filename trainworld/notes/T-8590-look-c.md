### Verdicts on translator questions

- **`trackSheet.local` (`tr` `Normal`, `ru` `Обычный`, `ar` `عادي`)**: **OK in all three.** Paired with `Ekspres` / `Экспресс` / `سريع` on a passing-track diagram, these are the most natural, idiomatic labels for an all-stops/regular train in each language (`Yerel` / `Местный` would sound calqued or narrow).
- **`ca` `Girar cua` (`trackSheet.turnHead`, `trackSheet.turning`)**: **OK.** Slightly colloquial compared to *Retorn* / *Canvi de sentit*, but idiomatic Catalan and already used consistently across [ca.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ca.json) (`routeFault.noTurn`, `stopMarkers.turnOn`, `endWhy.*`, `trackHover.against`).
- **`pl` `blueprint.someTracksTip` word order**: **FIX (SURE).** Fronting `Zwykłe lub dużych prędkości` before `mogą być też tylko niektóre tory` is noticeably awkward in Polish (especially coordinating the adjective `Zwykłe` with the genitive phrase `dużych prędkości` in predicate position before the subject, plus `też tylko`).
- **All: `modesSheet.breakEvenTip` country in parentheses**: **OK.** In `ca`, `pl`, `ru`, and `tr`, ` ({country})` cleanly avoids broken articles, case inflection, or vowel harmony when interpolating a nominative country name. In `ar`, [ar.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ar.json#L2025) actually uses `في {country}` (no parentheses), which also reads naturally.

---

### Faults by language

#### `ca` ([ca.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ca.json))
none

#### `pl` ([pl.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/pl.json))
- **pl** | `blueprint.someTracksTip` ([L308](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/pl.json#L308)) | **SURE**
  - Now: `Zwykłe lub dużych prędkości mogą być też tylko niektóre tory.`
  - Proposed: `Niektóre tory mogą być zwykłe lub dużych prędkości.` (or `Możesz też ustawić tylko niektóre tory jako zwykłe lub dużych prędkości.`)
  - Why: Fronted predicate and `też tylko` make the Polish word order stiff and awkward to parse.

#### `ru` ([ru.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ru.json))
- **ru** | `demandSheet.lineFar` ([L892](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ru.json#L892)) | **SURE**
  - Now: `В другие места, чаще в большие и плотные города`
  - Proposed: `В другие места, чаще в крупные и густонаселённые города`
  - Why: `плотные города` is a literal calque of "dense cities"; Russian uses `густонаселённые города`.

#### `tr` ([tr.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/tr.json))
none

#### `ar` ([ar.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ar.json))
- **ar** | `demandSheet.lineFar` ([L1008](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ar.json#L1008)) | **MAYBE**
  - Now: `إلى أماكن أخرى، وغالباً إلى المدن الكبيرة والكثيفة`
  - Proposed: `إلى أماكن أخرى، وغالباً إلى المدن الكبيرة الكثيفة السكان`
  - Why: `الكثيفة` alone sounds slightly calqued; `الكثيفة السكان` is more natural for "dense cities".
- **ar** | `trackSheet.waypoints` ([L3424](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ar.json#L3424)) | **MAYBE**
  - Now: `...{touch, select, true {أثناء تعديل محطات التوقف، انقر على «{waypoint}» ثم على سكة لإضافة نقطة.} ...`
  - Proposed: `...{touch, select, true {أثناء تعديل محطات التوقف، المس «{waypoint}» ثم المس سكة لإضافة نقطة.} ...`
  - Why: Uses `انقر` ("click") in the `touch` branch instead of `المس` ("tap"), which the rest of `ar.json` uses for touch.

VERDICT: FIX 2
