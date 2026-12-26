### Faults found

#### 1. Arabic (`ar`) — `routeFault.detourSwitch`
- **File:** [ar.json](file:///C:/Users/anita/projects/maps/.tw-trees/t7905/trainworld/app/src/i18n/messages/ar.json#L2103)
- **Translation:** `"{vehicle, select, tram {يقطع الترام} other {تقطع القطارات}} {real} من {from} إلى {to}. ستصبح المسافة {short} لو أمكن الانتقال إلى سكة أخرى قرب {station}."`
- **What it says:** "Trams/Trains cover {real} from {from} to {to}. The distance **will become** {short} **if** switching to another track near {station} **were possible**." Mixing future indicative (`ستصبح`, "will become") with the counterfactual conditional particle `لو` + past (`لو أمكن`, "if it were possible") is ungrammatical in standard Arabic.
- **What it should say:** "… It **would be** {short} if they could switch tracks near {station}." (counterfactual apodosis `لكانت` matching `لو أمكن`).
- **Proposed replacement:**
  `"{vehicle, select, tram {يقطع الترام} other {تقطع القطارات}} {real} من {from} إلى {to}. لكانت المسافة {short} لو أمكن الانتقال إلى سكة أخرى قرب {station}."`

#### 2. Polish (`pl`) — `purposes.longWord`
- **File:** [pl.json](file:///C:/Users/anita/projects/maps/.tw-trees/t7905/trainworld/app/src/i18n/messages/pl.json#L1981) (used in [pl.json](file:///C:/Users/anita/projects/maps/.tw-trees/t7905/trainworld/app/src/i18n/messages/pl.json#L3158-L3159) `tripText.tripsAmount` / `tripText.tripsWords`, `tripInspector.periodTip`, `tripInspector.repTip`)
- **Translation:** `"długie trasy"`
- **What it says:** `"long routes"`. In `tripText.tripsAmount` (`"{amount} {words} ({count, plural, ...})"`), this renders `"15 długie trasy (podróży)"` — both the wrong noun (`trasy` = routes, not trips/distance; `purposes.intercity` is `"Długie podróże"`) and broken case agreement (nominative plural `długie trasy` directly after `15`). Even in `tripInspector.periodTip` it reads `"jedna podróż (długie trasy)"` ("one trip (long routes)").
- **What it should say:** A short label for long-distance trips that works cleanly as a parenthetical purpose label (matching `purposes.airportWord` = `"lotnisko"`). Note that the pre-existing `tripText.tripsAmount` in [pl.json](file:///C:/Users/anita/projects/maps/.tw-trees/t7905/trainworld/app/src/i18n/messages/pl.json#L3158) also puts `{words}` before `({count...})`, unlike `pl.json`'s own `tripText.tripsWords` (`podróże ({words})`) and `tripInspector.periodTip` (`jedna podróż ({words})`); fixing `tripText.tripsAmount` to `"{amount} {count, plural, one {podróż} few {podróże} many {podróży} other {podróży}} ({words})"` alongside `purposes.longWord` resolves the count grammar for all purposes.
- **Proposed replacement:**
  `"długi dystans"` (producing `"15 podróży (długi dystans)"` / `"jedna podróż (długi dystans)"` once `tripText.tripsAmount` puts `({words})` after the counted noun).

#### 3. Polish (`pl`) — `savesPanel.backups`
- **File:** [pl.json](file:///C:/Users/anita/projects/maps/.tw-trees/t7905/trainworld/app/src/i18n/messages/pl.json#L2059)
- **Translation:** `"{count, plural, one {# kopię zapasową} few {# kopie zapasowe} many {# kopii zapasowych} other {# kopii zapasowej}}"`
- **What it says:** The `one` branch uses the **accusative** (`1 kopię zapasową`), as if governed by "Delete…". Per [context.json](file:///C:/Users/anita/projects/maps/.tw-trees/t7905/trainworld/app/src/i18n/context.json#L1961), `savesPanel.backups` is used standalone on the button under a saved game card and inside `savesPanel.versionsAndBackups`, never inside a delete question (which uses `savesPanel.allBackups` / `savesPanel.itsBackups`).
- **What it should say:** Nominative singular in the `one` branch (`"1 kopia zapasowa"`).
- **Proposed replacement:**
  `"{count, plural, one {# kopia zapasowa} few {# kopie zapasowe} many {# kopii zapasowych} other {# kopii zapasowej}}"`

#### 4. Russian (`ru`) — `settingsTab.quadByDirection`
- **File:** [ru.json](file:///C:/Users/anita/projects/maps/.tw-trees/t7905/trainworld/app/src/i18n/messages/ru.json#L2266)
- **Translation:** `"Направления AABB по умолчанию для четырёхпутных путей"`
- **What it says:** `"Default AABB directions for four-track tracks"` — `"четырёхпутных путей"` is a tautology (`четырёхпутный` already means "four-track").
- **What it should say:** `"Default AABB directions for four-track sections"` (matching Russian railway usage and avoiding repeating `путь`).
- **Proposed replacement:**
  `"Направления AABB по умолчанию для четырёхпутных участков"`

---

### Note on "inactive" vs. "deactivated" (`zh-Hans`, `zh-TW`, `tr`, `ru`, `pl`)
None of the five languages is unclear or ambiguous because of reusing one word (`停用`/`已停用`, `devre dışı`, `отключён`/`отключена`, `wyłączone`/`wyłączona`):
- **`zh-Hans` / `zh-TW`:** `停用` naturally covers both the action ("deactivate") and the state ("inactive/suspended"); `因经过已停用的城市（{city}）而停用` and `将停用但也服务启用城市的线路：` read clearly and idiomatically.
- **`tr`:** `devre dışı` is standard for both states; `Devre dışı bir şehirden ({city}) geçtiği için devre dışı` is mildly repetitive, not unclear.
- **`ru`:** `Отключаемые линии…` (`citiesBar.alsoServe`) and `Отключена, потому что проходит через отключённый город ({city})` are unambiguous.
- **`pl`:** `Wyłączona, bo przechodzi przez wyłączone miasto ({city})` repeats the participle, but the `bo…` clause makes the cause-and-effect immediately clear.

---

### Summary by language
- ar: 1 fault
- ca: clean
- de: clean
- es: clean
- fr: clean
- id: clean
- it: clean
- ja: clean
- ko: clean
- pl: 2 faults
- pt: clean
- ru: 1 fault
- tr: clean
- zh-Hans: clean
- zh-TW: clean
