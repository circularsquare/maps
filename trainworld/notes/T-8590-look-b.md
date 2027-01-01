### Verdicts on items the translator was unsure of

- **`es` and `pt` — word for crossover (`cruce de vías` / `cruzamento de vias`)**: Both are poor railway terms on their own (in railway usage, a crossover is *escape* / *cambio de vía* in `es` and *travessão* / *aparelho de mudança de via* in `pt`, whereas *cruce* / *cruzamento* suggests a flat diamond crossing). However, both files use those exact terms consistently across ~15+ keys, including `settingsTab.autoCrossovers` (which is interpolated into `trackSheet.turning` as `{setting}`). **Keep consistent in `trackSheet.turning`** unless renaming crossover globally across the whole file.
- **`es` — `troubleList.below` (`"{name}: pasa menos de lo programado"`)**: **OK.** Idiomatic, clear, and matches the colon pattern of sibling `troubleList.crowding` (`"{name}: va lleno"`).
- **`pt` — `'Parador'` for `trackSheet.local`**: **OK.** [pt.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/pt.json) is Brazilian Portuguese throughout (`trem`, `ônibus`, `bonde`, `baldeação`, `você`), and *Parador* is the authentic Brazilian railway counterpart to *Expresso*.
- **`de` — `'Lokal'` for `trackSheet.local`**: **FIX (SURE).** Standalone *Lokal* means a pub/bar in German, not a local train; use *Regional* (or *Regionalzug*).
- **`fr` — `'Autre temps'` for `effectiveTime.kindHassle`**: **FIX (SURE).** Singular *Autre temps* reads like "another era" / a calque of "Other time"; use *Autre* alongside *Attente* and *En route*.
- **`it` — `'Altro tempo'` for `effectiveTime.kindHassle`**: **FIX (SURE).** *Altro tempo* means "more time" in Italian, not "other/miscellaneous time"; use *Altro* alongside *Attesa* and *In viaggio*.
- **All — `modesSheet.breakEvenTip` putting the country in parentheses**: **OK.** Necessary and natural in `de`, `fr`, `pt`, and `it` because country prepositions/articles depend on grammatical gender/number (which the English `the`-list ICU branches cannot express). Note that [es.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/es.json#L1854) actually uses `en {country}` without parentheses, which also works cleanly in Spanish.

---

### Faults by language

#### `de` ([de.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/de.json))
- **SURE** | `de` | `trackSheet.local` ([L3091](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/de.json#L3091))
  - Now: `Lokal`
  - Suggested: `Regional`
  - Why: Standalone *Lokal* means a pub/bar in German, never a local train.
- **SURE** | `de` | `demandSheet.lineErrands` ([L891](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/de.json#L891))
  - Now: `Erledigungen führen meist zu Läden in der Nähe, einige in große Zentren`
  - Suggested: `Besorgungen führen meist zu Läden in der Nähe, einige in große Zentren`
  - Why: Inconsistent with the rest of the file (`purposes.errands` L2137, `modeBar.purposeErrands` L1845, `effectiveTime.errand` L966 all use *Besorgungen*).
- **SURE** | `de` | `demandSheet.lineFar` ([L892](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/de.json#L892))
  - Now: `An andere Orte, öfter in große, dichte Städte`
  - Suggested: `An andere Orte, öfter in große, dicht besiedelte Städte`
  - Why: *dichte Städte* is unidiomatic/awkward in German for densely populated cities.
- **MAYBE** | `de` | `effectiveTime.kindHassle` ([L977](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/de.json#L977))
  - Now: `Andere Zeit`
  - Suggested: `Sonstige Zeit`
  - Why: *Andere Zeit* sounds like "a different time/era"; *Sonstige Zeit* is natural for a catch-all bucket.
- **MAYBE** | `de` | `blueprint.someTracksTip` ([L288](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/de.json#L288))
  - Now: `Du kannst auch nur einzelne Gleise auf normal oder Schnellfahrgleis stellen.`
  - Suggested: `Du kannst auch nur einzelne Gleise auf normales Gleis oder Schnellfahrgleis stellen.`
  - Why: Slightly rough grammar mixing bare adjective (*normal*) with noun (*Schnellfahrgleis*).

#### `fr` ([fr.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/fr.json))
- **SURE** | `fr` | `effectiveTime.kindHassle` ([L977](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/fr.json#L977))
  - Now: `Autre temps`
  - Suggested: `Autre`
  - Why: Singular *Autre temps* reads like "another era" / a calque of English "Other time".
- **MAYBE** | `fr` | `blueprint.someTracksTip` ([L288](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/fr.json#L288))
  - Now: `Vous pouvez aussi rendre seulement certaines voies classiques ou à grande vitesse.`
  - Suggested: `Vous pouvez aussi passer seulement certaines voies en voie classique ou à grande vitesse.`
  - Why: *rendre ... classiques* is stiff and momentarily ambiguous; *passer ... en voie classique* matches `blueprintPick.toRegular` (L313).

#### `es` ([es.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/es.json))
- **MAYBE** | `es` | `demandSheet.lineErrands` ([L891](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/es.json#L891))
  - Now: `Los recados van sobre todo a tiendas cercanas; unos pocos, a grandes zonas comerciales`
  - Suggested: `Los recados se hacen sobre todo en tiendas cercanas; unos pocos, en grandes zonas comerciales`
  - Why: *Los recados van a...* is a literal calque of English "Errands go to...".
- **MAYBE** | `es` | `effectiveTime.kindHassle` ([L977](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/es.json#L977))
  - Now: `Otro tiempo`
  - Suggested: `Otros`
  - Why: Slightly stiff calque of "Other time" alongside *Espera* and *En camino*.

#### `pt` ([pt.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/pt.json))
- **MAYBE** | `pt` | `effectiveTime.kindHassle` ([L977](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/pt.json#L977))
  - Now: `Outro tempo`
  - Suggested: `Outro`
  - Why: Slightly stiff calque of "Other time" alongside *Espera* and *A caminho*.

#### `it` ([it.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/it.json))
- **SURE** | `it` | `effectiveTime.kindHassle` ([L1045](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/it.json#L1045))
  - Now: `Altro tempo`
  - Suggested: `Altro`
  - Why: *Altro tempo* means "more time" in Italian, not "other/miscellaneous time".

VERDICT: FIX 5
