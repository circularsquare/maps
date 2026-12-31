### Lines to change

- **`demandSheet.lineSchool`** ([en.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8511/trainworld/app/src/i18n/messages/en.json#L933))
  - **As it is:** `Driving a kid counts double, because a parent has to come along`
  - **Proposed:** `Driving a kid feels twice as long, because a parent has to come along`
  - **Rule:** Misleads a player who knows nothing — in a Demand window whose figures are `trips/day`, "counts double" reads as counting as two trips rather than doubling the car's effective time (`car_mul` in [purpose.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8511/trainworld/sim/src/demand/purpose.rs#L106-L107)). "Feels twice as long" matches the game's own Effective time help text (`helpTopic.timeIntro`).

- **`demandSheet.lineNearAbroad`** ([en.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8511/trainworld/app/src/i18n/messages/en.json#L941))
  - **As it is:** `The next towns over, across a border. Most borders mean fewer trips`
  - **Proposed:** `The next towns over, across a border, though most borders mean fewer trips`
  - **Rule:** End punctuation by kind ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L43), [llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L400-L402) P3) and one sentence per message ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L49)) — it is the only line of the twelve with a mid-string period and a second full sentence missing its trailing period.

- **`demandSheet.lineHolidays`** ([en.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8511/trainworld/app/src/i18n/messages/en.json#L944))
  - **As it is:** `The part of all four greens that's for fun, busiest around long holidays`
  - **Proposed:** `The part of the four rows above that's for fun, busiest around long holidays`
  - **Rule:** Avoid colour as a stand-in noun ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L90)) and clarity — "all four greens" is unclear to a player who knows nothing (or is colourblind, or sees School's teal alongside the four green rows). Update its note in [context.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8511/trainworld/app/src/i18n/context.json#L925) if changed.

### Lines that are fine

`demandSheet.title`, `demandSheet.near`, `demandSheet.nearAbroad`, `demandSheet.far`, `demandSheet.farAbroad`, `demandSheet.timeOfDay`, `demandSheet.unit`, `demandSheet.noCity`, `demandSheet.lineErrands`, `demandSheet.lineLeisure`, `demandSheet.lineMedical`, `demandSheet.lineWork`, `demandSheet.lineAttractions`, `demandSheet.lineAirports`, `demandSheet.lineNear`, `demandSheet.lineFar`, `demandSheet.lineFarAbroad` ([en.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8511/trainworld/app/src/i18n/messages/en.json#L925-L943)), and changelog item `t8511-1` ([next.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8511/trainworld/changelog/next.json#L5-L16)).

VERDICT: CHANGE
