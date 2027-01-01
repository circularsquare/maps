### Verdicts on the translator's four questions

- **ja `trackSheet.tphHead`** (`輸送力（片方向の毎時本数）` — [ja.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ja.json#L3105)): **Acceptable, leaning OK (listed as MAYBE below).** Strictly speaking, `輸送力` means passenger carrying capacity while `線路容量` is the exact Japanese railway term for trains-per-hour track throughput. However, the parenthetical `（片方向の毎時本数）` removes any ambiguity, and `ja.json` already uses `輸送力` for track capacity in `guide.trafficNote`, `updates.v03NerfTrams`, and `trackSheet.directions`.
- **zh-Hans / zh-TW `trackSheet.local`** (`慢车` / `慢車` — [zh-Hans.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/zh-Hans.json#L3091), [zh-TW.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/zh-TW.json#L3091)): **Good — keep as is.** `快车`/`慢车` (`快車`/`慢車`) is the standard pair for overtaking diagrams (快慢车越行) and matches `trackSheet.passing` right below it in both files.
- **ko `troubleList.below`** (`{name}, 설정보다 적게 운행` — [ko.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ko.json#L3362)): **Good — keep as is.** The clipped headline style matches `troubleList.crowding` (`{name} 혼잡`), `troubleList.capacity` (`{name}: 수송력의 {pct}%`), and `troubleList.reverses`, and cleanly avoids particle (`은/는`, `이/가`) mismatches on arbitrary line names.
- **id `'crossover'` in `trackSheet.turning`** ([id.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/id.json#L3107)): **Good — keep in English.** It is consistent with every other crossover string in `id.json` (including `{setting}` = `"Bangun crossover otomatis"`, `blueprint.crossoverTrack`, `trackInspector.name`, and `crossovers.*`), and Indonesian railfans commonly use `crossover` directly.

---

### Faults by language

#### ja ([ja.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ja.json))
- **MAYBE** — `ja` / `trackSheet.tphHead` ([L3105](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ja.json#L3105))
  - Now: `輸送力（片方向の毎時本数）`
  - Suggested: `線路容量（片方向の毎時本数）`
  - Why: `輸送力` usually means passenger capacity; `線路容量` is the standard railway term for trains-per-hour track throughput (though `輸送力` is already used elsewhere in `ja.json`).

#### ko ([ko.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ko.json))
- **SURE** — `ko` / `trackSheet.directions` ([L3087](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/ko.json#L3087))
  - Now: `대부분의 선로는 한 방향으로만 달려요. 선로 하나를 양방향으로 설정할 수도 있지만, 그러면 수송력이 줄어요.`
  - Suggested: `대부분의 선로는 한 방향으로만 운행해요. 선로 하나를 양방향으로 설정할 수도 있지만, 그러면 수송력이 줄어요.`
  - Why: Literal calque of English "track runs" — in Korean, tracks (`선로`) don't `달려요` (run); trains do, or the track operates (`운행해요`).

#### zh-Hans ([zh-Hans.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/zh-Hans.json))
none

#### zh-TW ([zh-TW.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/zh-TW.json))
none

#### id ([id.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8590/trainworld/app/src/i18n/messages/id.json))
none

VERDICT: FIX 1
