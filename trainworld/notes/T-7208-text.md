Reviewed against [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md), [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L43-L60) ("Player text"), [llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L481-L502) (§6 checks), [localization.md](file:///C:/Users/anita/projects/maps/trainworld/docs/localization.md#L58), and sibling keys in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L363-L405) (`busInspector.*`, `busLayer.brtBlueprint`) and [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2548-L2575) (`stopMarkers.*`).

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `busInspector.skipsUnbuilt` | bus line panel | new | `{count, plural, one {Skips {name} until it is built} other {Skips # BRT stations until they are built}}` | keep — plain, factual, uses "built" for state ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L64)), matches `BRT stations` ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L200)), no period on a status fragment |
| `busInspector.skipsLanes` | bus line panel | new | `{count, plural, one {Skips {name} until this line's BRT lanes are built} other {Skips # BRT stations until this line's BRT lanes are built}}` | wording keep; replace `''` with `'` to match [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L449) and [localization.md](file:///C:/Users/anita/projects/maps/trainworld/docs/localization.md#L58) |
| `stopMarkers.busSkip` | hover on skipped stop | new | `{why, select, station {Buses stop here once the station is built} lanes {Buses stop here once this line's BRT lanes are built} other {Buses stop here once the station and this line's BRT lanes are built}}` | wording keep — info-only tone ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L113)), under 120 chars, no period matching sibling `stopMarkers.*` hovers ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2556)); replace `''` with `'` as above |

Per-string verdict:
1. `busInspector.skipsUnbuilt`: **text ok**.
2. `busInspector.skipsLanes`: **text ok** (use single `'` in `this line's` rather than `''`—both render `'`, but [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json) has zero `''` escapes and uses single `'` inside ICU blocks, e.g. [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L449) and [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2707)).
3. `stopMarkers.busSkip`: **text ok** (same single-`'` note on `this line's`).

All three strings pass the [llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L481-L502) §6 checks (no dashes, AI vocabulary, softeners, negative parallelism, significance tails, interface nouns acting, two-part lines, or hype punctuation).

TEXT: ok (use single `'` in `this line's` for keys 2 and 3 to match en.json)
