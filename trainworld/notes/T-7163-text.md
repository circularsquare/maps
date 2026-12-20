**text ok**

Checked against [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md), [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L43-L60), and siblings in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2550-L2578):

- **Word choice**: `reverse` matches the word list for changing direction partway along a line ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L61), [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L47-L48)).
- **Sibling match**: Matches the second sentence of `stopMarkers.reverseAt` word-for-word ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2573)): `{tram, select, true {Trams reverse at {name}} other {Trains reverse at {name}}}`.
- **Punctuation & tone**: Plain factual state with no lecture ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L113)), and no trailing period matches the single-line `stopMarkers.*` tags (`noLoopEnd`, `noLoopMiddle`, `busSkip`, `wrongWay`, `reverseAt`).
- **Note**: If the click tag can also fire for an unnamed station or a track end, reuse the same fallback phrasing as `stopMarkers.reverseEnd` / `stopMarkers.reverseSome` ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2572-L2574)): `Trains reverse at the end of the track` / `Trains reverse at a station` (`Trams reverse at a stop`).

TEXT: text ok
