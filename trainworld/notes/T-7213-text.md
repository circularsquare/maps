### 1. In-game hover (`trainMove.*`)
- **Proposed:** `Can't move past midnight`
- **Verdict:** **text ok**
- **Why:** Matches the sibling arrow-limit hovers in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2900-L2912) (`trainMove.arrives`, `trainMove.leaves`, `trainMove.close`, `trainMove.closeLine`, `trainMove.far`, `trainMove.circle`) and [TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L24-L32): short fragment, no trailing period ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L39)), states what is in the way without telling the player what to do (example 28 in [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L113)), and matches `stopMarkers.noLoop` (`"Can't loop back here"`, [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2555)). Passes all checks in [llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L481-L502).

### 2. Changelog item
- **Proposed:** `A train moved past midnight no longer runs on the next day: moves now stop at midnight.`
- **Verdict:** **rewrite** -> `fixed trains moved past midnight running on the next day`
- **Why:** Per [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L17-L18), published changelog items are plain lowercase bullets without a trailing period, aiming for ~15 words or fewer, using past tense (`fixed ...`) for fixes (compare the v0.4.7 example `fixed weekend trains sometimes not running after a period's hours were moved`, [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L68)). The draft also uses a two-part colon split ([llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L492-L494)) and repeats the same idea across both halves with "moves" as an awkward subject.

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `trainMove.*` (new) | hover on train-move arrow at midnight limit | new | `Can't move past midnight` | keep |
| changelog item | release notes | new | `fixed trains moved past midnight running on the next day` | changelog-style: lowercase, no period, `fixed ...`, ~15 words; llm-isms: drop two-part colon split |

TEXT: in-game hover ok (`Can't move past midnight`); rewrite changelog item to `fixed trains moved past midnight running on the next day`.
