# T-7602 plan: dropping a line within its group doesn't nest groups

By reading only: nothing was built or run. Paths are from `trainworld/`. Lines are master's (12-23); the release tree r051 has the same file.

## Cause (confirmed in the code)

- `app/src/ui/LinesTab.tsx` 624-631 (`plan`): a row dropped on the middle of a line's row at its own level makes a new group of the two (`join: "new"`, `parent` the group they are in).
- When those two are everything the group holds, the new group takes both and the old one keeps only the new group. The next drop does it again: one more shell each time.
- Before T-6897 (aaf6030aa, 12-17) `settle_groups` in the sim removed a group left with one member, so the shell went at once. T-6897 took that out on purpose (Anita: a group may keep a single line).
- The same happens with a group's row dropped on the only line beside it: both are members of the same outer group.

## The rule

**Two rows make a new group only if something else is left beside them.** A drop that would move every member of a group into one new group inside it changes nothing, because the group already holds exactly those rows.

Not a return of `settle_groups`: a group with one line, or one group, that the player made by dragging stays.

## What changes

1. `plan`, the `"with" in to` branch, before the last `return`: when `c && c === from`, take `const n = tree.get(c)`; if `n.lines.length + n.groups.length === 2`, return null. The two members can only be the dragged row and the target, since both sit straight in `c`.
2. Nothing else. The outline while dragging (`marks`) and the drop (`dropLine`) both read `plan`, so the row is not outlined and nothing is sent.
3. `docs/ui-inspectors.md`, "Line groups and dragging": after "the two make a new group there", add: unless they are all the group holds, which changes nothing.

`tree` counts members the filters hide too, which is right: a hidden third line is still beside them.

**Rejected:** refusing it in the sim (`set_group_members`). The Lines tab is the only sender, and the drag needs the answer before the drop, for the outline.

## Production files

- trainworld/app/src/ui/LinesTab.tsx
- trainworld/docs/ui-inspectors.md

## Proof

Typecheck, and one game run with one picture. Three lines:
| Drop | Expected |
|---|---|
| 1 on 2, no group | New group of 1 and 2 (as today) |
| 1 on 2 again | No outline, no edit, the same single group. Today: a second group inside |
| 3 on the group's row, then 1 on 2 | A new group of 1 and 2 beside 3 (as today) |
| Ctrl+Z after the second drop | Undoes the first drop, since the second made no edit |

## What could go wrong

- Someone who wants a group wrapped in another loses this way to make one. They can still drop a second line beside it. Low.
- Shells already in a save stay. The player drags the inner lines onto the outer group's row. Not worth a repair on load.

## Player text

None. One changelog item (fix): dropping a line on the other line of its group no longer puts another group around them.

Size: one landing, about 5 lines.
