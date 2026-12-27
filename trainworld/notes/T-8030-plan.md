# T-8030 plan: the Lines tab's drop rules in a file of their own, with tests

Read 12-27 on master (d5069e635). Nothing was run. Paths without a folder are in `trainworld/app/src/ui/`.
**Worth doing, but small, and it doesn't make the code shorter overall**: about 10 lines fewer in the app, about 60 more with the test. If fewer lines is a hard
rule for this task, drop it. `GroupRow` and the pointer code are left out (below).

## Rule
What a drop does is one function of the drag, the rows shown and the group tree. The outline while dragging and the drop itself both use its answer.
Nothing simpler: it is already one function, but it can't be called without drawing the tab. No track rule rows, no goal touched.

## What is true today
- `LinesTab()` is 420 lines. The drop rules in it (`rowsOf`, `dropAt`, `gapOf`, `plan`) are about 65 lines and the marks 14. The other 70 of the finding's
  "160-line planner" are the pointer listeners, which need a page and can't be tested this way.
- `plan` looks things up a second time that the row list already holds: the dragged row's group (`directGroup`, `parentOf`) is its row's `home`, and the
  dragged group's lines (`findGroup`) are its row's item. Using the row removes `findGroup` and those lookups.
- `parentOf` is written twice, in `buildGroupData` and in `LinesTab`.

## Change
1. **New `linesDrag.ts`**, needing no page: `Item` and `buildGroupData` moved from LinesTab (the test then builds rows the way the tab does), one
   `parentOf`, `linesIn`, the row type and `listRows` (items, the closed groups, which members the filters show), `planDrop` and `dropMarks`.
2. `planDrop` takes the drag's id, the row it is over and the part of it, plus the rows, the tree, and the full order **as a function**. It finds the dragged row
   first and returns null when there is none. Its answer holds what today's `Plan` does, plus the row dropped onto, so the marks don't work it out again.
3. `dropMarks` turns that answer into the marked rows and the indent, as today.
4. **LinesTab** keeps the state, the pointer code, `dropLine` (which sends the edits), the rows and the floating bullet. The bullet of a dragged group is
   found in the rows.
5. `docs/code-map.md`: `linesDrag.ts` beside `LinesTab.tsx`. `docs/ui-inspectors.md` "Line groups and dragging" says touch only scrolls; since T-4377 a press held
   0.35 s starts a drag. Fix that clause.

## Where two copies differ today
None that a player meets. One case changes in code only: a group row that leaves the list while it is being dragged. Today the bullet stays, and `plan` fails on the missing group
once the pointer is over a gap (`findGroup(grp)!`). After: no bullet and no marks. By reading, a drag holds the pointer, so nobody is likely to meet it.

## Traps
- The full order sorts every line. It must stay a function called only for a drop into a gap, or each drag frame sorts twice.
- Rows kept from an earlier draw hold that draw's variables (T-7423, `docs/memory-breakdown.md`). Pass values to the new functions; don't add closures to LinesTab.
- The pointer listeners keep the `dropLine` of the draw in which the press began. Keep that.
- "The group holds just these two" counts the whole tree, so a line the filters hide still counts (T-7602).
- Order anchors take the first or last line of an item with hidden members included (`linesIn`), as today.

## Readers (grep, one owner each)
- `buildGroupData`: LinesTab.tsx:291 (type), 513. `Item`: LinesTab only. `parentOf`: LinesTab.tsx:276, 556. `linesIn`: 566, 568, 606, 608, 633.
- `findGroup`: LinesTab.tsx:633, 798. Rows: 593, 603, 737, 801. `plan`: 647, 731.
- `data-drop` rows are also found by `checks/lib/actions.mjs:422`. The attribute doesn't change.
All are owned by `linesDrag.ts` afterwards, but for the drawing.

## Deletes
In LinesTab: `findGroup`, `upFrom`, `parentOf`, `linesIn`, `rowsOf`, `rowListCache` with `getRowList`, `dropAt`, `gapOf`, `plan`, the marks block, `Item`, `buildGroupData`.

## Left out
- **`GroupRow` as a component.** `groupRow` reads about 16 things from the tab (selection, hidden lines, marks, renaming, columns, figures). As a component it takes them all as props,
  which adds lines and changes nothing a test could reach. `LineRow` is one because it skips redraws (T-6999), which a group's summed figures would rarely allow.
- **The pointer code.** StationsTab has a smaller copy (29 lines) of LinesTab's (71). Shared, it would save about 25 lines, but the two differ in ways a player feels: Lines
  drags by touch after a hold and Stations doesn't, Lines splits a row in thirds and Stations in halves, and Lines opens the row pressed when the list re-sorts under
  the click. That is three switches for 25 lines. Not worth it unless Stations is to get touch dragging too.

## What the player will see
Nothing. No strings, no changelog item.

## Edit time and derived state
Nothing per edit. The rows are listed once per draw, as now. Derived state: none.

## Proof
`linesDrag.test.ts`, one table of cases on one small set of lines (two loose lines, a group of three, a group in a group), built with `buildGroupData`. App tests are plain asserts run by
vite-node, as `inspector/stopEdits.test.ts`; there is no Vitest. It must show:
- a line onto a loose line makes a new group; onto a line in another group joins that group; onto a group's row joins it;
- the only two rows of a group, dropped on each other, change nothing; two of three do make a new group, also when a filter hides the third (T-7602);
- a group never goes into itself or a group inside it;
- the gap under a group's last row is inside for its own members and outside for any other row;
- the last member dragged above its group's row leaves the group with the order unchanged;
- a gap that moves a row gives the full order, hidden lines kept in place; a drop where it already stands gives null.

Run `npm run test:ts --prefix trainworld/app -- src/ui/linesDrag.test.ts`, then the typecheck, then one game run: drag a line onto another, drag it out into a gap, one screenshot
mid-drag with the outline. The first case that disagrees with master's `plan` is a report, not a changed expectation. No benchmarks.

## Production files
trainworld/app/src/ui/linesDrag.ts
trainworld/app/src/ui/LinesTab.tsx#Item#buildGroupData#LinesTab#use
trainworld/docs/code-map.md
trainworld/docs/ui-inspectors.md

## Test files
trainworld/app/src/ui/linesDrag.test.ts

## Size and order
App about 10 lines fewer, test about 70 more. 40 minutes, Astra (Sonnet would do as well). **Can start now**, also beside T-8031: `checks/overlap.mjs startable` finds nothing in the
way. T-7827, T-8011, T-8017, T-8016 and T-7916 don't touch LinesTab. Both tasks add to `docs/code-map.md`, on different lines.

VERDICT: simplest
