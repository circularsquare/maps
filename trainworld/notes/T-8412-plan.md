# T-8412: fare rows, tool notes and the schematic's rivers without copies

From the scan `code-health-2026-12-30-demand-ui.md`, points 6 to 8. Astra, about 50 minutes, app only.
**Nothing a player sees changes.** No changelog, no strings.

## Change
1. `ui/MoneyTab.tsx`: `RailFareRow`, `BusFareRow` and `FerryFareRow` draw the same row (name, stepper by 0.05, back to the usual value). One `FareMulRow` with label, fare, tip, value, usual value and setter; the three pass their own.
2. `ui/ToolNotes.tsx`: `editing` is a copy of `draftLine`: one goes. The five `stop-edit-head` blocks become one small component. The two nested chains of conditions (`hint`, `simple`) only if a plain function reads shorter; otherwise leave them.
3. `diagram/riverRoute.ts`: `hopPoly` goes, `drawnHops` from thin.ts does it. thin.ts itself isn't touched (T-5987 has it).
4. `diagram/view.ts` `zoneFrame`: the frame comes from what `DiagramGraph` already stores (`origin`, `mid`, `k`); only the box is worked out from the stations.

If the scan is wrong about two pieces being the same, keep both and say what differs.

## Checks
Typecheck, the unit tests of the touched files, gates. One game run, three pictures against master at the same view: the Money tab's fares with rail, bus and ferry rows, the tool note while editing a line's stops, and the schematic of a city with a river. The schematic's picture is the same to the pixel.

## After the check (this wins over the steps)
From T-8412-check.md (simplest, pass with fixes):
- **Step 1** as planned: the three rows are the same to the letter. The three names stay exported, AdvancedFares.tsx uses them.
- **Step 2:** `editing` goes. The five headings differ (`simple` has the class `mode-desc` and no `bus-acts` wrapper; `editing` has no Escape tip and no finish button; `building` has no loop button): one component only if all five stay as they are on screen and it comes out shorter, otherwise leave them.
- **Step 3 waits for T-5987:** riverRoute.ts importing thin.ts makes a circle of three files through sheetLines.ts. Not now.
- **Step 4 is dropped:** the two frames aren't the same (the lowest station of a complex against its middle), the picture would shift by tens of metres.
- No unit tests exist for these files; two pictures are enough (the Money tab, the tool note while editing stops).

## Production files
- `trainworld/app/src/ui/MoneyTab.tsx`
- `trainworld/app/src/ui/ToolNotes.tsx`
