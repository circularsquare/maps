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

## Production files
- `trainworld/app/src/ui/MoneyTab.tsx`
- `trainworld/app/src/ui/ToolNotes.tsx`
- `trainworld/app/src/diagram/riverRoute.ts`
- `trainworld/app/src/diagram/view.ts`
