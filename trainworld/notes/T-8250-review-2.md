Read only, nothing run. Paths are under `.tw-trees/t8250/trainworld`. The model (a mark on each stop, one name list) is still the simplest that works. Two faults are left, both small.

**Faults**

1. **"Real station" is skipped when the real station list isn't loaded yet.** `app/src/map/stationNames.ts:308`, `app/src/map/realStations.ts:219-223`
   - The lookup waits for that list only when `kind === null`. A bus stop passes an object, so the list starts loading and "no station" is returned at once.
   - Only the station tool loads the list ahead (`map/tools.ts:231`, `:239`). The bus tool doesn't.
   - A player picks Real station, opens the game and draws a bus line beside a real station. The first stop or stops get a street or neighborhood name and keep it for good. On Cross street, the same happens where no street crosses.
   - A failed download also counts as "no station" (`realStations.ts:114`, `:170`, `:184`). This is old fault 5 again, in the third source.
   - The tree's note says Real station gave Argyle St, Kau Pui Lung and Tai Shek Ku, as Cross street did. This may be why.
   - Fix: wait for the list when naming a bus stop, and leave the stop unnamed if the download failed.

2. **A visible stop near a start that was taken out loses its name on every redraw.** `sim/src/track/bus.rs:1055-1058`
   - This is old fault 1 in one remaining case. With the start taken out (`first_off`), a stop near it is not hidden, and `:1046` rightly says so.
   - The loop still gives that stop's mark to the unused start, because it never checks `new.first_off`. The stop gets a new, empty mark.
   - It needs a stop within 50 m of the start. A plain click does it at about 42-50 m (the click rule measures road length, 1.2 times longer), a Ctrl click at any distance.
   - The player drags the far end and that stop goes blank, then is looked up again. The name differs if the setting changed or the first one came from an old save.
   - Fix: skip the `cut` step for the start when `new.first_off`. Add that redraw to the test.

**Your questions**

1. **The five faults:** 2, 3 and 4 are gone. Fault 1 is gone except for fault 2 above. Fault 5 is gone for street tiles and place lists, but not for real stations (fault 1 above).
2. **Save:** PASS.
   - `LNB1` is written and read by the same slots, and slot 2 follows one rule on both sides. Old saves get marks without the block.
   - A save made during a lookup leaves out the missing names. They are filled in at the next opening, from place lists.
   - Paste never copies bus lines (`wasm/copy.rs:35`), and I found no edit that splits one. A reversed route keeps both end names. Copies share marks until a reload, then hold equal names.
   - Saved names don't change on later openings. An old save opened twice without saving can differ slightly: lines in view go first, and stops within 50 m take the first one's name.
   - An older build refuses the save, as for any new level. Growth is about the name plus 2 bytes a stop, so I estimate 50 KB for 3,000 stops before compression.
3. **Typed names:** PASS. They stay in `LBK1`, are never copied into the stored name, and clearing one shows the stored name.
4. **Idle steps:** PASS by reading, but not measured: the big save has no bus lines.
   - A step is at most 3 stops. It also runs while the player builds, at least once a second (`cellIndex.ts:263`). Nothing runs each frame, and it ends when the list is empty.
   - 3,000 stops take about 1,000 steps. Names go out at every 500 or at the end, so a smaller save shows them all at once.
   - It starts only after the first trips are in, so an old save shows "End" until then, as planned.
   - If a place list fails, nothing is stored and the stop is asked again at the next opening. All 4,950 zones in the registry appear covered (4,952 lists on disk).
   - A new stop whose lookup failed isn't retried in the same session. After reopening it gets a neighborhood name, never a street. That follows the plan, but "tried again later" in the mid-build call could mean more.
5. **Lookups:** no new service, but the tiles are not ours. Street names come from OpenFreeMap (`map/openMapTiles.ts:9`), the source the map and the bus tool already use. Only tile numbers are sent. Place lists and real stations use the game's existing data addresses.
6. **Setting:** PASS. It has the same three choices, starts on Cross street, and is stored and checked beside the other two. On that default, bus stations and ports keep today's order.
7. **Copies:** nothing else works a name out on its own; `useEndNames` and `nameEnd` are gone. "Typed, else stored" is written out in four places (`busLayer.ts:1451`, `BusInspector.tsx:467` and `:472`, `CrowdingPanel.tsx:411`). One helper would do, not counted. I found nothing else to take out.
8. **Merged test:** no case lost. The helper runs first with all its assertions, including the second redraws and the Auto loop save. If it fails, the ring test after it doesn't run. The case in fault 2 was never in it.

VERDICT: FIX 2
