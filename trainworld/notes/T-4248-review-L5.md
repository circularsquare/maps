# T-4248 landing 5, one list from two reviews (Neon and Astra, 12-29), of f6e9580cb

With the flag off both found no change in positions, saves or edits, but for point 11. No double shift found in buildings, kept stops or blueprints. The reviewers only
read the code: check each point, fix the real ones on `claude/t-4248-l5`, each with a test or a line in the seam check.

1. clockSaveOpen.ts:380 and clockMain.ts:1888: opening a second save with the same moved seam sets the anchor back to -180, and `followSeam()` sees no change.
2. coords.ts:27 `groundDist` measures about 40,000 km across 180: passages, bus connections, places, region rules (planned for this landing).
3. blueprintBox.ts:451: a blueprint dragged across 180 moves by the whole world (planned for this landing). `worldStep`.
4. diagram/view.ts:166, 258-268, 563-573: the schematic makes plain anchors and boxes, so stations, water and labels past 180 land a world away.
5. buildingView.ts:31: a click on the far half of a building over 180 misses.
6. clockDemand.ts:678-682, 1635: a bus route is folded after it is kept, so the kept one never matches and is made again at every edit. Fold first, as ferries do.
7. ComplexMap.tsx:79-150: platforms on both sides of 180 don't answer the hover together, and the small map shows empty sea.
8. clockMain.ts:1892 and clock.worker.ts:1282: a map pan that crosses a seam move on its way is dropped until the next pan.
9. seam.rs:243-256: a piece that runs past 180 can cover a gap that was already counted near -180, so a network nearly round the Earth may put its seam on track. Split
   such pieces at 180 before joining.
10. locate.ts:38, 216 and geo.ts:197: "show on the map" for a ferry over the seam zooms out to the whole Earth.
11. clockMain.ts:369, 808 and movePlan.ts:60: ordinary games also walk the blueprint and held rails to fold them. Skip at the usual seam.
12. save.rs:646, seam.rs:261, bus.rs:395: a bus over 180 is saved folded, and without the flag, or in an older game, it reads as nearly round the Earth. Neon thinks saves
    open the same; Astra doesn't. Settle it with a test, together with landing 4's save level.
13. checks/t4248-seam.mjs:191-235: up to 200 changed bytes and missing answers pass. Leave out only the named clock fields, and fail on a missing answer.

One thought from Astra: folding in many separate answers makes a second kind of coordinate every new answer must remember. If one place (where answers leave the worker) can
do it for all, that is better than another fix per answer. Say what you think.
