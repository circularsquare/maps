VERDICT: simplest
Deleting the `Math.round((w * len[k]) / JOINT_M)` bucket suffix in [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L616) removes the redundant quantized copy of `near` (`L641`) so interior ends on a piece are grouped by `p${s.e}` and joined by `near` alone. Joining by `consecutiveRows` instead would add a second join mechanism beside the geometric one still needed for nodes, branches, and non-`lr` strokes ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1227-L1235)). Step 1's dump safely stops if piece 449 turns out to be a non-bucket cause.

2. edit time ok
Grouping interior ends by `p${s.e}` instead of 0.5 m buckets only widens pairwise `near` checks within one line on one piece ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L642-L654), typically 2–6 ends). No whole-world scan, no cache bypass (`sameStrokes` at [ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L102-L104) does not inspect candidate keys), and no extra per-edit work.

3. derived state: none
`candidates`, `joints`, and `jointAt` are local to `lineSlots` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L611-L655)) and recomputed when a line's strokes or ribbons change.

4. visible: as asked
No new UI, controls, or player text; only removes the sideways jog / I5 drawn gap where two interior stroke ends within 0.5 m straddled a bucket boundary.

4b. limits: ok
No fixed speed or memory stop rules; no penalties, rules, or test limits removed; 0 track rule rows added or rewritten (R39 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L179) and [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L357) already state the rule).

5. gaps: none
- Readers verified by search: `JOINT_M` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L17), `L616`, `L641`), `candidates` (`L611`, `L617`, `L642`), and `joints`/`jointAt`/`keyAt` (`L640-L890`) are all local to `lineSlots`; `drawnJoinBreaks` ([drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L102-L134)) reads stroke ends and band values only.
- Done commands and files exist ([package.json](file:///C:/Users/anita/projects/maps/trainworld/app/package.json#L14-L15), [drawnJoins.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.test.ts), [ribbonSlots.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.test.ts#L1187-L1236)); no new off-by-default setting and no edit-pricing step.
- Minor doc note in Step 3: the drawn-origin `m` offset assertion matches the *second* T-7090 block ([ribbonSlots.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.test.ts#L1212-L1236), `end0.m + 5` vs `startP.m`), whereas the first T-7090 block (`L1187-L1210`) has zero origin offset; the assertion text itself is already clear.

6. No goal tag on T-7295's head line in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L796). (For the related goal L2 in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L29), this plan closes the interior bucket-split gap; other I5 causes remain with tasks such as T-7292.)
goals: none further away

CHECK: PASS
