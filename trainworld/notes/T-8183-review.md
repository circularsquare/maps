# T-8183 landing 1: Opus's review (12-29 09:41, of claude/t-8183-b 8a38ca8df)

I read the diff and the base code; nothing was run. `t8183` changed on disk while I read, so I took app code from the diff and `t8179c`.

## Must fix

**1. The new list leaves out planned tracks on built pieces, and the track tool can break on them.**
- **Player action:** on a constructed double, use Add a track (the new one stays blueprint). Plan an island there that pushes the built tracks, then pick the track tool.
- **Cause:** `held_tracks` (`polylines.rs:146-151`) sends only the laid tracks of a piece, so `order` has a hole at the planned track's slot. The overlay filters holes and `trackUnder`'s `forEach` skips them. `layPlan` passes `r.order` raw to `drawnEdge` (`networkEdges.ts:181`), which keeps the hole. Before this diff `layPlan` read only `plan.rails`, which has every track.
- **What they'd see:**
  - **Planned track on the left or in the middle:** `padOf` (`snapIndex.ts:218`) reads an undefined rail and throws while the snap grid is built. The grid is never stored, so it throws again on each hover. The track tool stops snapping everywhere, not only there.
  - **Planned track on the right:** no error, but that track can't be picked. `railHit` sees two rails for three tracks and tells none apart, so hits along the piece carry no track pick.
  - **One built and one planned track** (a passing loop on constructed single): `drawnEdge` returns `order: [0]`. At the piece's end the built track is picked as slot 0 even when it is slot 1, so the new track joins the wrong one.
- **Fix:** send every track of the piece from the sim, and let the overlay skip the planned ones as it already skips unbuilt pieces. Then it really is one list. Add this piece to `clickMap.test.ts`, whose rails are all complete.

**2. Pushed rails are stale between an edit and the next full state.**
- **Player action:** plan, undo, delete or switch off a station, then hover or click with the track tool straight away. The gap is longest on a big save.
- **Cause:** `clickWorld` lays pending patches over the last state so a click acts on the map the edit left. `MapPatch` (`protocolState.ts:743`) carries `movePlanRows` but no held rails, and `buildWorld` (`clickMap.ts:52-69`) updates only the former. `plannedRails` therefore reads the old `heldRails`.
- **What they'd see:**
  - **After undo or delete:** the tool snaps to blue rails that are gone, and can pick the neighbouring track, which is the bug this task fixes.
  - **After placing:** it still picks by the old rails.
  - **After Add a track or a cut on a pushed built piece:** the old rails replace the fresh ones in the patch, with the wrong track count or running over deleted track.
- **Fix:** carry the held patch in `MapPatch` beside `movePlanRows`, and apply it in `buildWorld`.

**3. A single track with a direction picked loses the correction for cut track.**
- **Player action:** pick One way (or Two-way) for single track, then branch partway along planned track beside a planned station.
- **Cause:** `finish_single_way` (`draw.rs:748`) returns `Batch[op, Batch(extra)]`. The new `cuts` in `preview_drawn` looks only at the top level, so it finds no `Op::Split`.
- **What they'd see:** the note's own fault again: previewed from 2.00 m, built from 2.38 m, so the start jumps on the click.
- **Fix:** collect the splits recursively, as `split_parts` does. The test's 1-track rows set no direction, so add one that does.

## Should fix

**4. While any station waits, every hover pays, even far from it.** `in_layout_with_new` returns early only when nothing waits anywhere. Otherwise it collects all pushes and builds Construct's layout on the trial network, even for track on open ground. The trial also displaces the cached layout, so the next read outside it builds it again. The plan promised "elsewhere nothing". Returning `read(self)` when `beside` is empty, before `held_layout`, should fix it: new track that touches no pushed piece reads the same in both layouts.

**5. With Show blueprints off, the track tool snaps to rails the player can't see.** `trackUnder` checks `hidden.blueprints`; `snapMap` and `plannedMap` don't. Planned moves already did this, but it now happens beside every waiting station.

**6. Changelog lines.** I found both in `t8183`'s `next.json`; they are not in the diff.
- "fixed track moved by a blueprint station disappearing when you draw a branch partway along it": the built track never disappeared, only its planned position did. Suggest: "fixed the planned position of track beside a blueprint station disappearing when you draw a branch partway along it".
- "fixed track drawn beside a blueprint station joining where the track is now, not where it will be": not quite true. The placed track already joined at the new place; the pick and the preview were wrong. Suggest: "fixed the track tool previewing from the old place of track that a blueprint station will move, and sometimes picking the wrong track".

## Your questions

1. **One list:** the older copies are gone (`plannedSlotLines`, the per-stroke map, `layPlan`'s own read). The list is incomplete (1). The model is otherwise the simplest one; no redesign needed.
2. **Nothing waiting:** the paths give the same results. The only extra work is one projection per ring and an empty list per world.
3. **Preview, click, Construct:** beyond the accepted 25 cm and track carried on from an end, I found only 3. One suspicion, not traced to a scene: ends already laid again in `held.moved` are keyed by piece end, and `cuts` moves the pushes to the far part but not those ends. A planned piece both pushed and re-eased at its far end could preview wrong when cut. I found nothing that depends on level.
4. **Changes under way:** two waiting stations are safe, since both entries come from the same layout. Undo is right once the state arrives (2). I did not trace the start marker of a drawing whose push changes midway.
5. **App side:** Escape and tool change are safe because the map is chosen per read, and a loaded save resets the list. A click on a rail's old place counts as open ground unless a new rail is in reach. Stale rails after an edit are 2.
6. **Changelog:** see 6.

**Before landing:** the full suite still has one failure (`t6395_a_branch_on_a_station_curve_matches_a_fresh_spread`). The proposed replacement, comparing with the branch constructed first, tests the real rule better than a curve count. It is a changed expected result, so it needs your approval.

VERDICT: FIX 3
