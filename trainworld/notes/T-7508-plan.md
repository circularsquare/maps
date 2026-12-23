# T-7508: the nine 0.4 lines that still stop after conversion

**Superseded 12-23: what is left (4eg8fxpm L3 and L17, iz9i9rnp L51) is landing 1 of notes/T-7554-plan.md, with its settled part. Nothing below is built.**

**Settled (orchestrator, 12-23), over anything below:**
- Order: landing 2 (S21 L41, the check asks a run only for the stops it serves) first, since it needs nothing unlanded. Landing 1 (the last try without extra platforms) starts once T-7501 and T-7503 are on master.
- C15 L78 to L81: yes, drop the platform 0.4's trains never used. Anita, 12-22: "of course we should just pick one of them that works rather than stop the line".
- S30 L148: compare what was built in 0.4 first. If those stations were never built, the line stays stopped and the conversion card names it with what to construct. Nothing is built for free.
- The check's fixes (notes/T-7508-check.md items 5 and 6) are part of this: R44's text stays as it is, the load rule goes in docs/track-and-service.md, new tests are listed under R44 and not R56, and every other reader of `match_run` is gone through before landing 2 changes it.
- A test scene that doesn't reproduce in 2 runs: stop and say which shape you need.

## Context

Nine lines that ran in 0.4 still stop after T-7500 to T-7503. Anita, 12-22: "make sure not to let any just drop unintentionally", and on places with more than one platform: "of course we should just pick one of them that works rather than stop the line".

- **One rule covers eight of the lines** (C15 L12, L105, L122, L78-L81 and C14 L95).
- **S21 L41** is a separate fault in the line check.
- **S30 L148** doesn't look like a routing fault. It has unbuilt stations and track.

**The rule:** on the load's last try, a line that still has no route gives up the extra platform at a place, never the place itself. A line that was built counts as repaired only if it is still on built track and platforms.

**Simpler model considered:** never add an unreachable platform in the first place. Filling in stops has no reach test, and the route search is the only thing that knows. So one more try at the existing last-try step is simpler than searching during the fill. This is on the edge as an extra step, but it stores nothing and adds no pass over the save.

## Each line

| Line | Cause | Fix | Would the player call it right? |
|---|---|---|---|
| C15 L12, L105 | The return was given an added platform it can't reach: n3774 for n3781 (Fuchu-Hommachi), n10398 for n11027 (Amagasaki). | Drop added platforms | Yes. The stop stays, served outward only. |
| C15 L122 | **Same cause; the brief's "cause not known" is out of date.** n18313 (Geumjeong) was added for n18728 (Sanboncheon-ro), about 15 m away. | Same | Yes, same result |
| C15 L79, L81 | Two platforms of Kosoku Kobe are listed, n13389 and n13434. 0.4's saved route passes only n13434. | Drop n13389 from the list and fill in the runs again | Yes. The place stays, and the return may still use n13389. |
| C15 L78, L80 | Same missed platform, with a second effect. The saved route doesn't match the list, so the fill can't split one-way platforms and puts them in both runs (n13587/n13622; n13611/n13610). | Same. Filling again should split them. | Yes |
| C14 L95 | The repair "worked" by giving the return five unbuilt platforms, so the line has no trains. | Reject that repair, then drop added platforms | Yes, though the return may skip up to five places |
| S21 L41 | Noordeinde (n851) is outward only and Zevenhoven (n853) return only. The check still demands that the return pass n851. | Landing 2 | Yes. Same stops as listed. |
| S30 L148 | Its first two stops, Bau and Tondong, and their track are unbuilt in the converted game. The route didn't change. | See "S30 L148" | Named on the card, if 0.4 also had them unbuilt |

**What the traces show**
- L12, L105 and L122 each ran with added platforms removed, and no other line broke.
- L78-L81 each found a route once the failing stops were dropped run by run. In all four, the outward run kept n13434 and the return kept n13389.
- That was a search result only. The full repair with my exact edit is untested for L78-L81, and L95 is untested.

**L122, what to look at first:** whether n18313 is really gone when the last try starts. Entering the stops again runs the fill, which adds it back, so that test could never have worked. The trace also ran after other lines were repaired, so check next which crossovers it relied on.

## Landing 1: the last try (8 lines)

Build on T-7503, after T-7502 and T-7511/T-7460 land. About 40-60 lines of code plus tests.

1. **Built stays built.** In `keeps_mend` (`wasm/mend.rs:182`), also require `!self.w.was_built(l) || net.line_constructed(l)`. L95's first repair then fails and reaches the last try.
2. **One trimmed attempt.** In `mend_cycles` (`mend.rs:120`), when `mend_one` fails on a `retry` line, make one edit and call `mend_one` once more. If that fails, restore the old `LineData` with `set_line`, as `undo_worse` does (`mend.rs:240`).
   - Tell `mend_cycles` explicitly which lines are retries. `MidRun::UntilClosed` also comes from `relay_load_lines`, so it can't be the signal.
3. **The edit**, a small helper in `runs.rs`:
   - **If the saved outward route misses a duplicate:** remove that stop and fill again with `autofill(.., PathHint::Run0(saved path))`. A duplicate is an unpinned stop serving both ways, where the line lists another platform of the same complex that the route does pass.
   - **Otherwise:** remove every unpinned added platform (`node != serves`) with `drop_stops_where` (`runs.rs:488`).
   - **Never touched:** ends, pinned stops, player one-way stops, exact lines and closed loops. If nothing changes, skip the second search.
   - It must be one or the other. After a duplicate is removed, the fill may add n13389 back for the return, which is the wanted result.

`saves.rs:366-372` already passes the still-failing lines, so `load` should need no change.

**Check before coding**
- n13389 and n13434 are in one complex (`complexes.rs`). If they aren't, stop and report; don't add a distance rule.
- `was_built` is true for L95. If it's false, step 1 never fires.
- `settle_mended` doesn't add a dropped platform back.

**Also changes:** any other old line that still fails gets one more search. Running lines get no trimmed attempt. Step 1 also applies to `relay_load_lines`, where it can only refuse a move onto unbuilt track.

**Rules:** R44 (one sentence for the last try), R33 and R56 (enforced, unchanged). Update the load repair text in `docs/track-and-service.md`, around lines 456-459.

**Tests**
- Add one load test under R44 with two cases: an unreachable added platform, and a listed duplicate the saved route misses.
- Add one load test under R56: a built line never ends up on an unbuilt added platform.
- No existing expected result should change. If one does, stop and report.

## Files of landing 1

- `trainworld/sim/src/track/wasm/mend.rs#keeps_mend`
- `trainworld/sim/src/track/wasm/mend.rs#mend_cycles`
- `trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles`
- `trainworld/sim/src/track/runs.rs#drop_extra_platforms` (new)

## Production files

Landing 2, built first:
- `trainworld/sim/src/track/net/validate.rs#check_run`
- `trainworld/sim/src/track/perdir.rs#legs`

## Landing 2: S21 L41

`check_run` (`net/validate.rs:601`) matches each run against the whole stop list. It excuses only one-way stations and stops in `ones`. `ones_of` leaves out n851 because `can_one_stop` is false for a platform on one track.

- **Fix:** a stop the run doesn't list may be passed by. Put that in one helper beside `legs` (`perdir.rs:239`) and use `match_run_passable`, which already takes such a list.
- **Don't widen `ones_of` or `can_one_stop`.** They also drive the one-way stop buttons and ordinary double-track streets.
- **Other readers:** `stop_ways`, `stop_platforms_built` and the stop dots match the same list. Move the ones that read a single run to the helper, or L41 runs with blank stop dots. List those callers before editing.
- **Rule and test:** R18, with one test where the return takes another track past an outward-only stop.
- **Scope:** this also affects new lines, so run the full Rust suite. About 20-40 lines, plus the callers.

## S30 L148

T-7494's label, "repaired onto track not built", looks wrong: the route was the same before the repair. First compare how 0.4 and master read the stations' built state, with T-7491's `built.py e7bed690be4d 148`.

- **Built in 0.4, unbuilt now:** a save-reading fault. Fix it there as its own landing.
- **Unbuilt in both:** 0.4 ran trains over unbuilt track. Don't build it for free. Name the line on the conversion card through T-7506, with this draft: "Bau and Tondong aren't built yet. Construct them to run this line."

## Verification

1. `agent_cargo.py test --full`, then `agent_cargo.py wasm`.
2. `node trainworld/tools/old-save-survey.mjs`, master build against the tree's:
   - **Target saves:** C15, C14, S21 and S30. Landing 1 should bring back 8 lines and landing 2 one more.
   - **Controls:** C22, S35, C01, C08 and S31. No running line may stop or change its stops.
   - For each recovered line, list the stops served each way. Every place must still be served at least one way.
   - Count the extra searches: at most one per line still failing.
3. `node trainworld/checks/held-saves.mjs --landing`, with master recorded first.
4. `gates.mjs --change fix`, and one changelog fix item per landing.

**Order:** landing 1, landing 2, then S30 L148 by what the comparison shows. That comparison can run now. Similar tasks took agents 47-136 minutes each.

## For Anita

Ask Anita: Four Kobe lines in one old save list two platforms of Kosoku Kobe station, and 0.4's trains only ever used one of them outward. OK to take the unused one off the list so the lines run? The station stays on the line. I'd do it.

Ask Anita: If a line in Kuching, Sarawak ran in 0.4 over stations that were never built, OK to leave it stopped and tell the player to construct them? I'd do that instead of building them for free.

VERDICT: PASS - one last try without the extra platforms covers eight lines; S21 L41 is its own small check fix, and S30 L148 needs its built state compared first.
