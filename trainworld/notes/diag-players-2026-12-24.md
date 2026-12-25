# Three player faults without a cause, 2026-12-24

Live is 0.5.1.1 (commit d85d89fc7, its own published WASM); master is the main tree's WASM of 12-24 19:20. Tests ran on a
player's save already on disk (`1585784217147539597-1-trainsworld-rateast-day-379.save`, 48 lines), attached by the first player below.
Scripts and output: `artifacts/trainworld/scratch/diag-1224/`. No game run, no code changed.

## 1. Schedules at zero (1585778745485037669, 1585793463906074637)

**Cause: a schedule lowered by a full track is stored over the player's own, so it stays low when the track is put right.** It comes from
T-7517 (first come, first served), new in 0.5.1.

- `snap_once` (`sim/src/track/world/settle.rs`) writes what runs into the line's headways and trains. Nothing raises them later.
- A line whose stops or route an edit changes, or that was broken, has no place of its own (`FirstCome::new`), so it gets the room left.
  A row with room for less than one train every 4 hours is stored as 0 (`serves`).
- Rows are judged apart, which fits "all or partially". The first player's picture shows it: "none" in red, "Junction near Coney
  Island is full", then "none" in white after the fix.

| Test | Live | Master |
|---|---|---|
| Line Δ on a detour by one track turned wrong, track turned back, one end stop off and on: same route as before | headways 6, 8, 6, 10, 12 min become 64, 18.5, 64, 10, 12 | same |
| Line Δ, another track (edge 1335 or 1114) | no row at 0 found in 130 tries | morning and afternoon at 0, the rest at 57 to 77 min, kept after the route is back |
| All stops of Δ off and on again, a second line taking the room meanwhile, then deleted | 6, 8, 6, 10, 12 min become 15, 19, 15, 21.5, 23 | not run |
| A second line made on the same track | 0 in the morning and afternoon | same |

- **Proven**: the loss for good, on both; rows at 0 on a line that ran, on master; rows at 0 on a new line, on live.
- **Not shown**: a line that already ran going to 0 on live. The code that stores 0 is the same there. Which edit did it for each player is not known.
- **The one-way 0.4 loop (T-7746-saves.md family 1) is not it**, by reading: `one_way_old_loops` copies the rates and puts them back
  (`SavedFleet`) on live and master. Without that, rows would be evened out, not set to 0.
- By reading, a load keeps a train in every row that ran, and switching trains and headways keeps them. Running out of trains was not followed.
- **Master**: not fixed, nothing in `changelog/next.json` is about it.
- **Reach**: anyone who edits a line on busy track. Two reports; probably many who didn't notice, as most rows drop without reaching 0.
- **Fix**: keep what the player last set beside what runs. After any edit, a lowered line asks for it again and gets only free room, so no other
  line loses trains. Medium: one saved field per line, `snap_once`, undo, a save level. It changes T-7517's agreed "lines don't speed up by themselves"
  (T-7568-plan.md weighed and declined it), so it is Anita's call. A smaller version covers only lowerings by a track, stop or route edit.

## 2. A line that ran only after its stops were removed and added (1585793463906074637)

**Likely cause: a line that runs keeps its long way round, even when the short way is open again.** The player's messages from the same day show
lines on "massive detours" in the converted Luxembourg save, and say a new switch didn't help.

- By rule R32 (`docs/track-rules.md`) an edit leaves lines it didn't touch alone. `affected_lines` (`world/impact.rs`) asks a running line
  again only when the edit touches its stops, grows a piece it runs on, or draws a crossover between two tracks it already runs on. A
  switch to track the line does not use is none of these.
- Test: a track turned the wrong way and back. On live 43 of 130 tries sent the line on a detour, and 39 stayed on it with the track right again. The
  case tried on both (Δ, 31.4 km out, 54.9 km back) stays on both.
- One end stop off and on was enough there (back to 31.4 km). Removing every stop does the same, and lowers the schedule as in 1.
- **Proven**: the rule and the test. **Guess**: that this was the player's line. "Doesn't recognise its route" could also be a line that didn't
  run, and the save isn't on disk. A new switch was read, not tested.
- **Master**: not fixed. It can be worse: with one track turned wrong, Δ runs 486 km back on master (edge 1335). On live the same kind of edit
  (edge 1000) stops the line. Not looked into.
- **Reach**: converted 0.4 saves with detours (T-7558: 13 old lines unnamed), and any line once sent around by an edit.
- **Fix**: a running line much longer one way than the other, or sent on a longer way by an edit, is asked again after each track edit, and moves only
  to a quicker way. Small to medium in `affected_lines` (`rederive_ops` already checks "quicker"). It adds a case to R32. With T-7558.

## 3. Mettmann and Viersen (feedback 1798157074)

**Cause: the Mettmann district is in no region at all since 0.5. No calculation will ever fill it.** Our data mistake, not a slow computer.

- 0.4.7.4 had a Mettmann region (`met`, 0.97M trips a day). T-4364 (11-26) retired it into Dusseldorf, and the plan lists it there
  (2.13M people). The Dusseldorf pack was rebuilt from an outline file cached on 10-17 (`data/raw/tier0/germany/dus_kreise.geojson`), named by region and not by what
  it holds (`kreise_boundary`, `pipeline/germany.py`). So the pack still has the old four districts, 1.60M people.
- Measured in the published data (freeze 20261223-183010), residents within 2.5 km: Velbert, Hilden, Langenfeld, Monheim and Mettmann 0, Ratingen 47.
  Dusseldorf 195,533. The newest freeze (20261224-142150) has the same pack.
- So stations there have nobody waiting, local buses are empty, and the name is gone from the top bar.
- **Viersen has its people** (35,390 near the centre). It is called Mönchengladbach since 0.5, so the player may only miss the name. If its
  stations are empty too, that part is not explained.
- **The calculation is slow, not stuck**: the last full result (v5) was finished and shown, the newest waited 133 s to start and had run
  188 s, and a worker reported progress 9 s before. "184 s" is how long ago that worker last spoke. It should finish, by reading.
- **Proven**: the hole, its cause, live and master. **Guess**: that all the player's empty stations are in it.
- **Reach**: everyone with stations in the district, about 0.5M people between Dusseldorf and Wuppertal. One report so far.
- **Other regions**: of 154 removed since 0.4.7.4, Mettmann is the only one whose centre is in no region now. Four more go to a region that doesn't hold
  their centre: hnp (Huangpi, held by Wuhan), cik, pki, lbx (Philippines). Eight living regions' centre points lie in none (sep, kem, kpl, vea, ram, sms, bce, bcs),
  not checked: they may be sea or a neighbour's land. Districts moved between living regions were not checked.
- **Fix now**: delete Dusseldorf's three cached files (`dus_kreise`, `dus_gemeinden`, `zensus2022_100m_dus.npz`), rebuild the pack, join Germany again (63-73 min
  in its last batches), freeze. About 1.5 h of computer time, no app code. It needs a publish.
- **General fix**: name every cached outline after the units in it (germany, england, france, india, china, korea and nigeria reuse one by name; japan partly), and let the freeze refuse a retired region whose centre its successor doesn't hold. Small.

## Where the sources disagree
- T-4364's notes say Dusseldorf becomes 2.08M in one piece; the pack built that day has 1.60M in two.
- The wiki (line capacity) says a line "gets no trains until you run another line less often or add track". It gets none after that either.
