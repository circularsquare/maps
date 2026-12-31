# Games saved by 0.5.2.1, opened in 0.6 (2026-12-31)

Scripts and outputs: `artifacts/trainworld/scratch/live-saves/`. 0.5.2.1's WASM is `publish/20261225-120044-v0.5.2.1/dist/assets/sim_bg-QPrpatqZ.wasm`
(-r2 is 0.5.2); 0.6 is 8800's (dbbcc52b7, `wasm-new/`). Older saves were opened in 0.5.2.1, saved there (level 118, `in/*.track`), and that opened in 0.6.
No terrain, water or trips are loaded, as in held-saves.

## The line that stops

- **Repeat:** `node probe.mjs in/w995skpk-r3.track 118 50 rel new` in that folder: 0.5.2.1 runs it, 0.6 says `LinePath`, broken. The source is a player's
  Community save, `scratch/t7363/community/w995skpk-r3.save` (level 41); `cause.mjs`, `where4.mjs`, `card.mjs`, `edit.mjs` print the rest.
- **Line:** id 50, Toyokawa Line local, 6 stops, 7.2 km each way, 2 trains, round trip 26 min. No piece on its way has a player-set direction (`edge_way` 0).
- **Place:** pieces 1109 and 1120 are single tracks. Both join the same track of piece 1112, 49 m of the double main line of lines 34-37 and 60
  (nodes 1129 and 1138, no station). Out, trains run that track its own way; back, they run against it, from one single track to the other.
- **Change:** T-8370 (c20035e68, R121). A run against a track's direction must now have a single track or crossover at exactly one end
  (`Way::Crossed` can't go onto a single: `stubturn.rs` `Way::single`, `ways_hold`, from `validate.rs` `path_runs`). Before, `stubs_use_single` asked for at least one.
  Builds of 12-30 03:06 and earlier run it, from 12-30 08:34 on it breaks. The date and the rule fit; no build of the commit alone was tried.
- **On opening:** `route_broken_lines` (`wasm/mend.rs`, saves below level 133) looks for another way on the track there is and lays nothing. Here there is none, so
  the line stays broken. Nothing about the line is wrong in the file; 118 differs from 41 only in what 0.5.2.1's own opening did (crossover 2507 laid, which isn't the cause).
- **The level 41 file opened straight in 0.6** runs, but badly: the older steps (`relay_detours` below 116, crossovers for old cycles) send it round 55 km a lap
  instead of 14.3, 53 min instead of 26. So a 0.4 game has the same fault in another form, and the card calls it a longer route.
- **What the player sees:** the card names nothing: `openSave` passes an empty list of lines that ran for a 0.5 save (`load_changes([])` gives no row, `load_changes([50])` gives "stopped").
  The line only shows as broken in Issues. Taking out any stop and adding it back, then finishing, runs it again: the game lays a crossover for US$9.9M and the
  round trip is 52.5 min, so it needs twice the trains for the same service. Editing nothing leaves it broken.

**The rule that should hold:** a line that ran in the build that saved it runs after opening, on a way about as long, at no cost; if it can't, the card names it.

Ways to break it, by reading:
1. R121, a stretch against a track between two single tracks, as here: a single line that joins a double line and leaves it again on the same track.
2. R121, the same between two crossovers, or a crossover and a single track.
3. R121, a stretch against a track with neither at its ends (T-8370's level file names it).
4. R123 (T-8418): the only way is over an hour longer than the quickest track. Polska L29 is one; no build or repair helps that line, only the card.
5. Any of these where another way exists but is far longer: it runs, and the player loses trains. `route_broken_lines` has no limit on the length it accepts but R123's.

**Possible fixes:** (a) in `route_broken_lines`, when no way is found or it is much longer, lay the crossover an edit would lay, free, as opening does for older saves; it keeps this line
running, but at 52 min. (b) Let a stored way that breaks only R121 stand until the line is next edited; it keeps 26 min, but the check needs a mark per line, a small old model beside the new one.
(c) Let R121 pass a short stretch between two single tracks (here 49 m); no save step at all, but it changes a rule Anita approved. Whichever: give 0.5 saves the list of lines that ran.
