# Triage 2026-12-13: four player reports Anita passed on (read only)

Helper triage1213. Read from code, Discord (discord_reader.py, GETs) and the feedback inbox (feedback.py, GETs).
Pictures were not opened. No save from any of the four players. Repeats checked in notes/repeats.md and ARCHIVE.md:
none of the four is a repeat.

## 1. Ridership-share achievements (Edison; T-6413, same task, rewrite it)

Found: a real bug, beta only. `app/src/game/achievements.ts` `demandFiguresOf`, line 501:

    const built = builtCitiesOf(w.w).keys();

`.keys()` gives a one-pass iterator. The first use (`[...built]`, line 504, for Trips a day) uses it up, so the later
loops `for (const id of built)` (line 549: city shares, the bus/tram/ferry boardings and the corridor places; line 579:
country and Europe shares) see no cities at all. Introduced by T-4607 (commit 55bed1270, 11-28), which replaced a
`Set`. Live v0.4.7.4 still has the `Set` (checked with `git show v0.4.7.4:...achievements.ts`), so **only the 0.5 beta
is broken**.

- Never earned in the beta: Transit city (20%), Transit paradise (50%), Bus city, Tram city, Water city, Grounded
  (intercity 20%), Grand Tour (Europe), every national railway step (Japan Railways, Amtrak, ...).
- Still earned: Transfers world, Trips, Cities served, Busiest station, Busiest line, sleeper, the network and money
  steps. That fits Edison: Transfers world earned, Transit city, Grounded and Tram city not.
- Anita's point holds: Edison isn't in a sandbox (a sandbox earns none, so no Transfers world). T-6413's sandbox
  premise is wrong.
- The tutorial step "Reach 1% transit share in {city}" (`guide.ts` `secondSteps`) is a different path: it reads the
  share of the city the camera is in from `demandByDay`, untouched by this bug. The tutorial card is never shown in a
  sandbox (`guideShown`), so "works in a sandbox" is moot. No report of that step failing in 14 days (notes/T-6413.md).
  Nothing to fix there that I can see.
- After the fix, open beta games earn the missing steps at their next figures (the posting effect adds any step met
  and not yet held), dated the day they are earned.
- Same shape elsewhere: no other `const x = ...keys()/values()/entries();` that is used twice in app/src (the one in
  `map/trackSnap.ts` is looped once).
- Fix size: `.keys()` to `new Set(builtCitiesOf(w.w).keys())` (or spread once). A few minutes plus one game run.

Reach: every beta player in a normal game who builds toward a share step; most beta players.

Rewritten T-6413 (priority P1 suggested: a broken feature for every beta player, tiny fix):

- Title: Share achievements can't be earned in the 0.5 beta
- Line: {L:achievements}
- Context: Her 12-13: Edison's game is normal, since it earned Transfers world. Since T-4607 (11-28) the achievement
  figures read the list of built cities once, then loop over it again empty, so Transit city, Transit paradise, Bus,
  Tram and Water city, Grounded, Grand Tour and the national railway steps can't be earned. Beta only; live 0.4.7.4 is
  fine.
- Goal: Every share achievement is earned in a normal game once a city reaches its share; open beta games pick up the
  missing ones at their next figures.
- Other: notes/T-6413.md, notes/triage-2026-12-13-players.md

## 2. Passing tracks at a terminal station (KAWASAKI, Discord 12-13 05:17)

Report (AI-translated from Japanese, 2 pictures): passing tracks build normally at an intermediate station; at a
terminal station they build but the panel never shows them as built, so they can be added again and again. Follow-up
05:18: an acquaintance saw the same at intermediate stations, conditions unknown.

Not a repeat; no open task covers it (T-6195 is about crossovers to new passing tracks).

Cause (read from code, not run):

- The panel's state for passing tracks is `TrackApi.station_passing_state` (sim `track/compile.rs`
  `Network::station_passing_state`). It says "has passing tracks" only when, on the station's piece, each way has a
  track for which `passes_beside_track` is true: another track the same way that **parts behind and meets ahead**
  within 4 nodes (`PASS_REACH`).
- At a dead end the new tracks run into the buffer and never meet the old ones ahead, so the state stays 0 (none).
- The only guard against laying them twice is in `track/passing.rs` `passing_windows`: refuse when
  `ps > 0 && node_tracks > 2`. With ps 0 the window is accepted, `passing_quote` gives a price, the panel
  (`game/upgradeRules.ts` `upgradeCellState`) shows "available", and each click lays two more tracks and charges for
  them, until the piece reaches 16 tracks (`MAX_TRACKS`; `fits` then refuses): up to 7 clicks on a double.
- A dead-end *node* station is refused outright (`passing_joint` needs two ends), so the case is a station placed on
  the piece near its end (an anchor), which is the usual 0.5 terminal.
- The intermediate case is likely the same rule: a station whose new tracks don't rejoin within 4 nodes on one side
  (a junction or a track-count change near the platform end).
- The one test of "not offered again" (`overtake/tests.rs` `passing_tracks_not_reoffered_and_local_moves_to_outer`)
  uses a mid-line station only.

The invariant that should hold: once Add passing tracks succeeds at a station, that station reads as having them. Today
"has passing tracks" is a different question (can a train overtake here?) from "were they added?". A fix should make
the state follow what the button laid (the station's platform tracks outnumber the tracks beyond it), not add a
terminal branch.

Passing tracks as real track are 0.5 (v05Change11), so this is beta only. Reach: few players so far (those adding
passing tracks at an end station), but it costs them money and clutters the station.

Proposed task (P2):

- Title: Passing tracks added at an end station show as added
- Line: {L:track-rework}
- Context: Discord 12-13 (KAWASAKI, translated from Japanese, with pictures): at an end station the panel never shows
  passing tracks as added, so every click adds and charges two more tracks, up to 16. The game counts passing tracks
  only where the new tracks meet the old past both ends of the platform, which can't happen at a dead end.
- Goal: After passing tracks are added at any station, its panel shows them and doesn't offer them again.

Ask Anita: at an end station, should Add passing tracks stay offered (it adds two more platform tracks, no overtaking
is possible there) and then show as added, or be refused there? I'd keep it and show it as added.

## 3. 0.4 save conversion makes one-way stations two-way (weik, Discord 12-13 00:36-00:37)

Report: "conversion initially breaks some lines because one-way stations aren't properly recognised"; "the loop here is
supposed to be one-way stations but it opens as two-way after converting to 0.5.0.1"; "works fine after removing and
readding stops + crossovers as required". Picture not opened. weik plays Melbourne (City Loop lines).

Not a repeat. Not covered: T-6283 (stop order, archived), T-6305 and T-6366 (a card about converted lines), T-6285
(turning back on planned track) are other faults.

Where the conversion handles one-way stations (sim, all load only):

- `track/save/decode.rs` (old edge reader, about line 1492): a single track's one-way bits (11-12) become its track's
  way; 0 means not set, and the way is then inferred (`ways.rs` `edge_way` / `edge_infer`), as in 0.4.
- `track/save/decode.rs` line 1480: a station node's `one` flag (platform on one track, the 0.4 "one way station")
  goes into `StationData::one`; lines 788 and 1811 clear or check it as platforms are placed.
- `track/legacy.rs` `station_merge_within` / `merge_ops`: a station node becomes a station on the joined piece;
  `line_pins` keeps a station a line has a one-way stop at as a node.
- `track/save/migrate_runs.rs` `derive_legacy_runs`: a line's old one-way stop marks (`LOS1`) are filtered through
  `perdir.rs` `legs`, which keeps none on a **loop line** ("never an end, nor any stop of a loop"); `runs.rs`
  `ones_from_old_pins` also returns early for a closed run. On a loop line run both ways, that drop would turn its
  one-way stops into stops served both ways, which matches "the loop ... opens as two-way".

That last one is the best lead, not confirmed: without weik's save I can't tell whether their "one-way stations" are
one-way stops on a loop line, `one` stations, or stations on one-way track. Noyaxae's 0.4 Melbourne save is held
(`artifacts/trainworld/feedback/discord/bug-reports/1581374730730999848-1-trainsworld-melbourne-sandbox-day-336.save`,
docs/test-scenes.md) and may show the same loop; a worker should look there first, then ask for weik's.

Reach: a handful of players who open 0.4 saves with one-way stations on loops (city loops: Melbourne and similar).
Beta only, since conversion only happens in 0.5.

Proposed task (P2):

- Title: 0.4 saves keep one-way stations one way
- Line: {L:track-rework}
- Context: Discord 12-13 (weik): opening a 0.4 save in the beta turns one-way stations on a loop into two-way ones
  until the stops are removed and added again. Not settled from code alone. Lead: the load drops old one-way stop marks
  on every stop of a loop line. Noyaxae's held Melbourne 0.4 save may show it.
- Goal: A 0.4 save's one-way stations and one-way stops serve the same direction after it opens in 0.5.

Ask Anita: could weik be asked for the 0.4 save (before conversion) with the loop in their picture? Only needed if
Noyaxae's Melbourne save doesn't show it.

## 4. mizushin's error (feedback inbox, 12-13 08:57 and 08:59)

Two threads, signed-in account, v0.4.7.4 (live), Chrome 158, Japanese, 4 GB memory, Intel ADL-N graphics on the Mesa
driver (a low-end laptop, probably ChromeOS or Linux):

- 1797170272-4a8dab75 (08:57): "データが破損し開けなくなってしまいました。直す方法はありますか？" (the data got damaged and won't
  open; is there a way to fix it?). Diagnostics: 2 slots, **1 already marked damaged**, playing a synced game that
  loaded fine.
- 1797170397-95205534 (08:59): "Help me". Diagnostics `lastFailure`: "Could not read your saved game from browser
  storage (UnknownError: Failed to read large IndexedDB value). Nothing was written over it." Load failed 27 s in, at
  the step reading saves from the browser.
- Each has one screenshot (not saved or opened).

What the error is: Chrome itself failed to read the save back from its own storage (IndexedDB). Chrome keeps large
values like a save as separate files on disk; "Failed to read large IndexedDB value" means that file is missing or
unreadable, from Chrome's side (disk cleanup, low disk space, a crash while writing). The game retried 4 times
(`workers/saveFile.ts` `retried`, T-2703), then showed the failure screen (`workers/clockClient.ts` `failed`, kind
`storage`) and wrote nothing over the slot. One of the two slots was already marked damaged at 08:57, so this slot
probably failed the save check earlier too. Not a game bug as far as the code shows; I found nothing that writes a
value Chrome can't read back.

Ways out that exist today: signed in with "playing synced", so the account likely holds a copy of that game, which
opens from the saves panel; a damaged slot's last undamaged copy is listed first there (T-3395). The failure screen
itself offers only Try again, Send feedback and Back to start; Try again can't help when Chrome has lost the file.

Not a repeat, no task covers it. Reach: rare (one player; it needs Chrome to lose its file).

Proposed task (P3; worth it only if it recurs, so it could be an ack instead):

- Title: Unreadable browser save offers the account's copy
- Line: {L:accounts-server}
- Context: mizushin, feedback 12-13 in Japanese ('the data broke and won't open'): Chrome could not read the saved
  game back from browser storage. Nothing was written over it, but the error screen offers only Try again, which can't
  help when Chrome has lost the file. Signed in, so the account likely holds a copy.
- Goal: When browser storage can't read a save, the error screen offers the account's last copy of that game.

For Anita (she answers players): the save is most likely recoverable from the account's copy in the saves panel; the
local copy is probably lost on Chrome's side.
