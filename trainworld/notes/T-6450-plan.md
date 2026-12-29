# Type platform and track counts when placing (T-6450, 12-28)

**Call made mid-build, 12-28 21:49 (orchestrator, answering t6450's question 1):** Yes: use play.mjs with its own --cores 2 option for the reload and every run (it sets TW_CORES_WANT for you), and your probe with TW_CORES_WANT=2 and SAVE=0 for t3556-play.mjs. Master's baseline from the source is enough: both buttons are missing there, no run needed. The computer is full until about 22:15, so a claim may wait 10 minutes: let it wait (wait.mjs), do the code, typecheck and docs meanwhile. If it hasn't started by 22:20, report with the code done and the game run named as left. Question: "The hosted play.mjs do baseline timed out waiting for 3 free cores, but this brief caps me at 2. For the planned SAVE=0 t3556-play.mjs once I propose using t6450-probe.mjs setting TW_CORES_WANT=2 and SAVE=0 and importing the check on :6120. How should I refresh the hosted Vite first given play.mjs reload would claim 3? Can you set its claim to 2 or allow reload alone with the existing claim? Master baseline for missing buttons by source only."

**Call made mid-build, 12-28 21:50 (orchestrator, answering t6450's question 2):** You're right, --cores is for start only, my mistake. Go with the reload once at its 3-core claim when it gets free, then the 2-core SAVE=0 probe. I don't restart the game: a claim of 3 for one reload is fine. Code, typecheck and docs meanwhile. Question: "Confirmed play.mjs:214 sets TW_CORES_WANT only for start. Lines 290-297 ignore --cores on reload, the already running server always requests 3. May I use play.mjs reload once with the existing 3-core claim once available and then run the 2-core SAVE=0 probe, or can you restart the hosted game with 2? I prefer the latter if possible."

**Call made mid-build, 12-28 21:57 (orchestrator, to t6450):** Good, tidy work: one shared rule for both counts is what the plan hoped for. Two things left. (1) The failed six-track assertion: a segment's ghost is state('drawing').preview (checks/lib/actions.mjs line 343), and no other check reads an 'ok' on it, so first read in checks/lib/reads.mjs whether preview has that field at all. If it hasn't, the assertion was wrong: use what the preview does give (its track count, no refusal) and keep wide.ok and the edges' tracks as they are, as line 49 does. If it has, print the segment and find out which part failed; if six tracks really aren't laid, that is a fault to explain, not to loosen. Then one run of t3556-play.mjs with SAVE=0 and TW_CORES_WANT=2, everything passing. (2) The i18n faults are master's (no cable, cabin or cableCars in some languages) and T-8117 mends them tonight: leave them, and name them as master's in the report. Then Fate: done.

**Call made mid-build, 12-28 22:01 (orchestrator, answering t6450's question 1):** Fix the helper, and well found: the game did lay six tracks. Compare ids before and after in one place: make the edgesFrom read take the ids that were there before, and use it for every caller of it (grep edgesFrom and before.edges in checks/, stations counted the same way too if they have the fault). Keep the assertion as it is. List checks/lib/actions.mjs and reads.mjs in the report as added files with this reason. Then the one SAVE=0 run, and done. Question: "Diagnosis: ghost.ok and wide.ok true. The actual new edge is ID 4 with 6 tracks, inserted into a gap. drawTrack in checks/lib/actions.mjs:343 slices from the old length, returning old built ID 11 with 1 track instead. I recommend fixing drawTrack in that extra file to compare edge IDs for sparse lists, keeping the assertion intact. Alternative is to move placementCounts before the first stations create gaps, leaving the harness bug. Which do you prefer?"

Anita's request, 12-13, `TASKS.md:318–320`. Read `docs/text-style.md:23–37,81–82` and `docs/ui-building.md:151–164,196–207,214–224`.

## Now [R]
- Is this the simplest model? Yes. Each count already has a value and a way to change it. The existing Stepper takes a typed value.
- `app/src/ui/ToolBar.tsx:81–95` pickTrackCount calls setTrackCount and copies counts of 3 or more to stationTracks until the player changes the station count. TrackCountStepper only supplies onStep.
- `app/src/game/buildMode.ts:9–12` reads the current count. `app/src/game/ui.ts:763–789,878` handles Single, Double, More, direction resets and saved settings. MAX_TRACKS is 16 (`app/src/workers/protocolEdits.ts:56`).
- `app/src/ui/ToolBar.tsx:293–323,333–363` StationTemplates shows its stepper when wideTrack is true. Side and Island start at 2, Outer at 3. Picking Outer below 3 sets 4. Single and inapplicable kinds disable it. Cable hides it.
- `app/src/map/tools.ts:222,494–499` already reads stationTracks for the preview and placement.
- `app/src/ui/widgets.tsx:123–155,158–187` Stepper's type opens TypedValue. Enter and blur commit once, Escape cancels. A typed value uses type.tip instead of tipValue. Disabled only disables the two step buttons.

## The rule
Click the number in either enabled count stepper to type a count. Keep the existing buttons, labels, limits, preview, placement and remembered counts. No new state or keyboard shortcut.

## Steps
1. In TrackCountStepper use one local setter for stepping and typing. Round to the nearest integer, clamp to 1..MAX_TRACKS and pass changes to pickTrackCount.
2. In StationTemplates do the same with min..MAX_TRACKS. On a change set stationTracksManual and stationTracks exactly as stepping does. Keep the Outer default and existing visibility.
3. Pass type with text String(n) and that setter. Omit type entirely when disabled or Single. Keep the original tipValue for the disabled display and supply the same tip through type.tip when enabled. Outer has no count tip.
4. A step against a limit still returns false. Committing the displayed count does nothing, including leaving automatic station following alone. Keep TypedValue's existing parsing and cancellation.
5. Leave station length, the three track buttons and widgets.tsx alone. Update `docs/ui-building.md:196–204,222–224` to mention typing and that a manual change by either method ends following.

## Player strings
No new message keys. All reused from `app/src/i18n/messages/en.json:2751–2752,2763–2765,2777,4030`.
- “Type tracks” — widgets.type with toolBar.trackCountLabel, Advanced and Outer.
- “Type platforms the station covers” — widgets.type with toolBar.stationTracksLabel, Side and Island.
- “Platforms the station covers” — existing hover, toolBar.stationTracksTip.
- “{count} platforms” and “{count} tracks” — existing displays, toolBar.stationTracks and toolBar.moreTracks.

## Tests and changed results
- Add cases in `checks/t3556-play.mjs:26–54,87–94,97–106`. Use `g.act.type` scoped to each bar (`checks/lib/actions.mjs:268–290,453–454`). Read the result with `g.see.toolbar()` (`checks/lib/reads.mjs:70–80`).
- After the existing new-game assertions, open Advanced on regular track. Type 6 and draw a separate straight segment. More reads 6 tracks and each laid edge has 6 tracks. Open Side and expect 6 platforms. Master has neither typing button.
- Type 4 platforms, then type 8 tracks. Back on Side expect 4 platforms. Place on the wide segment. Check Island too. Outer typed 2 gives 3 tracks. Single has no typing button. An unchanged typed count before the manual change must still follow.
- Track 0 gives Single, 2 Double, 16 or 17 gives 16. Station 1 gives 2, 17 gives 16. Check rounding, blur, Escape, unchanged values and the existing +/- buttons. Keep the double and single drawing expectations at lines 49 and 54.
- In the touch case tap the count and commit a number. Check both bars at phone width and the station hover on desktop. No existing expected result needs replacing.

## Done when
From repo root run `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs` and `node trainworld/checks/gates.mjs --change feature`.
Run `node trainworld/checks/dev-nowatch.mjs 6139` and in another shell `node trainworld/checks/t3556-play.mjs http://localhost:6139/` (`checks/t3556-play.mjs:9–10`). All pass. Verify a typed count reaches the placement preview and the placed piece.

## Production files
- trainworld/app/src/ui/ToolBar.tsx#*
- trainworld/checks/t3556-play.mjs#*
- trainworld/docs/ui-building.md#*

VERDICT: simplest

**After the check (T-6450-check.md):** the typed setter returns undefined, never false, so committing the count that is shown does nothing (false shakes the field). Run `t3556-play.mjs` with SAVE=0, once, and give the minutes your steps add to it.
