# T-6295 plan: the 0.5 track tools work on phones

Written 12-12 against master 33b8e9b86 by an Opus planner; nothing was run. Paths are under `trainworld/app/src/`
unless they start with `trainworld/`. "A phone" means any touch screen: the game's rule is the last press
(`touchInput`, map/touch.ts). Reports: 1797072524 (ja) asks to flip track direction on a phone, since only clicks
work; 1797079261 (ja) says the beta "looks impossible to operate on a phone".

## What a phone can't do today, tool by tool
| Tool | Gesture | Phone today | After |
|---|---|---|---|
| Track bar, Track directions arrows (`WayPicker`, T-6080; on a phone in the speed button's pop-up) | right-click flips, Shift-click one-way/two-way, Shift-right-click automatic | a tap does nothing | L1 |
| Selection bar, track picture (`TrackPicture`, T-5457, T-6135) | the same three; a click picks one track | tap picks only. The "Run trains one way" switch and "Reverse direction" went with T-5457, so this is the only way in | L1 |
| Map in Direction view (T-6135) | the same three on the track | none while plain selecting | through the picture (tap track, then picture) |
| Tool button hovers | Delete's "Ctrl+click to remove one track" | shown on phones (Select's is hidden) | L1 hides it |
| Plain selecting: drag a selected point (`NodeDrag`, T-093, T-1869, T-3897) | mouse drag | mouse events only, a finger pans: a junction, track end or blueprint station end can't be moved alone | L2 |
| Track tool | Shift-click chain; right-click, double click, Enter, Esc; Backspace; Caps Lock; hover | Keep placing (default on); touch bar stop and back; tap preview | covered |
| Track tool | Shift on a click that joins track | tap the joined end again | covered |
| Track tool | Ctrl: no snap, straight on from track, pause the road snap | roads switch only | left out |
| Delete tool | Ctrl one track; Shift skips the question | One track button; the question is a tap | covered |
| Select tool | Shift+drag; Ctrl; E, Delete; right drag | hold 450 ms then drag; One track; bar buttons; pan | covered |
| Select tool | Shift+click (shortest way); double click (run, trace) | a hold lifted without moving is already Shift+click (blueprintBox.ts `onUp`, `d.add`), undocumented | docs only |
| Station tool, platform picture, curve squares, crossovers, + Add a track | buttons, pointer events, taps | work | covered |

**Left out:** the track tool's Ctrl (and the station tool's). A phone player keeps both ends off track to cross it
without joining, turns the road snap off with its switch, and draws straight by eye; the tool is usable without it.

## Simplest model and invariant
- **Invariant:** every track direction action is listed once per track, by `directionActs(oneWay, canAuto)`. A mouse
  reaches each by its gesture (`directionGesture(right, shift)`) and its hover lines come from that list; a finger
  reaches each by a button built from the same list, in one box a tap on the arrows opens.
- Both pickers draw through `TrackArrows`, so the box and the gesture wiring live there once; each caller says only
  what its rows are and what `act("turn" | "toggle" | "auto")` and `pick` do. Today the rule is written three times
  (TrackPicture.tsx:75-79, ToolBar.tsx:121-125, trackHover.ts:357-360) and the gestures three times
  (TrackPicture.tsx:87-93, ToolBar.tsx:133-142, directionClicks.ts:29-38); one of each is left.
- **Why nothing simpler:** a hold is taken (tip.ts:298-325 shows a control's tag after 500 ms and swallows the
  click; the Select tool boxes after 450 ms). Rows are 8 px apart (`ARROW_STEP`, TrackArrows.tsx:4), a two-track
  picture 36x16 px, so no per-row gesture works under a finger; the box gives each track a finger-sized line. An
  arming button (Loop, Waypoint: ToolNotes.tsx:134-140) arms one action, not three. States in place of verbs
  (eastbound, both, automatic) need new set-by-bound code for multi-piece picks; verbs reuse `directTracks` and
  `setSlot` unchanged.

## Two landings, builder Astra (docs/orchestrator.md "Current settings"); Opus visual review, Neon text review
- **L1 = T-6295 "Track directions on phones"**, Goal: every direction action of both pickers is a tap away on a
  phone. 75-90 min.
- **L2 = new task {L:track-drawing} "Drag a selected point with a finger"**, Goal: on a phone a selected junction,
  track end or blueprint station end moves with a finger, as with a mouse. 35-45 min; other files, can run beside L1.

## What the player will see
On a computer nothing changes. On a phone (L1):
1. Tap a track while selecting. The selection bar shows the small picture of its tracks, as now.
2. Tap the picture. A small box opens just above it, one line per track in the picture's order: the track's arrow,
   then a button for each thing that can be done to it. A one-way track has "Flip direction" and "Make two-way"; a
   two-way track has "Make one-way"; a track whose way the player set, or that is off its usual way, also has
   "Make automatic".
3. Tap a button. It does exactly what the matching right-click or Shift-click does on a computer, to the same
   tracks (all picked single-track pieces for single track), with the same question where lines are affected and
   the same notice ("Reversed 1.7 km of track, out to the junctions."). The box closes.
4. Tap a line's arrow: that track alone is picked, as a click on it in the picture does. Tap the picture again:
   the box closes. Up to 16 lines scroll inside it.
5. Track tool: tap the speed button ("160"), or open Advanced on a tablet, then the Tracks arrows: the same box for
   the tracks about to be laid; its arrows pick nothing.
6. A held finger on the arrows shows no tag (the box explains them). The Delete button's hover drops "Ctrl+click".

L2: while selecting, tap blueprint track or a station; white squares show on its points, as now. Press a square
(within 18 px) and drag: the point follows the finger with the curves' speeds; lift to place, one undo step. A
second finger puts it back; a press elsewhere pans. The track tool keeps finger presses for drawing (T-5696: drags by
accident), so its squares don't drag by finger.

Both add a control a player reasons about: file an ack ("ack: phone track directions box"); work doesn't wait.

## New player text (proposed)
Four buttons: "Flip direction", "Make one-way", "Make two-way", "Make automatic" ("flip" as in the existing hover
"Right-click to flip direction"). Reused as the arrows' labels: "Track 1, eastbound" (`stopMarkers.platformTrack`),
"Track 1, ahead" (`toolBar.trackWayRow`). Changelog, area track: L1 "Track directions can be set on phones: tap the
picture of the tracks."; L2 "Points of selected track can be dragged with a finger."

## Changes, L1
- **game/blueprintPick.ts:** name `directTracks`'s action union `DirAct` (:485). Add `directionActs` (one-way: turn,
  toggle; two-way: toggle; then auto when canAuto), `directionGesture` (right+shift auto, right turn, shift toggle,
  else null), `directionHint(act, oneWay)` (the four `trackPicture.*` keys) and `directionLabel(act, oneWay)` (new keys).
- **ui/TrackArrows.tsx:** `TrackArrowRow` drops `tip`, `onClick`, `onContextMenu`; gains `oneWay`, `canAuto`,
  `act(a)`, optional `pick()`. Mouse: click is `act("toggle")` with Shift, else `pick?.()`; contextmenu prevents the
  menu and acts on `directionGesture(true, shift)`; `act("auto")` only when `canAuto` (TrackPicture.tsx:91's guard,
  once); the tag is the label plus `directionHint` lines. Touch (`touchInput.value`): the svg in one button at least
  36 px tall with no tag, whose tap toggles local state drawing `DirectionsPop`: per row its arrow (a button doing
  `pick` when given, aria-label the label) and a text button per `directionActs`; any button runs and closes it.
- **ui/TrackPicture.tsx#TrackPicture:** rows give `oneWay: tr.dir !== null`, `canAuto: canMakeAuto(targetsFor(tr))`,
  `act: (a) => directTracks(targetsFor(tr), a)`, `pick: () => pickTrack(tr)`.
- **ui/ToolBar.tsx#WayPicker:** `oneWay: shown !== 3`, `canAuto: isSet`; `act` keeps today's branches (toggle as the
  Shift-click code; turn only when one-way; auto `setSlot(i, 0)`); no `pick`.
- **map/trackHover.ts#trackFacts** :357-360 and **map/directionClicks.ts#directionClick** use the helpers.
- **ui/toolKeys.ts#TOOLS:** the delete entry's note is null on `mobileDevice()`, as the Select entry's.
- **ui/style-main.css:** the box: above its picker, over the phone bar's pop-ups, `max-height` with scroll, 36 px buttons.
- **i18n/messages/en.json, i18n/context.json:** the four keys.
- **trainworld/docs/ui-building.md:** "Building by touch" gets a Track directions bullet and "a hold lifted without
  moving is Shift+click" for the Select tool.

## Changes, L2
- **map/nodeDrag.ts#NodeDrag:** `pointerdown` (capture, container), `pointermove`, `pointerup`, `pointercancel`
  (window) in place of the mouse listeners. `onDown`: a touch press counts only while plain selecting, reaching
  `TOUCH_HANDLE_PX` (`hit` gains a radius, default `NODE_HIT_PX`); a second finger cancels. `onMove`: touch starts
  past `TOUCH_SLOP_PX`, mouse past `DRAG_PX` as now. A press that never moved still reaches MapLibre as a tap.
- **trainworld/docs/ui-building.md** "Building by touch": one bullet.

## Deletes
- TrackPicture.tsx's tip builder (:75-79) and row handlers (:87-93); WayPicker's tip builder (:121-125) and handlers
  (:133-142); trackHover.ts :358-359's hint copy; directionClicks.ts :33-37's own branch.
- `TrackArrowRow.tip`, `.onClick`, `.onContextMenu`.
- docs/ui-building.md "The Select tool": the sentence on the "Run trains one way" switch and "Reverse direction"
  (gone since T-5457).
- L2: NodeDrag's `mousedown`, `mousemove`, `mouseup` listeners.

## Readers, from a search (owner in brackets)
- `TrackArrows`, `TrackArrowRow` [ui/TrackArrows.tsx]: ToolBar.tsx:16, :115, :147; TrackPicture.tsx:19, :80, :104.
- `trackPicture.reverse/makeOneWay/makeTwoWay/makeAuto` [blueprintPick.ts#directionHint after]: ToolBar.tsx:123-124;
  TrackPicture.tsx:77-78; trackHover.ts:358-359.
- `directTracks` [blueprintPick.ts:485]: TrackPicture.tsx:87, :91-92; directionClicks.ts:34, :37.
- `directionClick` [map/directionClicks.ts], signature kept: blueprintBox.ts:535, :547; main.ts:702, :756.
- `NodeDrag` [map/nodeDrag.ts]: main.ts:510; `hit` :784, :790 (mouse cursor); `cancel` :837, :846, :855, :890.

## Edit time and derived state
- **Edit time ok:** UI only. The box reads the rows the picture already builds (`canMakeAuto` per row runs today for
  the tags). No scan, no cache skipped, nothing per edit or preview.
- **Derived state: none.** The box's open flag is local to `TrackArrows` and goes when it unmounts.

## Done command, fixture, budget (App logic row: typecheck + 1 game run)
- Both: `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change feature`. L1 also
  `node trainworld/checks/i18n.mjs`.
- **L1 run:** `checks/lib/play.mjs` `launchGames({ touch: true, size: [390, 844] })`, `?new=1` (no slot), double track
  drawn by taps. Tap it, tap the picture, screenshot the box; tap Flip direction on track 1, read its way before and
  after (`checks/lib/reads.mjs`); screenshot the speed pop-up's box. Same run by mouse: a right-click on a stroke still
  flips it. **Stop** if it doesn't, or if the tap acts on other tracks than the right-click does.
- **L2 run:** select a blueprint track, drag its end square by touch through CDP `Input.dispatchTouchEvent` in a
  scratch script (play.mjs has only `tap`); read the node before and after; a finger pan elsewhere still pans.
- No unit test: the helpers are a few lines and the game run covers them (her 11-28).

## Production files (launch `--files`)
- **L1:** trainworld/app/src/game/blueprintPick.ts#directTracks#directionActs#directionGesture#directionHint#directionLabel,
  trainworld/app/src/ui/TrackArrows.tsx#TrackArrowRow#TrackArrows#DirectionsPop,
  trainworld/app/src/ui/TrackPicture.tsx#TrackPicture, trainworld/app/src/ui/ToolBar.tsx#WayPicker,
  trainworld/app/src/map/trackHover.ts#trackFacts, trainworld/app/src/map/directionClicks.ts#directionClick,
  trainworld/app/src/ui/toolKeys.ts#TOOLS, trainworld/app/src/ui/style-main.css,
  trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/docs/ui-building.md
- **L2:** trainworld/app/src/map/nodeDrag.ts#NodeDrag#hit#onDown#onMove#onUp, trainworld/docs/ui-building.md
- **Overlap:** tree t5900 changes en.json and context.json (other keys); no open tree touches the rest.

## Estimate
- Similar: T-6135 (direction clicks, +238 lines) launched 14:20, landed 16:00 with one continuation, about 100 min;
  App logic agents' median run is 18 min (agent_tokens.py stats, n=147).
- **L1:** about 180 lines: **75-90 min**. **L2:** about 40 lines: **35-45 min**.

## Big saves on phones (a default, nothing built)
Keep what phones do now. Where the browser reports no memory (every iPhone and iPad, Firefox on Android) a game of
1,600 stations or more is red and asks before opening, with Open anyway; where it reports memory, the estimate
decides; only T-1197's refusal blocks. Phones already calculate trips in less detail, skip intercity and run one
solving worker. It rests on T-3940 (game/memoryEstimate.ts:41-46): the shipped Tokyo start (1,454 stations) peaks at
1.36 GB on an emulated iPhone; every crashed player game had 1,646-2,090 stations, against iOS's kill at 1.4-2 GB.
Unknown: whether 0.5's track model moved those peaks. A check, not a build: in the 0.5 release perf run, load the
Tokyo start once on the emulated iPhone; past 1.4 GB, lower the 1,600 line by the same share.

VERDICT: simplest
edit time ok
derived state: none
visible: a tap on the track arrows opens a box of direction buttons on phones (L1); a finger drags selected points (L2)
gaps: track tool Ctrl left out on phones (reasons above); the 1,600-station line unmeasured on 0.5
