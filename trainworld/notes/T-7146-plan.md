# T-7146 plan: one volume slider for every sound; the Sound toggle goes

**Call made mid-build, 12-20 00:41 (orchestrator, to t7146):** Code and text review passed (artifacts/trainworld/review/t7146-review.md). Visual review: FIX (artifacts/trainworld/review/t7146-visual.md): the volume slider has a dark thick border and no visible handle; it should look like the Line width and Base map sliders (same Slider component and CSS); confirm 0% isn't the default for a new player; take one more screenshot at a mid value. Fix, typecheck, report.

Her words: notes/T-7144.md (12-19): remove the Sound toggle and "just let volume slider drop to 0 which should do the
same thing"; "have the volume slider affect all sounds (including the ui click sounds)"; the slider "in its own
section", with "Volume" in bold. Planned against the layout T-7144 leaves (notes/T-7144-plan.md), {after:T-7144}.
Written against master 034b0ae41. Paths are under `trainworld/app/src/` unless they start with `trainworld/`. Nothing
here was run. Kind: App logic. Builder: Astra.

## What is true today (read from the code)
Every sound in the game already goes through the one audio context in map/audioOut.ts, and every one is already
multiplied by `display.soundVolume`, the UI click sounds included:
- **Building and UI sounds** (snap, station snap, pop, knock, construct, load chime): `playBuild` in
  map/buildSound.ts, gated `!d.sound || d.soundVolume <= 0` (:141), level `* d.soundVolume` (:153, :157). Its callers
  are the build tools, the fare graph and Advanced fares pops (ui/FareGraph.tsx:201, :360, :400;
  ui/AdvancedFares.tsx:205), and `knock()` (game/world.ts:66) from steppers and refusals.
- **Station sounds** (chime and pops): `StationSound.play` in map/stationSound.ts, `MASTER * a.volume` (:103),
  `a.volume` being `d.soundVolume`, passed only while `d.sound` (map/stationLife.ts:262-264).
- **Train sounds** (pass-by, pulling away): map/trainSound.ts, gated (:353), `MASTER * d.soundVolume` (:420).
- No other sound source: no `<audio>`, `new Audio` or second AudioContext in app/src.

So her click sounds already follow the slider. The hole is the Sound switch: the slider is hidden while it's off and
stops at 10%, and the same volume is applied in three places.

## Simplest model and invariant
- **Invariant: `display.soundVolume` (0 to 1) is the only sound setting, applied once, by a gain node every sound
  passes through. At 0 nothing plays and the audio device is never opened.**
- map/audioOut.ts: `open()` makes a `GainNode` in front of the compressor (sources, then gain, then compressor, then
  speakers). `audioOut()` returns that gain as `out`, so every source is volume-scaled by construction. An `effect`
  keeps `gain.value` equal to `display.value.soundVolume`.
  - The gain sits before the compressor because per-voice volume fed the compressor scaled until now. Scaling the
    sum is the same signal, so nothing sounds different at any volume.
  - A slider drag also changes a sound that is already ringing.
- A new export `soundOn()` in audioOut.ts (`soundVolume > 0`) is the one "is sound on" test. `audioOut()` returns
  null while it is false, so the build and station sounds need no gate of their own.
- `display.sound` is deleted, not kept beside the volume: two settings for one thing is the second boolean her
  rules forbid.
- **Saved games with Sound off load as volume 0.** That player chose silence, and loading them with sound on would be
  a surprise. Their old volume is lost, which costs nothing: they drag the slider up once. Sound on keeps its volume.
- Nothing simpler works. Keeping the per-source multiplications and swapping `d.sound` for `soundVolume > 0` leaves
  three copies of the volume rule, and the next sound added can forget it.

## Changes
- **map/audioOut.ts**
  - `open`: the gain node, connected to `out` (the compressor). The silent warm-up buffer goes to the gain.
  - `audioOut`: returns `{ ctx, out: gain }`, or null while `!soundOn()`.
  - The open timer and the start-up `fetchSamples` test `soundOn()` in place of `display.peek().sound`. Raising
    the volume from 0 later opens the device on the next click, since the listeners stay until it opens.
  - New `soundOn()`. An `effect` sets the gain from `display.value.soundVolume`.
- **map/buildSound.ts `playBuild`**: drop the `d.sound` gate and both `* d.soundVolume`. `soundLog` still records
  every sound asked for, heard or not.
- **map/stationSound.ts**: `Arrival` loses `volume`; `StationSound.play` loses the `a.volume <= 0` return and the
  `a.volume` factor.
- **map/stationLife.ts**: `arrive` calls `sound.play` without the `d.sound` test and without `volume`.
  `sync` starts its sampling while `soundOn() || d.faces`.
- **map/trainSound.ts `updateTrainSounds`**: the gate becomes `!soundOn()` (it still clears its state), and
  `baseLevel` drops `d.soundVolume`.
  - Its `<= 0.002` cull and stationSound's now see the level before the volume. At a very low volume a few
    inaudibly faint voices play that were skipped before, within the existing caps of 3. No other effect.
- **game/ui.ts**
  - `DisplaySettings` and `DEFAULT_DISPLAY` lose `sound`. The load step takes `sound` out with the other dropped
    keys, and a stored `false` sets `soundVolume` to 0.
  - `VIDEO_DISPLAY`'s `sound: true` becomes `soundVolume: 0.6`, so the launch video page always has sound, as now.
- **ui/SettingsTab.tsx `SettingsTab`**
  - The "Stations up close" heading, the Sound `Check` and the `d.sound &&` condition go.
  - In their place, one Volume row, always shown: `Slider` from 0 to 1, step 0.05, its label in bold.
  - `Slider` gets an optional `class` for the row; the label's weight comes from CSS (`.slider.volume > span:first-child`,
    700 as `.h`).
  - The row carries `data-search-alone`, so search doesn't count it under Real network above it. After T-7145, a row
    outside any section stands alone anyway, and the attribute goes.
  - It is spaced as a section: a top margin like a heading's.
- **ui/SettingsSearch.tsx `ALIASES`**: drop the `settingsTab.sound` row. The `settingsTab.volume` row points at
  `settingsSearch.aliasSound`, whose English gains "sound" first ("sound, audio, music, mute, noise"), so searching
  "sound" still finds Volume.
- **ui/style.css**: the Volume row's top margin and bold label.
- **i18n**: `l10n.mjs drop settingsTab.sound settingsTab.upClose`. The note for `settingsTab.volume` now says
  "its own section, bold, 0 silences every sound".
- **trainworld/checks/t3768-panel-gaps.mjs** (`UI`), **trainworld/checks/video-record.mjs**: `sound: true` goes
  (t3768 needed it only so the slider showed; video-record sets `soundVolume: 0.6`).
- **Docs**
  - trainworld/docs/ui-panels.md "Settings": "Stations up close (Faces and Sound ... a Volume slider while Sound is on
    ...)" becomes "Volume, in bold on its own row (0-100%, 60% by default; 0 silences every sound, building and
    fare-change sounds included; an old Sound off loads as 0)".
  - trainworld/docs/ui-map.md "Life at stations": the three "same Sound switch" phrases become "the same volume",
    and "set in Settings (Stations up close)" becomes "set by Settings' Volume". The sentence "Volume is the
    setting times a zoom gain" stays true.
- **Changelog**: one raw item, area other (the Sound toggle is gone; Volume goes down to 0).

## Player strings (old -> new, exactly as shown)
- Heading "Stations up close" -> removed (`settingsTab.upClose` dropped; T-7144 already moved Faces to Show)
- Checkbox "Sound" -> removed (`settingsTab.sound` dropped)
- Slider "Volume" (normal weight, under Sound, 10-100%) -> "**Volume**" in bold, on its own, 0-100%
  (`settingsTab.volume`, reused)
- Search keywords only, not shown: `settingsSearch.aliasSound` "audio, music, mute, noise" -> "sound, audio, music, mute, noise"

## Readers, from a search
- `display.sound`: map/audioOut.ts:48, :63; map/buildSound.ts:141; map/stationLife.ts:262, :275;
  map/trainSound.ts:353; ui/SettingsTab.tsx:198, :202; game/ui.ts:75, :195, :336; checks/t3768-panel-gaps.mjs:184;
  checks/video-record.mjs:51. All go.
- `display.soundVolume`: map/buildSound.ts:141, :153, :157; map/stationLife.ts:264; map/trainSound.ts:353, :420;
  ui/SettingsTab.tsx:202; game/ui.ts:76, :196. One owner after: the gain in audioOut.ts, plus `soundOn()`.
- `audioOut()`: map/buildSound.ts:142, map/stationSound.ts:96, map/trainSound.ts:425.
- `settingsTab.sound`: ui/SettingsSearch.tsx:26, :27; ui/SettingsTab.tsx:199. `settingsTab.upClose`: ui/SettingsTab.tsx:193.

## Deletes
- `display.sound`, its default, its video override, and the Sound checkbox.
- The per-source volume factors and `d.sound` gates in buildSound.ts, stationSound.ts, stationLife.ts and trainSound.ts.
- `Arrival.volume`.
- Message keys `settingsTab.sound` and `settingsTab.upClose`, in every language, through `l10n.mjs drop`.

## What the player will see
In Settings, where "Stations up close" was, one row: **Volume** in bold with its slider, always there. The slider
goes down to 0%, and at 0 the game is silent: station chimes, train sounds, and the clicks and knocks of building and
of the panels. There is no Sound tick box. Someone who had Sound off finds Volume at 0% and still hears nothing. At
any other volume the sounds are exactly as loud as before.

## Not asked for
- An idea: a key to mute and unmute (M, say), back to the volume it had. Want it?

## Edit time and derived state
- Edit time: nothing. No world or edit path; one gain node in the audio graph.
- Derived state: the gain's value, kept equal to `display.soundVolume` by one `effect` in audioOut.ts, its only writer.

## Production files
- trainworld/app/src/map/audioOut.ts#open#audioOut#soundOn
- trainworld/app/src/map/buildSound.ts#playBuild
- trainworld/app/src/map/stationSound.ts#Arrival#StationSound
- trainworld/app/src/map/stationLife.ts#arrive#sync
- trainworld/app/src/map/trainSound.ts#updateTrainSounds
- trainworld/app/src/game/ui.ts#DisplaySettings#DEFAULT_DISPLAY#VIDEO_DISPLAY (and the load step's dropped keys)
- trainworld/app/src/ui/SettingsTab.tsx#SettingsTab#Slider
- trainworld/app/src/ui/SettingsSearch.tsx#ALIASES
- trainworld/app/src/ui/style.css
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json (plus `messages/` and `sources/`
  through `l10n.mjs drop` only)
- trainworld/checks/t3768-panel-gaps.mjs, trainworld/checks/video-record.mjs
- trainworld/docs/ui-panels.md, trainworld/docs/ui-map.md

## Done command and tests
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- One game run on your own Vite (`play.mjs start nyc --port <yours>`), read through `play.mjs do`:
  - with Volume at 0.6, a click on the map then a track placed: `tw.soundLog` gains "snap", and `audioOut()` (from
    `import("/src/map/audioOut.ts")` in the page, as t3768 imports ui.ts) returns a gain whose value is 0.6;
  - with Volume set to 0, the same: `soundLog` still gains "snap" and `audioOut()` returns null;
  - one screenshot of Settings showing the bold Volume row and no Sound box.
- A stored `{ display: { sound: false, soundVolume: 0.8 } }` in localStorage loads as `soundVolume` 0 (one `do`
  reading `tw.display.value` after a reload with that stored).
- `node trainworld/checks/gates.mjs --change feature`
- No unit tests: one gate and one gain, read once in the game run.
- Overlap: T-7145 also edits ui/SettingsTab.tsx and ui/SettingsSearch.tsx. Whichever lands second rebases.

## Estimate
- Similar: Astra app-logic and UI tasks this week 6-28 min (agent-tokens.jsonl); T-6239 (a settings button, Opus)
  16 min. Five sound files of small edits, one migration line, the row: **about 20 min**, Astra.

VERDICT: simplest
