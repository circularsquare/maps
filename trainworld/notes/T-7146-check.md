VERDICT: simplest
One stored setting (`display.soundVolume`, 0–1), one `soundOn()` gate, and one master `GainNode` in [audioOut.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/audioOut.ts) before the compressor replaces `display.sound` and all three per-source volume multiplications ([buildSound.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/buildSound.ts#L141-L157), [stationSound.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationSound.ts#L95-L103), [trainSound.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainSound.ts#L353-L420)). Verified zero `<audio>`, `new Audio`, or other `AudioContext` in `app/src`.

2. edit time ok
Only touches WebAudio setup/playback, settings UI, and `localStorage` settings load in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L273-L344); no world, sim, or edit-path loops.

3. derived state: none
The `GainNode`'s `gain.value` is a WebAudio output sink driven by one `effect` from `display.value.soundVolume`, not app/world state synced after edits.

4. visible: as asked
Matches [T-7144.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7144.md#L10-L11): "Stations up close" heading and "Sound" checkbox removed, bold **Volume** slider (0–100%) on its own section-spaced row, 0 silences all sounds, old `sound: false` loads as 0; no unasked controls added (mute key stays under "Not asked for").

4b. limits: ok
No fixed speed/memory stop rules, no penalty/rule/test limits removed, and no track rule rows added or rewritten.

5. gaps: three small plan fixes (readers table is complete)
- **Readers verified:** independent `git grep` over `trainworld/app/src` and `trainworld/checks` matched every reader in the plan's table for `display.sound` (13 sites), `display.soundVolume` (9 sites), `audioOut()` (3 callers), `StationSound`/`Arrival` ([stationLife.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationLife.ts#L30-L264) only), `settingsTab.sound`, and `settingsTab.upClose`. `decodeSamples` in [samples.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/samples.ts#L19-L20) calls `fetchSamples()`, so starting at volume 0 and raising it later still fetches and decodes samples.
- **Fix 1 (`audioOut.ts` initial gain):** `open()` runs lazily after the first click/key, whereas the module-level `effect` runs at load when `gain` is still `null`. `open()` must initialize `gain.gain.value = display.peek().soundVolume` (otherwise volume stays 1.0 until the slider moves). Also in the Done command, compare `out.gain.value` with float32 tolerance (`Math.abs(v - 0.6) < 1e-5`) since `AudioParam.value` is 32-bit float.
- **Fix 2 (`SettingsTab.tsx` `Slider` props):** [SettingsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L348-L357) `Slider` only accepts `label, min, max, step, value, tip, percent, set`; in addition to `class`, it needs an optional prop (e.g. `alone?: boolean`) to set `data-search-alone` on `<label>` so [SettingsSearch.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsSearch.tsx#L112) separates Volume from Real network.
- **Fix 3 (`docs/ui-map.md`):** update [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L929) ("with Faces and Sound both off") alongside lines 981, 992, and 994.

6. goals: none further away
No goal tag on [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L744) `T-7146`, and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is affected.

CHECK: PASS WITH FIXES
