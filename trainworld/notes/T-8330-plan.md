# Buses, cable cars and ferries arrive with their own sounds

**Call made mid-build, 12-29 13:34 (orchestrator, answering t8330's question 1):** Do both, in this order. First the page, since Anita waits for it: write no shared file; copy artifacts/trainworld/scratch/t8224/index.html into your own scratch folder as index.html, make step 6 there (it is part of your task; T-8224's other work is only the interface's wiring), and send its path with question.py as soon as it is ready, without waiting for an answer to go on. Then the game voices, docs, changelog and unit test. No game run: the draft wins over the brief, our checker listens and looks. Question: "T-8330 draft step 6 requests new interface ticks and changes to the shared t8224 page outside my tree, while TASKS assigns ticks to T-8224 and the brief forbids shared edits. Step 7 says no game run while the brief requires one. I stopped before editing per draft conflict instructions. Should I proceed with only the game voices, docs, changelog, unit test and one game run, leaving page changes to the orchestrator (recommended), or hand back for a revised plan?"

**Call made mid-build, 12-29 13:36 (orchestrator, answering t8330's question 2):** No concerns; the page is up. Those two extra files are fine, name them in the report. Question: "T-8330 page ready for you to copy at C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8330/index.html. Play tick selects that tick for the speed controls too. Continuing with game changes, including stationLife.ts to pass mode, samples.ts for the shared loader and narrowing build samples to existing sounds. Any concerns?"

Anita, 12-29, on http://localhost:8800/arrival-sounds/: "dry marimba fine / cable car lets just go with muted string / ferry lets do bell / tick needs to be louder. maybe a bit higher and shortter as well."

1. Source: `artifacts/trainworld/scratch/t8224/index.html` (voices Dry marimba, Muted string, Harbor bell with their levels against the train: -3.36, -4.97, +0.57 dB) and notes/T-8224.md. The page kept `chime`'s arguments, so the voices move over as they are; don't redesign them.
2. One table from the stored mode to its voice, in stationSound.ts: bus, cable car, ferry; every other mode keeps `chime`. Read the line's stored mode, never size or stop kind. Bus rapid transit is a bus.
3. Dry marimba is Anita's recording (freesound 668344 by Jaymanbeats, CC0, `artifacts/trainworld/scratch/t8224/668344__jaymanbeats__marimba.wav`): only the short stretch that is heard goes into the game, mono, as `app/public/sounds/marimba.wav`, under 40 KB, loaded like the other wavs and through `audioOut()`. An octave below the train's note, as on the page. Until it has loaded, or if it fails, that arrival is silent, no other sound in its place.
4. Rider pops, the limits per group and speed (docs/ui-map.md around 927 and 968), mute and volume: exactly as today for all modes. Rarer modes get no other counting rule.
5. The sounds' credit: where the game lists its sources, if sounds are listed there; otherwise nowhere (CC0 asks for none).
6. **The page, in the same go:** three new ticks in place of Tiny tap, each louder than it: "Louder" (+5 dB, same pitch), "Higher" (+5 dB, about 4 semitones up, a third shorter), "Short" (+5 dB, about 7 semitones up, half as long). Tiny tap stays for comparison. Bus, cable car and ferry show only the picked ones. No clipping. The page file is `artifacts/trainworld/scratch/t8224/index.html`; the orchestrator copies it.
7. Unit test: the table gives each mode its voice (one case per mode kind). Typecheck, gates; no game run, the look is ours. docs/ui-map.md at its sound paragraph. Changelog, one line: "buses, cable cars and ferries have their own arrival sounds".

No strings.

## Production files

- `trainworld/app/src/map/stationSound.ts`
- `trainworld/app/src/map/buildVoices.ts`
