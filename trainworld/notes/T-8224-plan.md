# T-8224 · Arrival sounds for cable cars, ferries and buses: a page to pick from

**Call made mid-build, 12-29 11:22 (orchestrator, answering t8224's question 1):** Yes: deliver index.html in artifacts/trainworld/scratch/t8224, I copy it to where Anita opens it. Question: "The requested main artifacts/trainworld/t8224-sounds folder is absent and outside my sandbox write roots. Can I deliver index.html in artifacts/trainworld/scratch/t8224 for you to place in the main folder, or do you prefer a different handoff? I recommend scratch so the tree contains only the note."

Anita, 12-29: "could u have an astra try to come up with sounds for cable cars and ferries and buses arriving? the ones for cable cars and buses should be a little quieter cuz theyre rarer. i was thinking cable car could be some sort of string sound, maybe pluck. and ferry a slightly more sustained sound. tho generally wanna keep these tight and tonic and quite simialr to the current train sound in many ways."

**This step makes only a page she listens to.** No game file changes. The game gets the sounds she picks, in a second step.

## Today

`app/src/map/stationSound.ts`: an arrival is one soft sine note, the line's own (`chime`: 12 semitones from C5, first five lines C E G D A), 15 ms attack, 0.7 s long, peak 0.32 of the level, then small pops as riders get off and on. At a crowded platform the note is a minor third lower and sags. All WebAudio, no files. `map/buildVoices.ts` already has a plucked string.

## The sounds

Each keeps what makes the train sound itself: one clear note at the line's own pitch, dry, quick to start, soft, the same pops after it, a crowded form, and the short, medium and full lengths. Only the note's voice changes.

- **Cable car:** a plucked string, short and round. A little quieter than the train.
- **Ferry:** a slightly more sustained note, still tight: longer hold and a softer start, about 1 to 1.3 s, no foghorn. As loud as the train.
- **Bus:** Astra's own idea in the same family, a little quieter than the train.

Three takes per mode, clearly different from each other, each named in a few plain words. Louder is judged on measured loudness (rendered with OfflineAudioContext, RMS and peak beside the train's), not on gain numbers. No take may clip, click at its start or end, or clash when two arrivals sound together.

## The page

`artifacts/trainworld/t8224-sounds/index.html`, one file, no network. The train's sound first, for comparison, then each mode with its takes. A button plays one arrival. Per take also: the five first lines' notes in a row, and the crowded form. One button plays a mixed minute: trains often, buses and cable cars now and then, a ferry sometimes, with the takes picked on the page. A volume slider. Plain labels, sentence case, by `docs/text-style.md`.

The voices stand in the page as functions with the same arguments as `chime`, so that the second step copies them over unchanged. Reuse the game's own code for the train and the pops, copied exactly.

## Done when

The page opens without an error in a headless browser, every button makes a sound (checked by rendering, not by ear), and the report has a table: take, length, loudness against the train in dB, a line on how it is made. Register nothing on 8800; the orchestrator does.
