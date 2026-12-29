# T-8224 · Arrival sounds for cable cars, ferries and buses: a page to pick from

**Call made mid-build, 12-29 11:22 (orchestrator, answering t8224's question 1):** Yes: deliver index.html in artifacts/trainworld/scratch/t8224, I copy it to where Anita opens it. Question: "The requested main artifacts/trainworld/t8224-sounds folder is absent and outside my sandbox write roots. Can I deliver index.html in artifacts/trainworld/scratch/t8224 for you to place in the main folder, or do you prefer a different handoff? I recommend scratch so the tree contains only the note."

**Call made mid-build, 12-29 11:53 (orchestrator, to t8224):** Anita listened: 'cable car: i like muted string, maybe a bit quieter. ferry: i like still water, maybe a tad louder. bus: i like wood tap, but maybe a bit more percussive and less tonal?' Change the page (scratch/t8224/index.html): cable car shows only Muted string, about 1.5 dB quieter than now (near -5 dB against the train); ferry only Still water, about 1 dB louder (near +0.6 dB). Bus: keep today's Wood tap for comparison and add four new takes that go from slightly to clearly more percussive: a short knock of filtered noise or a fast pitch drop as the attack, the line's note only a faint, quickly damped body under it, 0.12 to 0.3 s, dry, no click at the end, about as loud as today's Wood tap (judge by measured loudness over the first 0.2 s too, since shorter sounds measure lower over the whole). They should still sound like one family with the train's sound and its pops, and differ a little between lines. A crowded stop: a bit lower and duller. Preselect the one you find best and say why in a line. The same checks as before, the new table in the report, notes/T-8224.md updated.

**Call made mid-build, 12-29 11:53 (orchestrator, to t8224):** One more for the same page, Anita's words: 'also please give me a tiny tick sound for like selecting things / adjusting max speed // stuff like that. not super high pitched/bright. just a tick'. Her picture shows the track settings: Target max speed, Flyover speed, Tracks and Track spacing, each with - and + buttons. Add a section Tick with five takes: very short (about 15 to 40 ms), dry, soft, no ringing note, nothing bright (most of its energy below about 2 kHz), clearly quieter than the train's arrival and than the game's present button sounds, fine when pressed ten times fast or held down (no build-up, no clipping). Say how each sits beside the sounds the interface already has. On the page: a mock stepper with - and + that plays the chosen take, so she can press it fast, and a button for today's sound of placing a piece for comparison. Preselect the one you find best. In the report also list from the code which controls make a sound today and which make none (steppers, icon pickers, tabs, checkboxes, dropdowns, selecting a thing on the map), so the tick can go in at one shared place; build nothing in the game yet.

**Call made mid-build, 12-29 11:57 (orchestrator, to t8224):** Anita's rule for the interface sounds, which decides your list of controls: 'also making a new line should have a pop sound. and enabling/disabling a mode of transport. also deleting track/stations maybe use the click sound for placing track, but pitched down a bit. i guess like generally click sound for changing stuff in the world, pop for changing trains and how stuff runs in the world, new little tick mostly for changing settings. our existing sounds prob dont follow that perfectly, no need to conform super strictly but yeah. so for instance like adjusting fares maybe use the tick.' So: 1) on the page add a section Delete: the sound of placing track beside three takes of it pitched down (about 2, 4 and 6 semitones), preselect one. 2) Instead of the plain list, write trainworld/notes/T-8224-ui-sounds-plan.md: a table of every control or action, its sound today, its sound by her rule (click, click pitched down, pop, tick, none), changes marked; where one shared place can give the tick to all steppers, pickers, checkboxes and dropdowns; what must stay silent (typing, dragging a slider except per step, anything the game does by itself, undo of nothing, a refused edit, which keeps its own sound if it has one); one sound per action, never two at once; the sound setting still mutes all. Production files under a heading exactly '## Production files', one per line with the full path from trainworld/, as - `path`. Under 70 lines. Still nothing built in the game.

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
