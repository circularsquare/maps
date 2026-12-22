# T-7408 plan: shared lines draw as spikes on some Android phones

**After the plan check, 12-21 (notes/T-7408-check.md, pass with fixes):** run the three tests with `npm run test:ts --prefix trainworld/app src/map/<name>.test.ts` (npx is refused). The tests also cut the shader source at `bool trafficLine` and `bool bpLine`, and slice other locals of `main`: when a local loses its type there, move those cut points too (the check lists the lines). Settled: no rented phone. One changelog item, worded as an attempt ("attempted fix for lines on shared track drawing as spikes on some Android phones").

**Web search, 12-21 (orchestrator):** nothing found on this exact fault. The nearest: Adreno runs the vertex shader twice, once to sort shapes into tiles and once to draw, and any difference between the two shows as broken shapes; one report of exploding vertices on an Adreno 650 is with another driver (https://gitlab.freedesktop.org/mesa/mesa/-/issues/4738). Rewriting a buffer while the phone still draws from it is not the cause here: strokeGather.ts did that in v0.4.7.4 too, and it would break lone lines as well.

**Status**
- This does what she asked, and no goal in GOALS.md gets less true.
- The cause is **not proven**. Nobody here has the phone, so the plan removes both suspects and leaves the code simpler either way.
- **No web sources.** This session has no search or fetch tool, so the search for known Adreno 6xx faults was not done. Nothing below rests on one.
- The session has no Write tool either, so this reply is the plan. No checks were run.

## 1. The model

**Invariant: every signed number the stroke shader reads per piece of line arrives as a plain float attribute, one function turns it back into whole numbers, and what a stroke's two ends share is worked out once in `main`, never copied into a call.**

**What the report shows** (Adreno 650, two pictures; I checked the diagnosis against the code)
- *Lone lines are clean because their packed place numbers are all zero: right.* `ribbonSlots.ts` skips a stroke that is alone all along, so its four integer attributes stay 0. Its `a_across` can be nonzero, but it multiplies a shift of 0, so a misread would not show.
- *Trains and one-way arrows on the same ribbons sit in the right place in both pictures.* They use the same shift formula and worker data, but read them from float textures and float attributes. So the fault lies between the packed integers and the stroke's final position.
- *The spikes are cut off along straight, evenly spaced vertical lines.* That fits a phone GPU that works in tiles and gets two different answers for one corner.
- *v0.4.7.4 drew shared ribbons from float attributes, with no `StrokeCtx`.* No spikes were reported from it on such phones. That is weak evidence, not proof.
- *Alignment is not a suspect.* The stride is 44 bytes and every offset is a multiple of 4.
- *Integer attributes in general are not a suspect.* `a_edge` is one, and lone lines use it. Only the signed 16-bit ones are new.

**Why nothing simpler works**
- Padding the stride to 48 bytes changes nothing, since it is already aligned.
- `invariant gl_Position` is one line, but it treats the symptom. Keep it as the next thing to try if spikes remain.
- A branch for one phone keeps both drawings alive.
- Moving the numbers to a texture adds a table that the redraw deletes later.
- 32-bit floats would double the buffer.

**On the edge:** whether both suspects need removing. I would do both: each removal is simpler code, and a beta round with a player costs more than the second edit.

Track rules: 0 rows added, 0 removed. R38 and R39 stay as they are.

## 2. What changes

**`bandConstants.ts`**
- `BAND_ATTRS`: all six entries become the same kind, normalized 16-bit read as floats. The `normalized` column goes.
- `startOf`, `setStart`: the start is stored as two non-negative 15-bit words, low then high (room for 2^30). **This is the trap in the task:** a normalized -32768 reads the same as -32767, so today's signed low word could point one row off.
- `TRACK_TANGENT_GLSL`: declares the attributes as float vectors. It gains the one decoder (times 32767, rounded) and one function that joins the two start words. `trackTangent` reads through the decoder.
- `bandGLSL`: `bandEnd` takes decoded floats, the two width-ramp numbers and a whole-number start. `curveShift` passes its start straight in. The arithmetic after decoding stays the same as now.

**`strokeGather.ts`**
- `bindBands`: one `vertexAttribPointer` call, no branch.

**`linePlace.ts`**
- `PLACE_GLSL`: `placeAt` takes the end's mark and a row number, not two integer vectors. The redraw then does not inherit the suspect.

**`rendererShaders.ts`**
- `StrokeCtx` goes. Its fields become file-scope variables that `main` sets, as `g_run` already is in the train shader, which draws correctly on that phone.
- `strokeEnd` keeps only the arguments that differ per end. Its six calls stay six.
- `StrokeEnd`, the small result, stays. The `// view:` markers stay on their lines.
- A `main` local that becomes file-scope must lose its type there. Otherwise it hides the shared one and `strokeEnd` reads an unset value.

**Tests**
- `strokeWidth.test.ts`: the hand copy of `StrokeCtx` goes, and the harness declares the file-scope names. Its verbatim source strings lose `c.`.
- `bandConstants.test.ts`: `shaderBand` feeds normalized values through the shader's own decoder. Its verbatim `lineShiftPx` string changes too.
- `linePlace.test.ts`: passes a mark and a row.

**Stop and report if**
- a width, slot or place test needs a different expected number (only harnesses may change);
- pictures differ from master by more than master differs from itself in the same run;
- the instance stride or the stroke instance count differs from master's.

## 3. Readers

Paths are under `trainworld/app/src/map/`.

| Thing | Owner | Readers |
|---|---|---|
| `BAND_ATTRS` | bandConstants.ts:81 | renderer.ts:41, 411; strokeGather.ts:6, 10; bandConstants.ts:319 |
| `bindBands` | strokeGather.ts:8 | strokeGather.ts:88; rendererStrokes.ts:8, 270, 828 |
| Start words (`startOf`, `setStart`) | bandConstants.ts:159-163 | bandConstants.ts:169, 174, 180, 185, 299, 333, 398, 401. Shader: bandConstants.ts:350, 371; linePlace.ts:62 |
| `a_start`, `a_end` and their refs | bandConstants.ts:82-83 | rendererShaders.ts:474-477; bandConstants.ts:321 |
| `bandEnd` | bandConstants.ts:347 | rendererShaders.ts:476, 477; bandConstants.ts:371 |
| `curveShift` | bandConstants.ts:368 | rendererShaders.ts:1544; oneWayMarks.ts:474 |
| `placeAt` (shader) | linePlace.ts:60 | rendererShaders.ts:474, 475 |
| `StrokeCtx`, `strokeEnd` | rendererShaders.ts:298, 305 | rendererShaders.ts:521-524, 578, 579, 670, 671; strokeWidth.test.ts:36-94 |

- Other files reach the start words only through functions in `bandConstants.ts`: `writePlace`, `placeRow`, `copyBands`, `curveRefs`, `sameEnd`, `bandAt`. None of them needs an edit.
- The scripts in `trainworld/checks` that read bands call `bandAt`. None reads the raw words.

## Deletes

- `struct StrokeCtx`, its 33-value constructor call, and the test's copy of it.
- The integer attribute declarations, and the `vertexAttribIPointer` branch in `bindBands`.
- The `normalized` column of `BAND_ATTRS`.
- The sign-masking start code, in the CPU version and both shader copies.
- `curveShift`'s repacking of floats into integer vectors.

## 4. Fit with the redraw

- **Its own landing, before T-7372 starts.** T-7372 edits the same shader, so the two must not run together.
- T-7370 works only in `sim/src/track/places/` and shares no file with this.
- Don't fold it into a redraw stage: 0.5.1 does not wait for the redraw, and this must be in 0.5.1.
- T-7302's last landing deletes most of `bandGLSL` anyway. The float attributes and the smaller `strokeEnd` carry over.
- T-7133 describes the other fault in the diagnosis, which T-7254 already fixed on master. It looks ready to close.

## 5. What the player will see

On most devices, nothing. On phones with this fault, shared lines should draw as smooth parallel bands again in the Line and Traffic views, but that is unproven until such a phone tries it. No text changes, and no changelog item until a phone confirms it.

**Not asked for**
- Should we test on a rented real Adreno phone through an online device service? It is the only proof available without a player, but it is an outside service and may cost money.
- If no phone confirms it before 0.5.1, should the changelog say "Attempted fix for spiky lines on some Android phones", or nothing?

**A diagnostic line in feedback reports is not needed.** Reports already carry the version, graphics chip and pictures, and the game cannot detect this fault itself.

## 6. Edit time and derived state

- **Edit time:** unchanged. Same array, same 44 bytes per piece, same copying, no new scan.
- **Derived state:** none added. Nothing is saved, so there is no save migration.

## 7. Production files

- `trainworld/app/src/map/bandConstants.ts#BAND_ATTRS#startOf#setStart#TRACK_TANGENT_GLSL#bandGLSL`
- `trainworld/app/src/map/strokeGather.ts#bindBands`
- `trainworld/app/src/map/linePlace.ts#PLACE_GLSL`
- `trainworld/app/src/map/rendererShaders.ts#StrokeCtx#strokeEnd#main`
- `trainworld/app/src/map/bandConstants.test.ts#shaderBand`
- `trainworld/app/src/map/linePlace.test.ts`
- `trainworld/app/src/map/strokeWidth.test.ts#drawnOf#StrokeCtx`

No new files.

## 8. Done when

**Commands**
- `npm run check --prefix trainworld/app`
- From `trainworld/app`: `npx vite-node src/map/bandConstants.test.ts`, then the same for `linePlace.test.ts` and `strokeWidth.test.ts`
- `node trainworld/checks/gates.mjs --change fix`

**Tests to add, in the existing files**
- CPU and shader read the same start on both sides of a 15-bit boundary, at 0x8000, and at the existing 0x1ffff case. Same for a place row.
- No start word is negative.
- `STROKE_VS` declares no signed integer attribute.

**One game run**, on the worker's own Vite, never 8800
- Fixture: `trainworld/checks/fixtures/t3302-tokyo-day77.save`, at Akihabara and Ueno. I did not confirm that its lines share track there. If they don't, use `trainworld/T-007-real-nyc.save` at Woodside (-73.9012, 40.745).
- Clock paused, trains and panels hidden. Take master twice, then the tree. T-7369 found that two runs of the same code are not always pixel-identical.
- Line and Traffic views at zooms 11.5, 12.5, 13.5, 14.2 and 16.5.
- Do that set with `?published=1` (line packing off, as players have it) and without it (packing on).
- Add one Direction view picture for the tangents and one with `?places=1`.
- With trains and arrows shown, take one picture and check they still sit on their bands.
- Record the instance stride and `strokeInstances` for master and tree.

**What to ask a player with such a phone** (this task writes to nobody)
1. On the current beta, turn off "Lines side by side" in Settings. If the spikes vanish, the reading above is right.
2. On the 0.5.1 beta with the setting on, open the same save and send pictures of a busy shared stretch in Line and Traffic view, and of the Kyoto station spot.

If spikes remain, try `invariant gl_Position` next. After release, look for reports from Adreno 6xx phones on 0.5.1; silence is only weak evidence.

## 9. Estimate

About 45 to 60 minutes, builder Opus, one run and one landing. Logged runs on the same drawing code were T-7254 at 5 minutes, T-7369 at 26 and T-7371 at 39, all by a different model. This one has more test harness work and more pictures.

If it runs past 90 minutes, split it: the attributes and start words first, `StrokeCtx` second. Both must be in before a player is asked to try it.

VERDICT: simplest
