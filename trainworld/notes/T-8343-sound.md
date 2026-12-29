# T-8343 · The achievement sound: Rising

Anita (12-29) picked the tune "Rising" and liked it best on marimba with harbor bell. She asked for the first chord to come one
note interval after the fourth note. She has not heard the vibraphone versions yet, nor the new timing. Page: http://localhost:8800/station-jingles/
(`artifacts/trainworld/scratch/station-jingles/index.html`). This replaces the plan's `medal` voice and its two alternatives (steps 4 and 5).

## The tune

C major. Seconds from the start, note, strength (0 to 1). Middle C is C4.

| Time | Note | Strength | |
|---|---|---|---|
| 0 | C4 | 0.62 | |
| 0.131 | G4 | 0.60 | |
| 0.258 | A4 | 0.66 | |
| 0.392 | D5 | 0.78 | |
| 0.523, 0.534, 0.543 | G4, C5, F5 | 0.44, 0.50, 0.76 | first chord, 0.131 s after the D |
| 0.873, 0.885, 0.895 | G4, C5, E5 | 0.40, 0.46, 0.64 | last chord, F falls to E |

The earlier timing (page button "Rising, earlier timing"): first chord at 0.600, 0.611, 0.620, last chord at 0.950, 0.962, 0.972.

## The files

Each version is one finished recording of the whole tune, so the game plays a file and needs no notes or new voice. Mono, 16 bit,
24 kHz (as `snap.wav`), nothing audible lost against 48 kHz. In `artifacts/trainworld/scratch/station-jingles/`:

| Version | File | Bytes | Length | Peak in the game | Peak on the page (volume 100%) |
|---|---|---|---|---|---|
| Marimba with harbor bell | `rising-marimba-bell.wav` | 103,004 | 2.15 s, heard for 1.6 | 0.160 | 0.280 |
| Vibraphone | `rising-vibraphone.wav` | 110,444 | 2.3 s, heard for 2.15 | 0.125 | 0.219 |
| Vibraphone with harbor bell | `rising-vibraphone-bell.wav` | 110,444 | 2.3 s, heard for 2.15 | 0.139 | 0.243 |
| Vibraphone with marimba | `rising-vibraphone-marimba.wav` | 110,444 | 2.3 s, heard for 2.15 | 0.127 | 0.222 |

- **Level.** The four are equally loud (BS.1770 weighting, loudest 0.4 s). "Peak in the game" makes the tune as loud as a train
  arriving (the 0.16 sine at volume 1), the plan's rule. The region goal is the same file at half that peak.
- The page is louder than that by 4.9 dB at the same volume setting. If she finds it quiet in the game, move towards the page's peak.

## Putting one in

1. Copy the chosen file to `app/public/sounds/rising.wav`.
2. `samples.ts`: add `rising: "sounds/rising.wav"` to `FILES`, beside `marimba` (not to `BUILD_FILES`, whose sounds take variants).
   `fetchSamples` and `decodeSamples` then load it with the others.
3. `buildSound.ts` `playBuild`: for `"achievement"` and `"goal"`, `const s = sample("rising")`, return if null without using up the
   gap, then `sampleVoice(ctx, out, t, s, peak)` (`buildVoices.ts`) with the peak above, halved for `"goal"`. No change of rate and
   no variants: it is a tune. `GAP_S` of 2.5 for both keeps it from playing over itself.

`dryMarimba` and `harborBell` in `buildVoices.ts` can't stand in for the file: they vary each strike at random and even out its level.

## How they were made

- Marimba: the game's `marimba.wav` (Jaymanbeats, Freesound 668344, CC0), moved to each pitch. Softer strikes are duller.
- Harbor bell: the formula of `harborBell` without its marimba strike, an octave above the marimba. It is computed, not recorded.
- Vibraphone: Versilian Community Sample Library, CC0 (`vcsl/LICENSE.txt`), github.com/sgossner/VCSL, Idiophones/Struck
  Idiophones/Vibraphone/Soft Mallets. Five files, `Vibes_soft_{C3,G3,B3,D4,F4}_v2_rr1_Main.wav`, 12.8 MB in `vcsl/`, never for the game.
  Their names are an octave low: C3 sounds as C4 (measured, all five in tune). A4 is the B4 file two semitones down, C5 the same file
  one up, E5 the F5 file one down; the rest play as recorded. Notes are damped when the next chord is struck, so F never rings
  against E, and the last chord fades out by 2.3 s.
- Vibraphone with harbor bell adds that bell at full, with marimba adds the marimba at 0.6. All have two quiet early reflections.
- To change the tune: edit `build/template2.html` in the same folder (`PHRASES`), then `node build2.mjs` there. It rewrites the four files and the
  page, prints the peaks, and presses every button.
