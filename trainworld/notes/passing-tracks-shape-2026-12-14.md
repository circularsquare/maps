# Passing tracks: overlapping the line, and breaking it at the joints (her 12-14, 0.5.0.2 on 8800)

Her words: "oh also passing tracks looks really bad. i think this a regression?" Picture:
`artifacts/trainworld/scratch/orchestrator/berlin/passing-tracks.png` (Paulstrasse, two track tram, island platform).

Read-only diagnosis. 8800's own simulation build run in Node, one core. Paulstrasse is newer than her 15:45 save, so the station was rebuilt
by hand: tram, island, 80 m platform, a plain joint 28 m past one end and 45 m past the other. The joints' distances were read off her picture and
the right one is a guess (it lies outside the picture). Scripts and outputs: `artifacts/trainworld/scratch/passinglook/`.
Today beside a sketch of the proposal: `artifacts/trainworld/scratch/passinglook/today-and-proposed.png`.

## Answer
A regression, from 12-13, after 0.5.0.1. Two faults, both when a joint lies close past the platform:
1. **Overlap.** The new track takes 80 m to move from the line's track to its 4 m spacing. With less room than that past the platform, it is still moving over beside the platform.
2. **The line itself is broken.** The station's sideways push on the placed track past the joint is applied twice, so that track ends about 2 m away from the
   track it should meet. The game then draws a link across the gap. Those are the grey "loose tracks" left of her station: not hers, and not T-6551.

The rebuilt station gives the same picture, links included:

| | her picture (measured on it, about) | rebuilt |
|---|---|---|
| gap, passing track to line, at the left platform end, middle, right end | 1.3, 4, 2.9 m | 1.2, 3.9, 2.5 m |
| placed track past the left joint ends this far off | 1.7 m | 2.0 m |
| grey links left of the joint | 2, about 40 m long | 2 drawn (4 stored, in pairs), 40 m |
| before the click / after undo | not seen | no links, rails meet |

## 1. Gap along the whole length
Metres from the passing track to the line's track beside it. 0 = platform start.
- Rebuilt Paulstrasse (platform 0 to 80): -28: 0.0, -12: 0.4, 4: 1.5, 20: 2.8, 36: 3.7, 52: 4.0, 68: 3.4, 84: 2.2, 100: 1.0, 124: 0.0.
- Her save, Hackescher Markt (rail, island, 0 to 200, joint 33 m past the end): -111: 0.0, -66: 2.3, -21: 4.0, 144: 4.0, 174: 3.3, 189: 2.2, 204: 1.2, 219: 0.3.

| Two tracks, joint this far past the platform | 15 m | 30 m | 45 m | 60 m | 80 m | none |
|---|---|---|---|---|---|---|
| tram or rail, island: gap at that platform end (should be 4) | 0.4 | 1.2 to 1.3 | 2.4 | 3.4 | 4.0 | 4.0 |
| tram or rail, side: the same (should be 10: 4 and a 6 m platform) | 6.4 | 7.3 | 8.4 | 9.4 | 10.0 | 10.0 |

- Curves don't matter: straight and 600 to 40 m radius give the same gaps where there is no joint.
- A station without platform sides (from an older save) has it with **no joint at all**: 2.1 m (rail) and 2.3 m (tram) at the platform ends. Its passing tracks run only about 40 m past the platform.
- So both: wrong shape beside the platform, and overlap (under 2.8 m, about a train's width) for 118 of the 153 m at the rebuilt station. Some overlap where they part is right.

Placed track moved by the click, and how far apart the line's rails then are at the joint:

| Joints past the platform | tram side | tram island | rail side | rail island |
|---|---|---|---|---|
| 28 and 45 m | 4.3 m, 5.0 apart | 1.8 m, 2.0 apart | 5.6 m, 5.8 apart | 2.7 m, 2.8 apart |
| 60 m | 1.4 m, 1.8 apart | 0.1 m, 0.1 apart | 4.7 m, 5.0 apart | 1.9 m, 2.0 apart |
| 100 m | none | none | 3.0 m, 3.2 apart | 0.6 m, 0.6 apart |
| 200 m or more | none | none | none | none |

On her save, Add passing tracks is accepted at 16 of 20 stations and moves placed track by 0.4 to 6 m at 8 of them. The "placed track moved" check stays silent every time.

## 2. What it should be
- track-and-service.md: "one more track each way outside the outermost track", with a platform each, meeting the line beyond.
- R3: nothing moves a placed rail except its own station making room. R87: never within 4 m of a neighbour.
- Her 12-12, on running them about 21 m further for a turnback: "oh hm, ok sure we can do the longer one." I found nothing of hers on the angle.

**Rule: beside its platforms a passing track lies a full spacing from the line. It parts and joins only in the room past them, and the line's own track stays where it is.**
Parting over 80 m is the approved curve. It may be shorter where room is short, but never tighter than the track type's least radius.

## 3. Which landings
Run on the published builds (the simulation from `perfbench/dist`):

| | 0.5.0.1 (12-12) and 00be8e520 (12-13 08:03) | 0.5.0.2 and 8800 |
|---|---|---|
| island, joint at 20 to 45 m | refused, no room to spread | laid, 0.6 to 3.0 m at the platform end |
| island, joint at 60 m (tram) | 4.0 m at the platform end | 3.4 m |
| line's rails at the joint | always meet (placed track could still shift up to 2 m) | 0.1 to 5.8 m apart |
| station without platform sides | 4.0 m rail, 3.6 m tram | 2.1 and 2.3 m |

- **T-6422** (7c8aa718a, 12-13 14:21) changed how new double and wider track parts: from 40 m straight to 80 m smooth. The room past a platform stayed at 20 to 42 m, or the station's curve plus 21 m.
- **T-6414** (97a46b75b, 12-13 17:53) lets a pair leaving a station keep its push through a joint. Before it, a station this close to a joint was refused. This one is from reading and from the dates of the builds, not from a build either side of it. T-6433 reworked the same code that evening.
- Not T-6424 (only when the button is offered), T-6150 (the joins are right), T-6316 or T-6403 (line drawing).

## 4. Cause
- **Overlap:** `ends.rs#end_eases` sizes the parting with `lateral.rs#ramp_lens`, which knows the piece's length but not where the platform is. `passing.rs#passing_windows` picks the room without knowing the parting's length,
  and stops at any joint the platform itself doesn't reach, even a plain one.
- **Broken line:** past the joint, two station tracks (the line's and the passing one) lead into one placed track. `net/spread.rs#spread_group` writes the push once for each. With an island the push counts twice. With side
  platforms the placed track gets the passing track's 6 m while the line's own track has none: `net/spread/parting.rs#Leaving` doesn't count tracks that stay put.
- **T-6555?** No. There the new track ignores its neighbour's curve. Here it follows it; the parting and the push past the joint are wrong.
- **T-6501?** No. Its tree's build gives the same numbers.
- **T-6554?** Same goal (no placed track moves), different code: its plan stops the station working out its curve again, and passing tracks must do that, since they add platforms.

## 5. Fix: one new task, two landings, not folded into T-6555
**Landing 1, about 60 min, after T-6501 (same files): passing tracks run on past plain joints, and the line stays joined.** This alone puts her station right, if her joints are plain ones as rebuilt.
- `net/stations.rs#anchor_stretch`, `passing.rs#passing_windows`: the stretch runs on over plain joints (`passing_joint`) until it has the room, which is the most of: turnback, the station's curve + 21 m, the parting. Today it crosses only a joint the platform reaches.
- `net/spread.rs#spread_group`, `net/spread/parting.rs#Leaving`: a track past a joint takes one push, from the track that runs straight on into it. If the tracks leading into it are pushed differently, one of them by nothing included, the push must close before the joint.
- A joint it can't cross (a branch, a crossover) with too little room: refused, as in 0.5.0.1.
- Tests, failing today: the rebuilt station, side and island, tram and rail. Gap 4 m (10 m) all along the platform, every old rail past the joints within 1 mm, no links.

**Landing 2, about 45 min: no new track parts beside a platform.**
- `ends.rs#end_eases` gives `lateral.rs#ramp_lens` the room from each end to the first platform on the piece, so the parting fits in it. Same for `wasm/crossings.rs`, the other caller.
- Also cures a passing loop on single track, which was already off in 0.5.0.1 and got worse. Gap at the platform ends: tram 1.4 m (was 2.0), rail 0.6 m (was 2.0), should be 4. Its 20 m run-out (`loops.rs#RUN_OUT_M`) is enough for tram and rail by
  least radius (about 15 and 17 m needed). High speed needs about 25 m, so those loops would get a little longer.

Minutes are a guess.

**For T-6551:** its rule "a new track never merges into a track already joined across" must not cover Add passing tracks. They have to join the line at both ends, or they become dead ends. Neither its plan nor its check names them.

**For T-6519:** the check must also report placed track moved by a station's push, and joined rails drawn apart at a joint. Both were silent here.
