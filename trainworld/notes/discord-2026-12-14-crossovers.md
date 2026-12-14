# Two Discord reports, 12-14: gloomilktea's crossovers, and single tracks leaving an island platform

**For Anita.**

1. gloomilktea's crossovers come from a break in their express tracks, not from how the game weighs crossovers. About 540 m southwest of the middle of Yongsan, six tracks meet four. The two local tracks connect there. The two express tracks line up exactly but aren't connected, and the map shows nothing wrong.
2. The express tracks were almost certainly made with Add a track, which leaves a new track's ends unconnected on purpose (your 11-21 call). Here both ends sit on the same spot, so there is no gap to draw across.
3. The save (v0.5.0.1) has six unbuilt automatic crossovers, all on the Line 1 Gyeongin express. Three near Yongsan and one between Noryangjin and Daebang get trains around the break, over the local tracks. That is why removing one stops the route.
4. The other two, by Noryangjin and Daebang, exist because the line's waypoint past Yongsan comes after Daebang in the stop order. So trains go to Yongsan, back to Daebang, to Yongsan again and back. The save can't tell whether the player or the game put it there.
5. On Discord you guessed the "would save this much time" limit may need lowering. That wouldn't help here: there was no other way through.
6. Master still does this. My fix: an added track that ends exactly on an unconnected track joins it. With that join, I traced the express tracks from Daebang to Yongsan and back and they need no crossovers.
7. The single track comment is from MaxCheng95, a different account from Max Xiong.
8. What he most likely means: an island platform already holds its two tracks 10 m apart, so two single tracks leaving it should go straight off. In the beta they first bend back toward normal double track spacing, then out again. That takes about 150 m at 160 km/h, or about 37 m at the tightest, slowest curve.
9. He is right, and master already does it: the tracks stay apart and the singles run straight on. It landed 12-13, after the beta he is playing, so the next beta has it.

---

# Detail

Read only: nothing built, no test or game run. "Read" means decoded from the save; "code" means read in the source; "inferred"
is said where it applies. Save, pictures: `artifacts/trainworld/scratch/discord-1214/fetched/` (the save is also
`C:\Users\anita\Downloads\trainsworld-seoul-day-26.save`, same md5). Decoder and scans: `.../discord-1214/work/`
(`readsave.py`, `lines.py`, `area.py`, `trace.py`, `xo.py`, `scan.py`; the line's whole path is in `line2.txt`).
Paths are under `trainworld/sim/src/track/` unless said. Piece, node and slot numbers are the save's.

## Messages

| Id | Who | Gist |
|---|---|---|
| 1581991761050472518 (suggestions, 06:10) | gloomilktea | Crossovers go on the wrong tracks; wants trains to run past a station and reverse. Picture 4: an offer of 3 crossovers (9.08B won) at Noryangjin |
| 1582039880702365696 (general, 09:21) | gloomilktea | "why is an unnecessary crossover automatically built", and why the route stops working when it is removed. Picture: three crossovers southwest of Yongsan |
| 1582041559493378224 (09:28) | gloomilktea | The upper pair is for locals, the lower for expresses, with no junctions between them |
| 1582042052181499904 (09:30) | gloomilktea | The save |
| 1582017663813689456 (07:53), 1582035771303395499 (09:05) | MaxCheng95 (id 250055241960128522) | Single tracks out of a station need extra space "for pulling apart a double track"; shouldn't for island platforms |

Max Xiong is account 371794410880630786. The two were told apart by account id. T-6475's table quotes the same messages without a name.

## Part 1. What is in the save (read)

Version v0.5.0.1, save level 93, body level 15, Seoul day 26. Line "1호선-경인(급행)" (Line 1 Gyeongin express) is on exact stops, with 0 trains.

- Out: Dongincheon to Noryangjin.
- Back: Noryangjin, **Yongsan**, Daebang, Singil, ... Dongincheon. Yongsan is a stop on the way back only.
- One waypoint, on the way back: piece 403, the tail past Yongsan, in hop 2, **Daebang to Singil**.

The six automatic crossovers, all blueprint, all used only by this line's way back. Distances are to the station's middle.

| # | Piece | Length | Where | What it does | Why | Verdict |
|---|---|---|---|---|---|---|
| 1 | e455 | 72 m | 600-670 m SW of Yongsan | express to local, toward Yongsan | just before the break | Right by the rules, surprising |
| 2 | e448 | 85 m | 270-360 m SW of Yongsan | local back to express, toward Yongsan | just after the break | same |
| 3 | e451 | 46 m | 490-540 m SW of Yongsan | express to local, leaving Yongsan | just before the break | same |
| 4 | e445 | 82 m | 215-300 m from Daebang, toward Noryangjin | local to express, so the train reaches the set Daebang platform | it crossed the river on the local tracks | same |
| 5 | e458 | 59 m | 135-195 m from Daebang | express to express, leaving after reversing at Daebang | the second trip to Yongsan | Right for where the waypoint is; the waypoint's place is the oddity |
| 6 | e442 | 73 m | 185-255 m from Noryangjin, on the Daebang side | express to local | the second trip, and the break | same |

The 09:21 picture shows three crossovers in the same places as 1 to 3, at other lengths, so they were laid again before the save.
I couldn't tie the earlier 3-crossover offer at Noryangjin to the same break; the line has changed since.

### The break (read)

Node 139. Six tracks (e122) meet four (e450).

| Track | Place across at the node | Connected? |
|---|---|---|
| e122.2 and e450.2, local | +2 m, +2 m | yes |
| e122.3 and e450.3, local | -2 m, -2 m | yes |
| **e122.0 and e450.0, express away from Yongsan** | **+10 m, +10 m** | **no**; e450.0's end is stored as loose |
| **e122.1 and e450.1, express toward Yongsan** | **+6 m, +6 m** | **no**; e450.1's end is stored as loose |
| e122.4, e122.5 | -6, -10 m | no; they really end here |

The directions agree. `trace.py` followed each express track from both sides. The one toward Yongsan runs unbroken from Daebang
to node 139, and from node 139 to Yongsan's platform and the tail. The one away does the same in reverse. Node 139 is the only
stop. So with those two joins the route needs none of crossovers 1 to 4, or 6. Crossover 5 goes when the waypoint does.
Yongsan's tail has a built pair of crossovers, where the train already turns back.

### How it got there (code, inferred)

- `wasm/crossings.rs` `segment_ops` (Add a track) is the only code that stores a loose end (`Join::Loose`); everything else reads it.
- The ids agree: when node 139's connections were first stored, e122 had six tracks and e450 had two (ids 1428-1435). The two express tracks on e450 came later and have no id there.
- So: a double was drawn onto the six tracks' middle pair, then Add a track was used twice. Its segment stops where the track count changes, which is node 139.
- The manual join (T-4067: "Draw from here to connect this track") needs somewhere to draw to. Here both ends are on one point.
- Nothing warns. `compile.rs` `end_unusable` (R58) skips an end with no stored pair on purpose, as it would for a narrowing.

### Why the game then chose crossovers (code)

`Pass::build_cands` (`net/propose.rs`) offers a crossover at each piece's start or end, wherever the corridor holds one. `propose_cycle`
takes the cheapest full round trip. Each new crossover is charged 20 s once (`XO_TIE_S`), and D1 allows one where no round trip exists on
existing track. All stops but the two ends are set by the player. With the express pair broken, the only way is out to the locals and back.
Two crossovers that leave a track and return to it can't win where that track is unbroken: they add 40 s and gain nothing. So **no new placement rule is needed**.

### The waypoint

The train passes the tail once anyway, turning back at Yongsan. The waypoint belongs to the hop after Daebang, so it must go again.
- An unpinned Shift+click prices every hop and takes the cheapest (`wasm/vias.rs` `via_slot`), which would not be this one.
- "Add a waypoint after" in the exact stops list pins the hop. The player may have picked Daebang's row.
- A stop inserted later keeps the waypoint on its own pair of stops (`hop_vias`), so adding Yongsan couldn't move it here from Noryangjin to Daebang.
- I found no fault in `game/exactRows.ts`, but did not prove there is none.

### Other saves

`scan.py` looks for a loose end in line with an unconnected end across a fairly straight joint. Of 53 distinct saves with the 0.5 track model
(many are copies of one game), it found this one (1 place), Anita's Tallinn (2: about 315 m from Northwest Sojamae, about 495 m from Kriidi)
and her North America day 640 (1: by Dey St Passageway). Read again with station curves counted in (notes/T-6491-plan.md). Beaubourg, flagged at first, is a false alarm: its double already joins the other two tracks.

### Earlier cases

None of this one. Near: T-4757 (a double meeting 4 tracks with two loose, which keeps them loose on purpose), T-6068 and T-6081 (quad outer tracks
joining right when drawn), T-4067 (manual join). T-5951 and T-6195 are other crossover asks.

### The fix

Replaced by notes/T-6491-plan.md: Anita reversed the 11-21 call on 12-14, so an added track connects by itself. The narrower first proposal is kept below.

**Rule:** an added track that ends exactly on an unconnected track across the joint carries on into it.

- In `segment_ops`, at each segment end, look across the node for a track end with no connection, on the same level, whose drawn place is the new track's (a small tolerance; `MEET_M` is 1 mm). Pair the two in the same edit, as `drawn_added_track` does through `link_end`. Anything else stays loose.
- Where the two tracks run opposite ways: leave them loose, or take the way of the track joined (R68). Settle in the plan.
- It must work in either order: tracks added on one side, then on the other.
- It narrows her 11-21 call ("connections are manual"), so it goes to her first. Docs: "Add a track" in track-and-service.md, `wiki/tracks.md`, one row in track-rules.md.
- Saves that already have the break: the same join on load would mend them. Optional, as saves are a nicety. Check that lines that run keep their routes.
- For gloomilktea now (not tried): remove the about 160 m of four track between node 139 and the next joint toward Yongsan, and draw it again as 4 tracks from the six tracks' end, with the pointer between the express and local pairs.

### What only the game can settle

On 8800, open `C:\Users\anita\Downloads\trainsworld-seoul-day-26.save`, then Edit stops on the third line.
1. Which row is the waypoint dot under? Expect Daebang, on the way back.
2. Remove the waypoint. Expect six proposed crossovers to become four, the two nearest Daebang and Noryangjin's west side gone.
3. With Single track picked, hover the joint 540 m southwest of Yongsan. See whether any dot or tag shows the loose ends, and whether a click can join them.

## Part 2. Single tracks leaving an island platform

**What the game does (code and docs).** An island on a double pushes each track out 3 m: 4 m apart becomes 10 m. Past the platform each track
curves back over about 147 m at 160 km/h, or 37 m at the least (40 km/h). The station keeps 20 m clear beyond that (R16; track-and-service.md "Platforms take room").

**In his beta (v0.5.0.1).** A single drawn off each track takes that closing curve with it: in toward the other track, then out to where it was drawn.
That is form 3 in notes/T-6304-diag.md (Nanjing pictures, bend caps of 63 and 94 km/h). Short of room it is tighter, slower or refused.
So singles get the room a double needs to close up, though they never become a double.

**What he wants.** The singles go straight off the platform's two sides. He is right: the curve is only needed where the two tracks run on as a double.

**On master.** Done. None of it is in v0.5.0.1 (checked by commit order).

| Landed 12-13 | What |
|---|---|
| T-6394 (85263066f) | Singles parting past a platform never bend back toward each other |
| T-6414 (97a46b75b) | Tracks parting past a platform hold its spacing and run straight on, with no slowing (R85) |
| T-6433 (5a962230a) | The hold lasts through later forks and stations to a loose end |

Tests: `t6414_tracks_parting_right_past_platforms_stay_apart` (an island double, a single off each track), `t6414_a_station_holds_to_the_parting_without_slowing`.

**What stays on purpose.** Where the double carries on well past the platform before it parts (more than the full curve plus 20 m, about 167 m at 160 km/h), it closes first and parts again.

**Still open nearby.** T-6478 (running): a branch off a lone single near a station starts beside the rail. T-6234: shorter curves where a double does close.
T-6484 (waits for her): shorter ramps, his other complaint.
