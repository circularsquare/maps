# Her playtest, 12-17 evening (Leeds, 8800 at 4c420c243)

Her words, verbatim:

> im trying to test "A" (any platform) and its pretty confusing cuz it doesnt show which platforms its actually using. we should highlight the ones that are being used as a result of selecting the A. it should look as if they are selected normally (we should see the stop number too) but like maybe theyre a little faded cuz theyre selected via "A".
> but yeah idk why this case isn't working. i have a manually built double crossover to the west of this easternmost terminal station. and i selected "A". but the trains are juts running straight past the station on the top track and stopping on the way back west on the bottom track. rather than using both tracks to turn. before it was a manually built double crossover, it was an auto built single crossover (it didn't build the other one i guess cuz there were like passing tracks / other stuff going on in the way. mybe we should error message that like "no room to fit crossover" if u try building a terminal but the "x" crossover that u need to actually use it didn't place.
> also, high speed rail line actually looks better on this most recent 8800 rebuild. somewhat. but yeah theres still liek weird thickness inconsistency at some zoom levels. idk . maybe one is getting treated as single track and another segment is getting treated as double. idk.
> testing snap next to: this actually seems kinda broken rn even when i'm not snapping tram trakc, just a general snap issue. if i place my first click north of the regent st statin, then try to snap to a point northeast of the east end of the track as pictured in this screenshot, instead of snappign to the northeast side of the train track, it goes straight line through the existing track and snaps to the southeast side of the existing train track. it's fine if i dont go near station boxes. also i think the track spacing is just way higher than it used to be which i dont like. i have track spacing 4m set, it should try to fit snugly 4m away from the track. it looks liek it's like 12m.
> also you can only snap next to centerlines, it seems. i'd like to be able to snap next to any single track. really. including like passing tracks.
> so i guess theres a lot of work to do here. it's not super urgent cuz this feature isn't core or anything but we definitely want it working better before 0.5 comes out.

Her screenshots: artifacts/trainworld/review/playtest-2026-12-17-evening/ (regent st terminal with the double crossover and line 3 on
"A"; the snap-beside drag crossing the train track near the station box; a high speed piece where the two tracks merge into one band).
Her save and diagnostics: the newest trainsworld-*.save and trainsworld-diagnostics*.json in C:\Users\anita\Downloads (Leeds).

## Tasks to file (orchestrator's wording)

1. "A" shows the platforms it uses (P2, line small-fixes or the track line platform picks sit in): the platforms "A" resolves to look
   selected, a little faded, with the stop number. Astra, UI.
2. "A" at her Leeds terminal doesn't turn on both tracks (P2, track-rework): line 3 on "A" at Regent St, with a manual double
   crossover west of it, runs past on the top track and stops only westbound on the bottom track. Diagnosis on her save first.
3. A terminal whose crossover didn't fit says so (P3, track-rework): her suggestion ("maybe"), a refusal or notice like "No room for
   the crossover" when an end station's X crossover couldn't be laid. Needs a plan; adds player text.
4. Snap beside near a station box crosses to the wrong side (P2, track-rework): drawing toward a point northeast of the track's
   east end near Regent St runs straight through the train track and snaps on its southeast side; fine away from station boxes.
5. Snap beside sits at her track spacing (P2, track-rework): with track spacing 4 m set, snapped track lands about 12 m away; it
   should sit snugly 4 m from the track. Was closer before (check whether T-6318 or an earlier landing changed it).
6. Snap beside any single track (P3, track-rework): today only beside a piece's centreline; she wants beside any one track,
   passing tracks included.
Also add to T-6900's Context: her 12-17 evening note that it looks better on the latest 8800 but thickness still jumps at some
zooms, maybe one piece treated as single track and the next as double.
Snap work (4-6): "not super urgent ... but we definitely want it working better before 0.5 comes out."
