# A single track is the only real unit (Anita, 2026-11-29 ~22:10 UTC)

The goal of the track rework, in her words. Every 0.5 track design and stage is checked against it. If later feedback
(hers included) would pull away from it, say so to her plainly ("bonk me / let me know that im guiding you off track").

## 0.5 holds everything a player wants to do with track (her 11-29 ~22:31 UTC)

"in general i think you're leaving way too much stuff out of 0.5. again, (this is like the 5th time im saying this), v0.5 should capture basically everythign a player wants to do with rtack."

Her clarification, 11-29 ~22:35: ""anything that we intend to do at all regarding track configuration, we should try to get in 0.5."" So the test is: if we mean to do it at all and it's about how track is configured, it goes in 0.5. Every such request goes in by default; only the rows she said no to stay out (tidal triple track, and rows 11, 13 and 32 of research/track-requests-2026-11-29.md). Not in the game at all (her 11-29 ~22:33): depots, splitting and joining trains, one line with branches ("i dont want depots in the game at all. i dontw ant splitting and joining trains at all. also no branches ata ll."). Tunnels that hold a set altitude (row 47), her 11-29 ~22:46: "no this is not planned ever, it would completely change the game". Don't propose cutting track work from 0.5 again.

## Her message, verbatim

ah okay. reading through track model. yeah every time we split up a piece, thats a new piece. 
i thought we'd have a way of drawing segments of like penta track? is that not somethign taht was originally planned? i feel like if we have "advanced" selected we should be able to, in addition to normal single/double/quad, allow drawing pieces with any number of tracks.
also i thought we could do island platforms? lets allow reworking a station into an island. oh actually i see it now. but it seems to not actually shift the tracks when it becomes an island station, so it looks the same as if it were a normal side platform station. we should try to implement that eventually. we should also ideally allow dragging platforms around in the platforms view to just make island platforms. like if we drag the top platform between the two tracks, it becomes an island. if we drag the bottom platform in between two, they merge into an island. we can click construct to finalize and shift the tracks a little. 
ok continuing reading through track model.. every track connecting to every same direction track is a bit confusing potentially im not sure i like it? what purpose does it serve? 
line routing makes sense. 
lien stroke i do think we should improve / make more consistent yes, and ideally have the routing and drawing follow the same path
2. i do think quads should not be two doubles. i think they should be 4 singles. i think a double shoudl also for most purposes be 2 singles. 
i think station placement should also be changed so that if we put a station on any double it behaves as normal, but if we put a station on, say, the middle 2 tracks of a quad trakc, that should also work cuz it should work on 2 adjacent singles. and depending on whether we have island or side or one side selected, it should shift tracks accordingly. 

im a bit annoyed that we didnt already do this rebuild as "a single track is the only real unit" as that was kinda the whole poitn of the rework, but yeah we should continue working toward this goal. the piece / bundle should just be how they are saved and drawn yes, and like the player should be able to think in terms of bundles sometimes, but every time we disambiguate, every time we go into complex behavior,e verything is signle track yes. fully agree. lets make sure we dont drift from this goal. maybe i just underspecified the first time, but i thought this is what i originally asked for and we drifted from it. if i am giving you future feedback that leads to drift, bonk me / let me know that im guiding you off track. but yeah absolutely single track is only real unit. itll take longer but we need to do it this way. please read this message of mine, record, and then read it again to make sure you didnt drop anything.

## What it asks, item by item

1. Single track is the only real unit. A piece or bundle is only how tracks are saved and drawn; the player may think
   in bundles sometimes, but every disambiguation and every complex behaviour works on single tracks. "itll take longer
   but we need to do it this way." Don't drift from it.
2. Quads are 4 singles, not two doubles; a double is, for most purposes, 2 singles.
3. With "Advanced" selected, draw pieces with any number of tracks (penta and up), besides single, double and quad.
   (Planned before as T-3968, "Draw up to sixteen tracks in one stroke"; moved after 0.5 earlier today; now back in.)
4. Station placement: on any double, as today; on any 2 adjacent singles too, such as the middle 2 of a quad; the tracks
   shift to suit the platform type picked (island, side, one side).
5. Island stations really shift the tracks apart when a station becomes an island (today it looks the same as side
   platforms). "we should try to implement that eventually."
6. In the platforms view, drag platforms to make islands: drag the top platform between the two tracks and it becomes
   an island; drag the bottom one between two and they merge into an island; Construct finalizes and shifts the tracks.
7. "Every track connects to every same-direction track" at junctions: she is not sure she likes it and asks what it is
   for (answered 11-29; under item 1 connections are saved track to track).
8. Line routing: fine as it is.
9. Line strokes: improve and make consistent, routing and drawing following the same path (the T-4809 design).
10. Her call on the model: yes to pieces as storage and drawing, every rule per single track; not a rewrite that drops
    pieces from saves.
