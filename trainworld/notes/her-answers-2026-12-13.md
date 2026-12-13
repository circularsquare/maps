# Plain answers to Anita's 12-13 questions

For the orchestrator to pass on. Written 12-13 from the code on master, the plan and bench notes, and the asks log.
Each section stands alone. A few internal names appear only in the "For the orchestrator" lines.

## 1. Lowering over-full lines when a game loads (ask a-2026-12-13-32)

**Does the 74 s happen on games people have already played?** No. It is not the normal load.

- When a game loads, the game looks at every line whose train count the player set. If a line has more trains than
  its track can run (the panel allows one train over what fits, which then waits), the extra trains are removed.
- Until today each removal was done as its own full edit: the game worked out again every line that shares track
  with that line, the same work as when you change a train count in the panel yourself.
- The 74 s (of a 140 s load) was a brand new Osaka game started with Osaka's real rail network. That network comes
  with train counts higher than its track fits, so 17 lines get trains removed. On Osaka's real network nearly every
  line shares track with nearly every other, so each removal works out most of the network again: 0.6 to 51 s each.
- After that first load the lowered counts are saved. Loading the same game again has little or nothing to remove.
  A game you have played pays only for lines whose track got slower or busier since the last load (today the game
  keeps the extra trains until the next load; your yes on ask -35 changes that), and old 0.4 saves can lose a few
  trains once on their first 0.5 load. The Tokyo test save, which is never saved back, removes trains on 39 lines
  every time it loads, for 4-6 s.
- So the players who pay it are the ones starting a real network game, Osaka worst. With all lines lowered at once
  (landing now, your yes), Osaka's first map shows at 35 s instead of 123 s. The wait until trips are calculated
  only drops from 123 s to 118 s (about 4% of it), because calculating trips is the long part after the map shows.

**How can lowering everything at once and repeating give a different result from one at a time?** It makes sense,
and it isn't a fault. How many trains fit on a line depends on the other lines on the same track.

- Say lines A and B share a track and both have too many trains. Taking a train off A frees room on the shared track,
  so B can keep more.
- One at a time: A is lowered first, then B's limit is read again with A's freed room, so B may lose nothing.
- All at once: both limits are read before anything changes, so B is lowered as if A still had its extra train.
  Counts are only ever lowered, never raised back, so B can end one train lower.
- The other way round happens too. One at a time, lowering a later line can squeeze an earlier one again (a line run
  on a fixed gap between trains takes the freed room and crowds the earlier line), which leaves it over full until
  the next load. That is why counts could creep down over several launches. All at once, repeated until no line is
  over, ends with every line within its limit, and the next load changes nothing.
- Both results have every line within its limit. There is no single right answer, because each line's limit depends
  on the others. The cost of all at once: a line next to another over-full line can lose one train more than it had
  to. Osaka's rail trips per day moved +2.5% (5.26 to 5.39 million); the Tokyo test save moved 0.001%.

For the orchestrator: each removal costs what a player's own train count change costs on that network: about 3 s
natively and up to 12 s in the browser for the slowest Osaka line (T-6336 diag 3, native-line30.log). Nobody has
checked whether an ordinary train count edit on Osaka's real network really waits that long; worth one look.

## 2. "A line's trip getting longer can now fit fewer trains" (ask a-2026-12-13-35)

The ask had it backwards; sorry about that. How many trains fit on a line is its round trip time divided by the
shortest gap the track allows between two trains, plus one that waits. A longer round trip fits more trains, not
fewer. What lowers it after an edit is the gap getting longer or the trip getting shorter. The gap gets longer when
a stretch of single track between passing places gets longer (trains wait longer to pass), when another line starts
sharing the track and takes some of its room, or when a slower stretch holds trains up. The trip gets shorter when
the line is cut back, so the same trains would bunch closer than the track allows. With your yes, the count drops
inside the edit itself, so you see it with the edit and can undo it (task T-6412).

## 3. Rewritten ask: where a line's turnback crossover can go (ask a-2026-12-13-15, still open)

**Title:** OK the rule for where a line's turnback crossover can go?

**Text:** A line that ends at a station turns back on a crossover: two branches that let a train move from the track
it arrived on to the track it leaves on. The game lays it by itself, just past the end of the platform. Sometimes the
track changes so close to the platform that there is no room. Example, a player's Korea save: station 1998 has a
200 m platform, and 20 m past its end the double track branches three ways. A crossover needs more than 20 m, so the
line used to turn the old 0.4 way, with no crossover. Since this morning's landing the game keeps looking past that
point, along the branch this line runs on, and lays the crossover there. Trains run out past the branches, move
across and come back.

The game stops looking at three kinds of place, and each is defined exactly in the code (by counting the pieces of
track meeting at the point and the tracks on each):
- a branch: the tracks go off in two or more directions;
- tracks ending beside the line's tracks: four tracks become two;
- tracks starting beside them: two tracks become four.

"Going past" one of these means looking for room beyond that point instead of stopping there. It only happens when
no crossover fits closer to the platform, only on the branch the line runs on, only where both of the line's tracks
carry on together (never onto a single track), and never more than 450 m from the platform.

**Proposed rule line:** "When no turnback crossover fits right past the platform, the game looks up to 450 m along
the line's own tracks, past branches and where other tracks end or begin." No change to play: this is what the game
already does since the landing.

## 4. Tracks leaving a station, the "bend back" question (ask a-2026-12-13-19, her follow-up)

**Why you don't see it on 8800:** 8800 runs the 0.5.0.1 build, from before today's change, and the shape is narrow.
Extending a quad from its end as a quad, or drawing new track off plain track, never had it.

**The shape:** a station with platforms between its tracks (an island) pushes its tracks apart, and past the
platform they curve back to normal spacing over about 100-170 m. The problem is only when the station's tracks go
separate ways soon after the platform: a double becoming two single tracks heading off in different directions,
within that curve. On the 0.5 beta (and on 8800 today) each single first bends back in toward the other, then curves
away: a dip, with speed limits of 63 and 94 km/h on the bend, and in two cases the singles crossed. Players' reports:
two Discord bug reports from Nanjing on 12-12 (Discord 1581225260601315479, 1581228630481313872, five variants).
To see it on 8800: an island station on a double, then two singles leaving its end in different directions within
about 100 m of the platform.

**What master does now (landed today, not yet on 8800):**
- If the singles leave close to the platform, they carry on from where the platform pushed them and only curve away
  from each other. Nothing bends back. This is your answer (a).
- If they leave about 60 m or more past the platform, the station's tracks come back together first, as stations do,
  and then the singles leave. Where the normal curve doesn't fit in that space, the game uses a shorter, slower one
  (down to a 40 km/h limit). That shorter curve is the part ask -43 asked about, folded into your answer "no closing up".

**The question left:** where the parting is far enough out that a station's normal full-speed curve fits before it,
the tracks come back together the normal way, exactly as at any station with nothing beyond it. Is that fine, with
only the shorter, slower curve to go (the singles carry on from the platform instead)? I'd keep the normal curve.

Task held until she has this. Draft: T-new [P1] {L:track-rework} "Tracks parting past a station never close up on a
slower curve". Context: revisits T-6394 (85263066f), which closes a station's tracks up before a parting on a curve down
to 40 km/h; her 12-13 on -19 and -43. Goal: past a station's platforms, tracks that part carry on from where the
platforms pushed them unless the station's normal full-speed curve fits before the parting. Code: net/spread.rs
`spread_group` (part 1 of notes/T-6394-plan.md), `least` becomes the full-speed length.

## 5. A track branched off one track of a double or quad (ask a-2026-12-13-29, her follow-up)

**The shape:** a new single drawn from one outer track of a double or quad, partway along it (not from its end),
running to another track somewhere else. On 8800 (and the beta), when both ends of the new track are on existing
track at different sideways places, the new track leaves the outer track, drifts sideways toward the middle of the
double or quad over its first 80 m (2 m on a double, 6 m on a quad, enough to cross over the inner tracks), and only
then curves away. A branch drawn out into open ground was already straight from its track, which is likely what you
see when you play. Reports: Max Xiong 12-12 in general ("The geometry of single track pieces connecting double and
quad track is messed up") and Connor 12-12 in bug reports ("wonky visually"). To see it on 8800: draw a single from a
quad's outer track to a separate single track nearby.

**What master does now (landed today, not yet on 8800):** the new track starts on the track it is drawn from and
stays on that line; it never drifts toward the middle. Its far end still has to touch the track it joins, and that
track sits somewhere else sideways, so the new track eases across over the last 80 m before it joins (or, if both
ends are on outer tracks of different bundles, it blends across along its whole length). A branch drawn into open
ground is straight all the way. A second fix keeps the new track on its line where a tight lead-in used to drop it
back to the middle.

**Does your answer on -19 already cover it?** Mostly yes: "a single heading straight must stay straight, no bending
back toward the others" is exactly what master now does at the start of a branch. The only sideways movement left
is at the far end, where the new track has to meet a track at a different sideways place; some sideways move is
unavoidable there, and the question is only where it goes (the last 80 m, or spread along the whole track). So I
don't think easing and "straight tracks don't curve toward the others" conflict any more: the ease is only ever
toward the track being joined, never back toward the track it left.

Task held until she has this. Draft, only if she still wants a change: T-new [P1] {L:track-rework} "Rethink where a
new track moves sideways to meet another". Context: revisits T-6396 and T-6397 (landed 12-13); her 12-13: 'i dont
think its possible to cleanly reconcile easing with making straight tracks not curve toward the other.'

## 6. Why branches on a station's curve are refused (ask a-2026-12-13-31, her follow-up)

**What was refused and when:** a branch started on the curve where a station's tracks bend apart for its platforms
(other than a crossover). She said "yes lets refuse" on 12-10 (ask a-2026-12-10-7, T-5880), and on 12-11 called it "a
limit to lift later" (T-6121, after 0.5). Since then, on master, a branch clicked on the curve is moved to just past
the curve; it is refused only when something blocks that move.

**What it solved:** a bug where rails jumped. Extend a double past an island station, then delete or lengthen the
station, and the new track's rails jumped 3-8 m sideways and no longer met the station's tracks. The cause: the new
track had kept its own copy of the station's sideways push, and when the station changed, its own tracks moved but
the copy didn't. The fix keeps the push in one place, the station, and works it out each time. Track carrying
straight on from the station can follow that. A branch off the curve would have to keep part of the push on its own
end again, the copy that caused the jump, so it was refused to keep the fix simple.

**What goes wrong without it, and is it still there:** yes, the same problem is still there. If a branch were simply
allowed on the curve today, deleting, lengthening or re-spreading the station later would leave the branch's start
where it was while the station's track under it moved, so the rails would no longer meet. Lifting it properly means
the station also re-lays the start of any branch on its curve whenever it changes. That is now easier than on 12-10:
since this morning each station end stores where its tracks curve apart (T-6395), so there is one place to read, and
today's T-6394 already re-aims tracks leaving the station when it changes. A branch on a curving track also has a
curving start, which the drawing and the speed limits have to handle; real railways do this, so it is fine, just work.

Task held until she has this. Then: T-6121 moves to P1 with {after:0.5} dropped, Context revisiting T-6395's slide (a
branch on the curve moved past it), Goal "A branch can start on a station's curve, and stays joined when the station
changes later".

## 7. The word for one track becoming two

Her rule (12-13): one word for one thing. "Branch" is the word for a point where one track becomes two; "turnout" and
"switch" are gone from the track rules (a crossover is two branches joining two parallel tracks) and the text style
row says "branch, never turnout or switch". Other words in these answers follow docs/text-style.md: "carry on" and
"end" where track counts change, never "split" or "narrow".
