# T-8170: the pretend second track goes, and so does passing on it

Track lead's call, 12-28, from reading (nothing run). `T-8170-plan.md` is not built.

**Settled 12-28 on counts 1, 2 and 4: do it, without count 3 and without asking Anita** (one station in 41 saves; no rule row changes, and R37, the map draws what is there, gets truer). I tell her in a line. The draft for her below is not sent.
- Rydultowy (Polska save, line 19) is the only station where trains lose passing. The builder writes down line 19's trains an hour and round trip before and after, as its first step, and stops if the line stops running or loses over a quarter of its trains.
- Sao Paulo's two joints (Rio Grande da Serra, Teleferico da Providencia) only lose the pretend drawing, which is the notch this task is about. `no_passing` stays as it is for them. Left as it is: two trams standing at Providencia at once may overlap on its single half, one station in one save. The builder's picture shows it.
- Such a station can still be made by deleting one track of a double under it. Trains then wait for each other there, which is right with one track.
- Next: my plan, after T-7911's landing 1.

**Call: delete the pretend tracks everywhere, and in the same change let trains pass only where there are two tracks.**

Deleting the drawing alone isn't enough. At a station with a platform each way on one two-way track the sim still ends the shared section (`capacity/sections.rs`: single track runs on through a station only where `no_passing`), so opposite trains are timed to
meet there. `net/stations.rs#no_passing` asks for one track **and** one platform; a second platform on the same track makes it false. Drawn on the one real track, those trains would run through each other, which T-3202 was made to stop. With `no_passing` true
for any station whose trains share one two-way track, one waits for the other, as at a one-platform station today, and the map can draw exactly what is there (R37). One special case goes from each side.

What it costs: lines through such a station may run fewer trains or take longer. They keep running (goal Saves 1). `T-3971` left these stations as an exception on purpose (docs/track-and-service.md, near 895); this ends it.

## To count, on every held save, after load
1. Stations with platforms for both ways on one two-way track (`node_tracks == 1`, two platforms or more, no `no_passing`): how many per save, of how many stations; rail and tram apart; names of up to five per save; whether a line stops there.
2. The same stations by what is on their other side: single on both sides (Rydultowy), or double on one (Rio Grande da Serra). Only the first lose the second train's place at the platform along the whole station.
3. For those with a line: that line's trains an hour and round trip now, and with `no_passing` true there. This needs a scratch tree with that one function changed. List every line that changes, both figures.
4. Whether such a station can still be made today: a double with a station, one of its tracks deleted; and a two-platform station placed on a single with no room for a loop. Read the code first, run only if that leaves it open.

If 3 shows a line that stops running or loses over a quarter of its trains, tell me before anything goes to Anita.

## For Anita, once the numbers are in (draft; the brackets wait for the count)
> A few old stations on single track are drawn with two tracks where the game really has only one. New stations get a real second track to pass on, and old ones got one when their save was loaded, unless it didn't fit. I'd stop drawing the pretend one, so the map
> shows only track that's there. Trains also wouldn't pass each other at those stations any more: one waits, as it does at a station with one platform. It affects [N] stations in [M] of the [K] saves we have, and [L] lines get [figures]. To get passing back, a
> player adds a second track there. OK to do that?

Then a new plan: the drawing (`T-8170-check.md`, item 1, lists the eight files) and the sim's one function together, after T-7911 landing 1, which edits `terminalBays.ts` and `networkLines.ts`.

## Count
12-28, main tree's WASM (master), all 41 held saves loaded in Node; 19,479 stations with a platform, counted once per save.
1. One two-way track, two platforms or more (`node_tracks == 1`, no `no_passing`): **1 station**, rail: Rydułtowy (trainsworld-polska-day-15922, 1 of
   1,094), line 19 stops there. Trams: none. The other 40 saves: none. (About 40 more such-looking stations, rail in Korea, New York and the world sandbox
   and trams in São Paulo, are on **one-way** single track, so no two trains meet there; they are left out.)
2. Single on both sides: 1 (Rydułtowy). Double on one side (a plain joint of a double and a two-way single): 2, both in trainsworld-sao-paulo-day-925:
   Rio Grande da Serra (rail, no line stops at it) and Teleférico da Providência (tram, lines 18 and 26). Their `node_tracks` is 2, so changing
   `no_passing` alone would **not** reach them.
4. By reading: yes, still possible. Deleting one track of a double under a station keeps both platforms on the survivor (`anchor_followed`) and lays no loop;
   placing or switching to two platforms where `with_loops` can't lay one goes through with no loop. A load then tries `lay_old_loops` again, which
   leaves the station as it is where the loop doesn't fit.
