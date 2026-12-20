# Passing tracks: what players report, and what today's work fixes (2026-12-19)

Sources: the feedback inbox, the board's request groups (Discord included), and master after T-7119 (885a191a7).
**Timing first.** 0.5.0.4 went out this morning (09:34). Only one passing report has come in since (1797694413).
None of today's fixes is in a published build: T-7119 landed this evening, T-7185 and T-7186 are still being built.
So nothing has reached players yet. Also, 2 of the 4 reports since the 0.5 beta came from the 0.4.7.4 game, which
runs the old 0.4 code; 0.5 fixes reach those players only when 0.5 replaces 0.4.

## 1. The express doesn't pass the local waiting at the station (your complaint)
Since the beta (12-12): 4 reports. 1797694413 (12-19, newest beta: the train stepping aside goes onto the track the
other train uses and the timetable falls apart), 1797462276 (12-16, beta: the express sometimes runs through on the
passing-track side), 1797480134 (12-16, 0.4.7.4: no overtake in one direction), 1797362072 (12-15, 0.4.7.4: passing
tracks do nothing). Before that, on 0.4 (11-15 to 12-05): 9 more saying the same thing in other words (express waits
outside for the local to leave, up trains never passed, jams with passing tracks): 1794480997, 1794707957, 1795345600,
1795518014, 1795579367, 1795654684, 1795769075, 1796039791, 1796453660. T-5642 closed 12-07 "recheck if reported again".

How a pass works on master, step by step:
- **Local on the passing track: yes**, when its stop has no platform picked. It aims at the platform fewest other
  lines picked, then the running side, which is the passing track. Adding passing tracks moves such locals out.
- **Express on the through track: yes since T-7119, but only for routes worked out after it.** Before T-7119 the
  router picked between the through and passing track by float rounding, so an express often took the passing track
  and queued behind the local. Lines already in a save keep their stored tracks until the player edits that line.
- **Timetable lets the express by: yes**, where the two really run on different tracks there. The local holds up to
  one express headway, leaves 60 s after the express passes, and never so long it misses its own next departure.
- **T-7185 does not make passes happen.** It stops the timetable planning a wait where both trains share one track
  (the "falls apart" report: the local waits for an express stuck behind it). After it, the express just follows.

So T-7119 + T-7185 together: on a line drawn or edited after T-7119, with no platform picked for the local, the
express should pass. What can still stop it:
- **Existing lines in saves** stay on the passing track until edited, and players won't know to edit them.
- **One direction on lines set by number of trains** (and lines with moved trains): where a direction's own waits
  don't fit the time spare at the end, that direction drops to average waits; the express then catches the local and
  the map draws it stuck behind (notes/T-4369.md, left open). Fits the "only one direction" reports.
- **After the last passing station** an express that catches a local isn't timed behind it (also left in T-4369).
- **A platform the player picked** for the local on the through track, or an express that also stops there and was
  drawn first (it takes the passing track, the local the through one; the pass still happens, from the side).
- **Three speeds or several slow lines**: overtakes are planned one pair at a time (T-2241, P4).
Confidence: medium. The chain is clear in the code, but nothing was run and no reporter's save is on hand.

## 2. Can't add a passing track at a single-track station: 2 (+1 on 0.4)
1797445548 (12-16, picture: one-way single track), 1797554540 (12-17, says single track, not which kind); older
1795789663 asks for a 3-track station on single track to cross and let an express pass. **Partly**: T-7186 covers
one-way single track, waiting on your ask a-2026-12-19-60. Two-way single track already gets a crossing loop, but
nothing lets an express pass there.

## 3. Converting a 0.4 save pinches or loses passing tracks: 3 (+Discord)
1797344839, 1797218817, 1797325923 (12-13 to 12-15, pictures show the two tracks crossing in an X mid-platform);
Discord 12-16 says passing tracks were lost. **Likely fixed, unconfirmed**: T-6571 (12-14) keeps loops at full
spacing along the platform, and the conversion work shipped in 0.5.0.4; you replied "should be better now" on 12-15
and none since. Lost ones: T-6899 (P2, the card names them) is open.

## 4. Other passing asks
- "No room to widen" adding passing tracks (1797186735, 0.5.0.1): **unclear**; T-6672 (12-15) reworked it; need the save.
- Trains move oddly on passing tracks and island platforms (1797560421): **unclear**, drawing; T-6477 (today) may help.
- Control asks, all **not covered**: per-train timetables and times per service type (g158, 1797660292), pick the
  track a train uses at each station, not just the platform (g215, 1797510875), stations where passing is forced or
  dwell set (g159), signal stations (g047).
- Smarter track use, **not covered**: a train takes the free passing track when the platform ahead is busy (Chuo
  rapid style: 1795619113, 1796193702), expresses use the passing track when traffic is heavy (1796031370).

**Do we understand the asks?** Mostly yes: a fast train should get past a slow one at a passing station, both
ways, with no player action. The rest is control (timetables, picking tracks) and layouts.

## Tasks no one has yet (suggested)
- Re-route lines through passing stations once at load, so saves get T-7119 without an edit (T-7119's own idea 1).
- Count lines and lines with moved trains keep each train's overtake waits in both directions (T-4369's leftover).
- An express catching a local after the last passing station is timed behind it, not drawn through it.
- Where both stop, the slower line aims at the passing track and the faster at the through track (T-7119's idea 2).
- Same-stop lines use both platforms at a station with passing tracks (the Chuo rapid ask). Your call first.
