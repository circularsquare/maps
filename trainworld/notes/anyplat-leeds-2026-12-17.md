# "A" at Regent St, Leeds (her 12-17 evening): diagnosis

Her report: line 3 on "A" at Regent St (its east end, a Terminal) runs past on the top track and stops only westbound on
the bottom track, instead of turning on both tracks at her hand-built double crossover west of the station.
Save: C:\Users\anita\Downloads\trainsworld-leeds-day-2.save (line 3 = line id 2, exact stops; Regent St = node 15).

## What the save shows

- Line 3's end stop at Regent St is stored on side 1: trains *arrive from the east*. To get there they run east past the
  platform on track 1, turn beyond it (endTurns [21]), come back and stop on track 2. Round trip 682.9 s.
- The line tool offers A only on side 1 (both tracks reachable from the east). Side 0 (arriving from the west) shows only
  its plain platform, with no A.
- Her double crossover works. Moving the end to side 0 track 1 (platformStop side 0 place 0, in a throwaway headless copy)
  drops the round trip to 587.6 s (95 s quicker), turns before the platform, and side 0 then offers A with both tracks.
  Pressing A there lights it with the same 587.6 s turn before the platform.

## Cause

R93 ("A opens the end to any platform") holds only for the platforms on the side the line already arrives by:
- `open_end` (sim/src/track/wasm/platforms.rs) counts the end as a turning end only for `stop.side == side`, so A is
  offered on the stored arrival side alone.
- The A click (`plan_click`, ANY_PLACE branch, same file) keeps that side: on an exact line it writes `Pin::Any`, and
  `RunStop::stand` (sim/src/track/runs.rs) turns `Pin::Any` into a hard side (`Stand.side`). So the router can choose a
  platform but never the side, and a line whose end was settled as "run past and turn beyond" stays that way.
- On a normal line, A writes `Pin::Auto`, which holds no side, so the same button frees the side there. The fault is in
  exact lines only, and it comes from the two kinds of line meaning different things by A.
- How the end got to side 1: exact lines pin whatever the router settles. When the line was made (before the double
  crossover), the turn past the platform was what it settled on. Building the crossover later doesn't revisit a pinned end
  (rule 2, existing things stay put). That part works as designed.

## Fix

At a turning end, A leaves the arrival side to the router on exact lines too, as it already does on normal lines:
- `runs.rs` `RunStop::stand` / `stand_list`: a `Pin::Any` stop that is a turning run's last stop holds no side.
  `settle_auto` already keeps it Any and fills the side the route used, for display.
- `platforms.rs` `open_end`: find the end by node, whatever its stored side, so A is offered and lit on the side the
  route now uses.
- Check against the existing A tests (`plats_tests.rs` `t6543_*`) and A at balloon ends (`settle_auto` treats
  `balloon && Pin::Any` specially).

Track rules: this makes the code match R93 and changes no rule. The R93 row could say "any platform it can turn at, from
either side" so the side question is settled in the table.

Separate (her task 1): A should show the platforms it resolves to, faded, with the stop number. Today she couldn't tell that
A was stuck on the east-arrival side.
