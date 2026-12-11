# Asahikawa community save: load timed out at "network into the track model" (2026-12-11)

Her report, 12-11 ~13:30 on 8800 (build 0fd3d81e, stamp mxj9a8ca): a random community save of Asahikawa sat at 0%,
then "The train simulation did not answer after 3 minutes. (network into the track model, 184 s ago)". The machine
had 14 of 14 capped cores claimed (three Rust builds, a 6-core Vietnam rebuild). Diagnostics:
`artifacts/trainworld/scratch/asahikawa/fetched/diag-asahikawa-1329.json`, downloaded at 172-175 s.

## Verdict

A real fault, not CPU contention. The clock worker went into one synchronous WASM call about 1 s after the pick and
never came out: its 1 s pulse stopped at 0.8 s into the session and did not come back in the next 174 s, while the page
and the freeze-trace worker kept their timers on time. The call is `cs.api.load(net)` (Rust `TrackApi::load`), or at
the outside the synchronous start of `masksForLoaded` right after it. Whether it is an endless loop or a very slow path
can't be told from the diagnostics; the save is needed.

## What the diagnostics show

- `clock.diagnosis`: load step "network into the track model", set 1 s after the pick, 172 s old; one blueprintQuote
  unanswered for 173 s (queued behind the blocked worker); "status ready in 112 ms" is the WASM start time recorded
  at startup (`clockWorkerStatus`), not a live answer.
- `clock.error`: "clock worker unavailable, no answer in 1500 ms": the diagnostics' own request to the worker got no
  answer.
- Freeze trace, current session: session start, clock-attached at 0.3 s, then `clock heartbeat-gap {gapMs: 5223}` at
  6.0 s and nothing more. The clock worker pulses every 1 s from a `setInterval` (`clock.worker.ts`); the trace
  records "responsive-again" on the next pulse after a gap. None came. A starved thread pulses late; only a thread
  that never returns to its event loop stops pulsing.
- The page's pulse kept coming (`pageHealth` stamped at the export, heap 153 MB of 4192).
- Same machine, same contention, 30 s earlier (session d032086c, 13:29:00): a Sydney load went from pick to its first
  final in 6.5 s, track model builds 138 ms, 9 ms, 6 ms.

## The stage

`openNetwork` in `app/src/workers/clockGround.ts`: after the world water, terrain index and water masks (all in at
about 1 s here), it sets "network into the track model" and calls `set_load_level` and `cs.api.load(net)`, then
`masksForLoaded`. Every await inside `masksForLoaded` sets a new step first ("street speeds for N zones", "water masks
for N zones"), and the next stage sets "terrain under the network". The step never moved, so the worker never got past
the synchronous part.

`TrackApi::load` (`sim/src/track/wasm/saves.rs`) on a community save (an older save level) does the decode, then the
one-time conversions of old saves: `TrackWorld::loaded` (derive and settle), the station-ways reload, T-6111's
`drop_cross_pairs` with a second derive, `mend_old_cycles` (per broken or open-lap line: `lay_line`, then a strict
check of every line on a piece it split, then a full reload), `reroute_against_ways`, `stop_every_pass`,
`write_cycle_runs`, `undo_worse`, `allocate_unallocated`, each change followed by another full `reload` (derive and
settle). Normal time for the whole stage is about 0.85-3 s (notes/T-4225.md, notes/T-3686.md, Japan's 709 lines about
3 s).

Many of these conversions landed in the last two days, all inside 0fd3d81e: T-6111 (12-11 02:37, cross links dropped
at load), T-6070 part (07:24, save level 87), T-6119 (08:23), T-6080/T-6108, T-5834, T-6082, T-6062, T-5861, T-5687.
Only old saves take these paths, and community saves are the main supply of old saves a player opens.

## Is contention enough?

No. 14 claimed cores on 16 logical threads leaves the browser a fair share; at worst a few times slower. Going from
about 1-3 s to more than 174 s needs a 60-170x slowdown, and the Sydney load 30 s earlier ran at normal speed. A
starved worker would also still pulse, late. Her "the system felt laggy" and slower loads of other community saves can
well be contention; this one hang is not.

## Size of the save

Not known. The download carries no save ("save in file: none"), and the clock worker's part, which would hold the
network's counts, is the part that did not answer. To get it: the Asahikawa entry in the community browser (download),
or the server's entry for it; then list it under "Her saves" in docs/test-scenes.md.

## Same stage before

No earlier report of this step timing out (grep of notes/repeats.md, ARCHIVE.md, TASKS.md). Nearest precedent:
T-3238 (11-11), a player's Tokyo saves where the clock worker never finished `load` because a settle loop never
converged on one network shape (a thin local behind a frequent express); fixed by a cap. T-4072 added the load step to
reports and capped the mask wait, which is why this report names the stage.

## What the fix looks like

1. Get the save and run `TrackApi::load` on it natively (the scan or mend tests show how a save is loaded) with a
   timer around each part listed above. That names the part: an endless loop (like T-3238) or a slow path that grows
   with the number of old lines (mend per line with a full reload each time is a candidate).
2. Fix that part where its rule is wrong; a loop that waits for a fixed point gets a cap that reports when hit.
3. General: the whole load is one call that cannot say anything for as long as it runs, so a slow load and a stuck
   one look the same. The Rust load can post its own steps through a small imported hook ("mending old lines 12 of
   40") that also counts as alive for the watchdog; a report then names the inner part, and a slow but moving load is
   not failed.
4. A check that loads a handful of real community saves at older levels natively under a time bound would catch this
   kind of break when a load conversion lands. Today only the two T-3302 Tokyo saves and the mend test saves do this.

The 3-minute limit should not grow for a busy machine: it measures silence, and a busy machine slows a load without
silencing it. With step 3 in place a long but moving load would keep the card alive anyway.
