# T-7911 landing 4: one list from two reviews (Neon and Astra, 12-29)

Reviewed: `claude/t-7911-l4` at 868a49351, with landing 3's mends (a576cbe90). Both read the code only; nothing was run, so check each
point against the code before changing it, and say in the report which were real.

**Landing 3's six points:** five settled. The fifth is left for our side: the conversion test writes today's save and labels it old. We run it on
players' saves here before landing 3 goes in; nothing for the cloud builder.

## Fix on claude/t-7911-l4

1. **Loops that turn past the station.** `TurnEnd::at` (platforms.rs:116), `need_met` and `end_runs` (turns.rs:1401-1433, 1500, 1590) pair a
   run's arrival with the other run's departure. On a balloon loop the same run goes on (`service/build.rs:583`, `ls.after(r)`). As it is, a one
   way balloon has no way out, so every other platform is refused with "No room for a turnback crossover", and crossovers it needs can be cleaned up.
   Neon's fix: `let dep = if balloon { r } else { 1 - r };` in the three places. One helper for the pairing is better than three copies.
2. **Crossovers offered at the other end.** With automatic crossovers off, a click at one Terminal calls `ensure_terminal_scissors` for both ends
   (crossovers.rs:367-382), so the player can pay for a crossover at the end they didn't touch. Ask only for the clicked station.
3. **No circles at a dead end with one track in and one out.** The station's buttons need two arriving platforms (platforms.rs:56-75, 1575-1586;
   stations.rs:704), so there the second turning platform can't be clicked, against R93. The turning end should say which platforms get a circle.
4. **A blueprint crossover stays behind** when automatic crossovers are off and the platform that needed it is taken off (crossovers.rs:297-322,
   turns.rs:344-355). Clean up unused planned crossovers whatever that setting says, in the same undo step. Built ones stay, as today.
5. **A click refused for another platform's fault.** The check covers every platform chosen before, so one that already can't be reached blocks
   adding a good one (turns.rs:1417-1431). Check the clicked platform, and those that worked before this click; leave the others with their existing sign.
6. **Work per hover.** A dry click with blueprint cleanup can look at every rail line and its turning ways (turns.rs:359-379, 1647-1655). Look only at
   lines that use the crossovers in question. (The page laying out all station marks when the pointer changes circle is older, and belongs to T-8333.)

Each fix with a test that fails without it.

## Not for the cloud builder

- A normal line's middle stations have no circles, so choosing a platform there needs Exact stops: a design question, with the track lead since 12-29.
- Seven crossovers for four platforms, and a refusal when only the outermost platform is left with automatic crossovers off: landing 6.
