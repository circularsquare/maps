# Plan: beta 0.5.0.1 and what comes after

Kept by the trainworld orchestrator; rewritten in place as things land. Last updated 2026-12-12 12:40 by orchestrator 11.

## The aim for 0.5.0.1

More of the old saves' lines run on their own. The beta's biggest complaint is opening an old save and finding lines
that no longer run, because the new track model needs a real crossover where a line turns back. 0.5.0.1 should get
the game to build those crossovers in more cases. Release timing is loose: tonight if enough lands, otherwise when it
does. Publishing still waits for Anita's yes.

## What goes in, and where each stands

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6299 | Old saves' lines that have no room to turn back get a crossover, or keep a 0.4-style turnback as a fallback when a save from an older version loads | Test on the real Korea save running; then the build |
| T-6332 | Old saves' two-way lines that never stored a return trip get one, so the game can look for their crossover (6 Korea lines). Rings that can only run one way load as One way (3 Korea lines, Anita's 12-12 yes) | Causes confirmed on the Korea save; plan written, being checked; builds after T-6299 lands (about 75 min) |
| T-6333 | When the crossover search runs out of steps, the game tries again with a longer search after the game has loaded (8 Korea lines) | A longer search at load finds them but nearly doubles Korea's load time, so it moves to after loading; after T-6300, likely after 0.5.0.1 |
| T-6323 | Room for a crossover just past where tracks merge | Planned and checked; starts once T-6299 lands (same file) |
| T-6283 | Stops on a loop keep the order clicked; the loop runs once; Sort stops fixed on loops | Bug reproduced; fix being built |
| T-6315 | A station clicked near the end of a track goes against the end, and lengthens back from it | Being built |
| T-6279 | Late timed trains and their next departure | Closed, nothing changed: the fix made expresses run through locals, and the real saves show no missed departures on weekdays. The weekend gaps on Helsinki go to T-6281 |

Release shape (her 12-12 evening): 0.5.0.1 goes out on the beta branch as its own update with its own changelog; the 0.5 and 0.5.0.1 changelogs may go out at the same time. If that isn't simple with the changelog tool, release them as one.

Before publishing: the speed check on the three test saves (loads and edits within 20% of 0.4.7), the changelog
for Anita's look, and her yes.

## Beta exit conditions (when 0.5 stops being a beta)

- No line newly not running on the community saves we hold.
- More than 99% of the real world network starts' lines running (T-6330, Anita 12-12).
- First map, loads and edits within 20% of 0.4.7 on the three test saves.
- Every track tool usable by tap on a phone (T-6295, T-6331).

## After 0.5.0.1, in order

1. **Lines keep running.** Whatever the Korea probe and the real world network starts (T-6330) turn up; the alert
   for a line that still can't get a crossover (T-6300); loading skips lines saved broken (T-6324).
2. **Stop editing speed.** Players wait 10-20 seconds per click. T-6320 is measuring where the time goes on NYC,
   Tokyo and Belgrade against 0.4.7.2; then the fix the numbers point at (T-6321 panel rows first, or T-6322 a bounded
   slot search).
3. **Editing does what you clicked.** T-6283 and T-6315 above; T-6314 (the Palmeiras-Barra Funda line, Connor's São
   Paulo save now in hand).
4. **Phones.** T-6295 (a box with direction buttons for each track; plan checked, ready) and T-6331 (drag a selected
   point with a finger).
5. **Direction and crossover marks only when needed** (T-6301).
6. Then the track model clean-ups, then how lines and bundles are drawn (T-6166, T-6238, T-6176).

## Not in this plan

World data's work (Europe's re-solve and the country rebuilds) runs on its own track; T-6327 is the one piece the
trainworld side builds for it.
