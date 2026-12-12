# Plan: beta 0.5.0.1 and what comes after

Kept by the trainworld orchestrator; rewritten in place as things land. Last updated 2026-12-12 16:45 by orchestrator 15.

## The aim for 0.5.0.1

More of the old saves' lines run on their own. The beta's biggest complaint is opening an old save and finding lines
that no longer run, because the new track model needs a real crossover where a line turns back. 0.5.0.1 should get
the game to build those crossovers in more cases. Release timing is loose: tonight if enough lands, otherwise when it
does. Publishing still waits for Anita's yes.

## What goes in, and where each stands

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6299 | Old saves' lines with no room to turn back keep a 0.4-style turnback | Landed 12-12 (Korea stopped lines 30 to 13) |
| T-6335 | Real world network starts run their lines again (1,714 of 1,838, was 9) | Built and checked in the browser; full tests running, then lands |
| T-6332 | Old saves' two-way lines get a return trip so a crossover can be found; old one-way-only rings load One way | Built; a review fix and a diagnosis fix in; full tests running |
| T-6323 | Room for a crossover just past where tracks merge | Started 12-12 16:41 (Astra) |
| T-6281 | Old saves' count lines get their weekend rates worked out again | Landing |
| T-6337 | Why the held community saves (Korea, Asahikawa, day-212, Melbourne) still have stopped lines | Not started: diagnosis next, after T-6332 and T-6335 land |
| T-6300 | A line that can't get a crossover still runs, with a quiet alert and a build button | Not started (plan first); likely after 0.5.0.1 |
| T-6333 | A longer crossover search after loading (8 Korea lines) | Not started; after T-6300 |
| T-6315 | A station clicked near a track end goes against the end | Landed 12-12 |
When (her 12-12 ~18:00): "i'd like to wait for 6342, 6349 and then go". Release prep starts once both land; the publish waits for T-6337's findings too (her: 'might be worth waiting for that'). T-6353 (stopped lines retried once on each new update, her 'quite important') goes in if it lands in time.

Release shape (her 12-12 evening): 0.5.0.1 goes out on the beta branch as its own update with its own changelog; the 0.5 and 0.5.0.1 changelogs may go out at the same time. If that isn't simple with the changelog tool, release them as one.

0.5.0.1 is another beta: the beta exit conditions below don't gate it (her 12-12). An old save's one-time repair load has its own goal of about 5 minutes and doesn't count as a load for the 20% rule (her 12-12; T-6337 timed Asahikawa day-324 at 141-146 s and Korea at 290 s).

Before publishing: the real network
packs converted once with that release's repairs (T-6338, her yes 12-12; or, if the script isn't built, a fresh Osaka
start checked to show T-6244's converting bar moving through its ~20 s repair: the bar counts only "passing tracks" and
"mending old lines", so uncounted decode-time repairs would show as the plain game stage), the changelog for Anita's look, and her yes.

## Beta exit conditions (when 0.5 stops being a beta)

- No line newly not running on the community saves we hold.
- More than 99% of the real world network starts' lines running (T-6330, Anita 12-12).
- First map, loads and edits within 20% of 0.4.7 on the three test saves.
- Every track tool usable by tap on a phone (T-6295, T-6331).

## After 0.5.0.1, in order

1. **Lines keep running.** Whatever the Korea probe and the real world network starts (T-6330) turn up; the alert
   for a line that still can't get a crossover (T-6300); loading skips lines saved broken (T-6324).
2. **Stop editing speed.** Belgrade's long line: 18-42 s a click on master against 0.7-1.6 s on 0.4.7.2 (T-6320).
   Fix: T-6342 (bounded slot search: 17-25x faster, about 0.7-0.96 s an add natively; redesign after review), T-6346
   (loop offers wait, landed). Her 12-12: close to live is fine for now and publishable as a decent improvement, so
   T-6345 (click reuses the hover's pick, then the 20% bench) is P2, not a publish blocker.
3. **Editing does what you clicked.** T-6283 (plan 3 checked; L1 starts after T-6342 so it can't bring the slowness back), T-6343 (a branch leaves from the track it branches off); T-6314 (the Palmeiras-Barra Funda line, Connor's São
   Paulo save now in hand).
4. **Phones.** Landed: T-6295 direction box, T-6331 finger drag, T-6339 icons, T-6344 shorter number boxes.
5. **Direction and crossover marks only when needed** (T-6301).
6. Then the track model clean-ups, then how lines and bundles are drawn (T-6166, T-6238, T-6176).

## Not in this plan

World data's work (Europe's re-solve and the country rebuilds) runs on its own track; T-6327 is the one piece the
trainworld side builds for it.
