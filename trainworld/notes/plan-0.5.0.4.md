# Plan: beta 0.5.0.4, speed and features

Kept by the trainworld orchestrator; rewritten in place as things land. Last updated 2026-12-14 15:05 by orchestrator 14.
0.5.0.2 shipped to the beta 12-14 at 15:00 (notes/plan-0.5.0.2.md, tag v0.5.0.2, freeze 20261214-114527).

0.5.0.3 became a hotfix for track faults (Anita 12-14 16:08, notes/plan-0.5.0.3.md); everything below moved here.

## The aim for 0.5.0.4

Track goes where the player clicks and nothing already placed moves. Riders pay the fare they chose by. Trains stay on
their track. And real features, not only fixes: Anita, 12-14: "this next push 0.5.0.3 can maybe include more of the actual
features like what we discussed. and also of course the remaining bugs we have filed. maybe all of it. can be a few days
until we publish it perhaps." So the features below hold the release; publishing waits for her yes.

Anita 12-14 16:25: hold off starting the edit speed work (T-6556 to T-6567) until the crash fix (T-6569) is done and tested.

## First: each track stores its own shape (her yes 12-14 19:30)

The track rework from Fable's read (artifacts/trainworld/scratch/orchestrator/simplify-track/fable.md; Carbon checking it): a station moves and
joins its own tracks only when the player edits that station, writes their shape once and never works it out again; an added track copies its
neighbor; passing tracks are added tracks with one fixed parting. About 7 landings: checks first (T-6519, T-6573), then stored per-track
shapes (a save level), station edits that write once, passing tracks and loops, the rules page. Her calls: DECISIONS Track 12-14. It replaces
T-6518, the rest of T-6570, T-6574 and probably T-6534 and T-6479; no more fixes near stations go in before it. An Opus planner splits it into
tasks once Carbon's check is in.

## Next: speed that doesn't depend on the save's size (her 12-14, on her North America save)

- **Edits, blueprints first.** "nothing that truly and finally and completely separates build response times from scaling with save
  size. we really want like a robust solution here." Fable is designing it (notes/edit-independent-of-save-size-2026-12-14.md).
- **Loading a focused city.** 40 s for New Haven, about 3 min for larger ones: "this shouldn't be scaling with save size". Opus is
  finding out why (notes/city-load-scale-2026-12-14.md).

## The features (from her 12-14 talks)

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6542, T-6543 | Lines end on one platform or any (the A bubble) | First half building; the A bubble has her yes |
| T-6537 | Loop lines never wait to turn, and riders stay on past the end | Planned, her yes on the running cost; after T-6462 and T-6201 |
| T-6544, T-6545 | End loops run both ways, at one or both ends; 0.4 saves get it back | Planned; after T-6543 |
| T-6318 and its line | High-speed and ordinary track, and different kinds of stations, side by side in one bundle | Three landings planned, both questions answered yes; plan check running; after T-6501 and T-6534 |

## What goes in, and where each stands

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6362 | A station can sit over a mix of built and blueprint track | Landed 12-14 (63c438657) |
| T-6316 | Side platforms on only the outer tracks of wide track | Landed 12-14 |
| T-6420 | Older copies of a game open when the browser can't read the newest | Landed 12-14 |
| T-6533 | Add a point where you click on the track, key P | Landing 12-14 |
| T-6501 | Extending track never moves a station's placed track | Review fixes, Neon |
| T-6534 | Ramps can start while a station's tracks are still spread | Written; rebases onto T-6501 |
| T-6476, T-6481 | New track joins the track clicked | Planned; after T-6501 |
| T-6491 | An added track connects by itself | Planned; after T-6476 |
| T-6525, T-6531, T-6532 | Riders pay the fare they chose by, one base per trip, with a top limit | First one in review fixes |
| T-6462 | A stop click shows its path before trains update | Finished but for one check and a benchmark |
| T-6201 | Trains are drawn on their own track | Reviewed; New York check left |
| T-6515 | Broken routes are easier to find on the map | Simulation half written |
| T-6542 | Each platform of a terminal turns its own trains | Building, Neon |
| T-6366 | Old lines over 5% longer after conversion are listed | Building, Neon |
| T-6474 | No false "will stop at another platform" warning | Planned; after T-6501 |
| T-6540 | Save and quit right after opening a game keeps it | Review fixes, Astra |

## Before publishing

Cut a release branch, changelog and translations on it, new strings OK'd by her, one light smoke run, speed tests on the
three saves, her yes. Steps: the `publish` skill; timings: notes/release-timings.md.

## After 0.5.0.4

The beta exit conditions (docs/orchestrator/track.md "Scope"), then branches and short trips on the same plumbing.
