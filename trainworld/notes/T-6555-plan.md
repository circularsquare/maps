# T-6555 plan: an added track follows its neighbour's real path

**Built in one landing with T-6554. The whole plan is notes/T-6554-plan.md** (causes, changes, tests, files, minutes).

T-6555's part there:
- **Rule:** the new rail is the neighbour's rail as drawn, plus 4 m, or 10 m where a platform edge faces it. The spacing changes only past the platforms.
- **Changes:** 1 (a new track takes its neighbour's pushes), 5 (`Network::beside`: spacing and stored ramps), 6 (short pieces), 7 (only the new track counts as laid). The 6 m change past the platforms itself is T-6571's.
- **Why not its own landing:** T-6554 stops the station working out its curve after an add. Today that is what gives a new track its push beside an island, so without change 1 those adds would start to overlap.
- **If the landing is cut short,** T-6555 is what stays open, with changes 5 to 7.

**Passing tracks** have another cause (notes/passing-tracks-shape-2026-12-14.md). It is mended in T-6570 and T-6571, beside T-6551. T-6554 then gives them this rule too, spacing from `Network::beside`.
