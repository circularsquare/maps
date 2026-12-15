# Plan: beta 0.5.0.4, track rework, edit speed and fewer rules

Kept by the trainworld orchestrator; rewritten in place as things land. Last updated 2026-12-15 15:20 by orchestrator 13.
0.5.0.3 shipped to the beta 12-15 ~09:30 (notes/plan-0.5.0.3.md). The live game is still 0.4.7.4.

## The aim for 0.5.0.4

Her goals in GOALS.md, track and performance first (her 12-15: "stay focused, finish track rework and edit speed before other
goals"). Track goes where the player clicks and nothing already placed moves (Track 1-7). Fewer track rules, because the game
handles more cases the same way (Track 8, 30% fewer than 118). A station is refused only in the listed cases (Track 9). The wait
after an edit grows with what the edit touches, not the save (Performance 1). Publishing waits for her yes.

## How the work is ordered

About three track tasks run at once (one structural chain, docs/orchestrator/track.md), each planned, checked, built, reviewed and
landed: roughly 6-8 track landings a day when things go well. App-only edit-speed tasks run beside them. The small rule removals
slot in between the bigger stages. Times are minutes of one agent.

| When | Task | What it does for players | Where it stands |
|---|---|---|---|
| Now | T-6578 | Platform changes keep the gaps you left (rework stage C) | Review fixes; quote vs charge on a joined station |
| Now | T-6579 | Passing tracks part from the line with one shape, stop before branches, crossovers and track-count changes (stage D) | Close check refused one new refusal; being fixed |
| Now | T-6544 | End loops run both ways again | Fixing the diagnosis list |
| Next | T-6562 | Hover and apply look only at the touched track (120) | Planned; waits for a track slot |
| Next | T-6563 | The map redraws only what an edit changed (70) | Planned and checked; after T-6544 |
| Next | Asia click slowdown | Later clicks on her Asia save back under 0.2 s (T-4442 wants 0.1) | Being diagnosed: 318-1300 ms on 12-15 |
| Next | T-6624 | Find the edit that moved a placed rail on NYC (seen twice 12-15) | Up next |
| Next | T-6664 | Rules page: five pairs of rules said once, E36 as an ordinary rule (20) | After stages C and D land |
| Then | T-6580, T-6610 | A single joined onto one track keeps its shape; adding a track back doesn't redo the station | After T-6578 |
| Then | T-6611 | Widening a single to double keeps its ramp | After T-6544 |
| Then | T-6657, T-6673 | An apply retries only nearby broken lines; the Lines and Stations lists redo only changed rows | After T-6562 / T-6563 |
| Then | T-6665, T-6667, T-6666, T-6668 | Rule removals: out-and-back stops by the quickest trip (15), Terminal crossovers stay removed (30), removals never refused (40), old saves load as they are (60) | Need plans |
| Then | T-6672 | Passing tracks become a thin wrapper over a station-only Add a track (about 2 landings) | Opus plan being written; after T-6579 |
| After | T-6670, T-6669, T-6671, T-6483 | Rule removals: one-way stations, tapping another platform, turnback spot by quickest trip, one stroke-join rule (60-90 each) | Need plans |
| After | T-6564 to T-6567 | Branches, crossovers, stations and Construct leave built track whole (edit speed) | Planned in notes/edit-independent-of-save-size-2026-12-14.md |
| After | T-6661 | Stations allowed where the track changes along the platform (several landings) | Needs a plan |
| After | Second rule pass | About 15 more rules to drop for Track 8 | Once the above land |

Not in 0.5.0.4 unless she says: T-6660 (the 5 m check, P4), T-4248 (180th meridian and poles, P4), T-6318 (high-speed beside
normal track), the fares follow-ons T-6531 and T-6532, T-6545, T-6491, T-6534, T-6366 (paused).

## Already landed for 0.5.0.4

T-6501, T-6362, T-6316, T-6420, T-6533, T-6540, T-6569 (12-14); T-6476, T-6481, T-6474, T-6462, T-6201, T-6515, T-6525, T-6542,
T-6543, T-6537, T-6556, T-6559, T-6576, T-6577, T-6634, T-6648, T-6519, T-6573, T-6640 (12-15), plus today's tooling.

## Before publishing

Cut a release branch, changelog and translations on it, new strings OK'd by her, one light smoke run, speed tests on the
three saves (her Asia save's clicks among them), her yes. Steps: the `publish` skill; timings: notes/release-timings.md.

## After 0.5.0.4

The beta exit conditions (docs/orchestrator/track.md "Scope"), then branches and short trips on the same plumbing.
