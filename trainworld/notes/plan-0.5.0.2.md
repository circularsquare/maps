# Plan: beta 0.5.0.2 and what comes after

Kept by the trainworld orchestrator; rewritten in place as things land. Last updated 2026-12-14 13:35 by orchestrator 12.
0.5.0.1's plan is notes/plan-0.5.0.1.md (shipped to the beta 12-13 00:38).

## The aim for 0.5.0.2

Real world network starts run their lines, and the beta's fixes since 0.5.0.1 reach players: removing track takes its
stations, quick stop clicks show up sooner, no sideways jump when drawing off a bundle. Release timing is loose: when
the blockers below are done. Publishing still waits for Anita's yes.

## What goes in, and where each stands

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6451 | Real-network packs' lines run again (no turnbacks were laid since strict routing) | Landed 12-14: Chengdu 0 of 23 lines running before, 23 of 23 after. Was the publish blocker |
| T-6434 | Chengdu's real network ships with lines 7 and 14 running | World data's: its data steps and ship, now that T-6451 landed |
| T-6330 | More than 99% of real world network starts' lines run | Done 12-14: 1,838 of 1,838 lines run as the starts load in the simulation; not opened in the browser |
| T-6441 | Removing selected track also removes the stations on it | Landed 12-14 |
| T-6426 | Quick stop clicks on a big save show up much sooner | Landed 12-14 (measured: 42-63% sooner on boblovespi's save) |
| T-6452 | Track drawn off a bundle has no sideways jump (her R6 wording; E36 dropped) | Landed 12-14 (bb8904853) |
| T-6428 | Weik's Singapore line reaches Kuala Lumpur, Padang Besar turns back | Done 12-14: checked in the game |
| T-6429 | No directions box on a desktop click in the platform picture | Done 12-14: desktop by her, phone tap in the game |
| T-6088 | Her Tallinn line shows one tram | Done 12-14: she sees one tram |
| T-6478 | **Was the blocker, a regression.** A branch joins the track clicked and moves nothing | Landed 12-14 (4bc1118d9), on 8800; she is trying it |
| T-6473 | Small gaps in lines where single track bends are closed | Landed 12-14 |
| T-6460, T-6462 | A stop click shows before its trains update, and is never refused for money | Simulation half landed 12-14; map half rebased, last checks and a benchmark left |
| T-6480, T-6201 | Trains stay on their track at turns and spread stations | Simulation half landed 12-14; the map half is building (Astra); goes in if ready |
| T-6484 | Shorter ramps where room is tight (120 m rail, 80 m trams) | Landed 12-14 |
| T-6511 | A crash report holds the real error, and leaving during a repair saves first | Landed 12-14 |
| T-6288 | R renames a selected bus stop | Landed 12-14 |
| T-6514 | The update dialog closes only with its buttons | Already fixed on master (a404df26b), checked 12-14 |
| T-6512 | Random track edits on real saves, for the two beta crashes | Running 12-14 |
| T-6472 | A station's preview, price and build agree | Landed 12-14 |
| T-6489 | Picked single tracks stay picked after part is built | Landed 12-14 |
| T-6310 | The beta shows its changelog on the landing page | Her board read of the changelog |

Also landed since 0.5.0.1 and going in: T-6442, T-6448, T-6440, T-6445, T-6443, T-6444, T-6446, T-6447, T-6453
(ferry ports list x), and the code health landings (no player change).

## Before publishing

- Done 12-14: she tested 8800 (4bc1118d9) and is happy, the branch near Nisu included; saves review (Neon): ship; her changelog read.
- The release branch is cut: tree rel0502, from 65d17dc9c, on freeze 20261214-114527 (kept). T-6462 and T-6201 stay out; T-6536 (the false same track twice warning) joins if it lands in time.
- Left: the changelog entry and translations on the branch, the speed tests on three saves, the build on 8800 with smoke, the real network packs converted with this release's repairs (T-6338), her OK on the new strings (ask -44), her yes.
- Open: a crash in net/costs.rs:434 from the crash hunt (T-6512). It holds the release only if players can hit it and it is new since 0.5.0.1. bzhc's crash is in 0.5.0.1 already, so it doesn't.

## Held until after it ships

Built meanwhile, landed after the release branch is cut, so the last round of testing isn't moving: T-6362 (stations apart from their track),
T-6491 (added tracks connect by themselves), T-6316 (outer platforms button), T-6495 (lines never pulled together), T-6485 to T-6488.
T-6476 and T-6481 (new track joins the track clicked) too: not a regression, the code behind them is from 12-11 and already in 0.5.0.1. Anita 12-14: "if they are
not regressions i think we can just not include them and try to get them in the next round."

## Beta exit conditions (when 0.5 stops being a beta)

Unchanged from 0.5.0.1's plan: no line newly not running on the community saves we hold; more than 99% of the real world
network starts' lines running (T-6330); first map, loads and edits within 20% of 0.4.7 on the three test saves; every
track tool usable by tap. They don't gate 0.5.0.2, which is another beta.

## After 0.5.0.2, in order

1. **Stop editing speed** (T-6311): T-6454 measures where a stop click's 1.4 s goes on boblovespi's save, then cuts the
   biggest part; T-6460 (her yes 12-14) shows the new stop list before the trains update.
2. **Code health** (her 12-13): the track and drawing areas' remaining findings (T-6455, T-6456), then the next areas.
3. **Then** the track model clean-ups and how lines and bundles are drawn.

## Not in this plan

World data's work (Europe's no-cut re-solve T-6263, T-5548, T-6386, T-5959) runs on its own track.
