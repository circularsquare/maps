# Profit view: what one colour covers (read-only look, 2026-12-11)

Her question: does Profit colour each stretch between stations, or one value along a whole line up to junctions?

## What the code does today (app/src/game/stretchMoney.ts)
- One coloured piece is a "track stretch": built track between stations, junctions and track ends (`trackStretches`).
  Every edge in it gets the same colour. Painted per edge id (main.ts line 380, shader u_profit).
- The number is the stretch's fares divided by its costs (running trains + upkeep), ratio 0 red .. 1 break-even .. 3x+ blue
  (T-6100 will stretch the scale to 1000%).
- Fares reach a stretch by passenger-km on it (so a busy middle earns more than a quiet tail); running cost by km;
  upkeep by edge, with each station's upkeep split half to the stretch either side. So the design DOES vary along a line.
- The stretch walk stops only at nodes with `platform > 0` that have exactly two built edges, or at nodes with a
  different edge count (junction, end).

## History
- Built as T-2420 (design T-2411, notes/T-2411.md), commit 184937ae0, 2026-11-04: "colours each stretch ... between two stations or junctions".
  Ratio rule decided as T-2440 (commit fac6820ca, DECISIONS.md 2026-11-04, her ask). Both were per stretch between stations from day one.
- `trackStretches` has never been edited since (`git log -G` shows only 184937ae0). No task or decision of hers changed the grain.
  Later Profit tasks (T-2452 buses, T-3403 return legs, T-4228 edited lines, T-5829, T-6100 colour scale) did not touch it.

## Likely cause of what she sees (inferred from code and history, not run)
- The track rework (branch tw/track, merged into master 2026-11-29, c1054b64c T-4521; T-3961 turns old station nodes into
  "anchor" stations on load) stores a station as an anchor on a piece of track, not as a node that cuts the track in two.
  The walk in `trackStretches` only cuts at station nodes in the track, so mid-line anchor stations no longer end a stretch.
  Stretches then run junction to junction, which matches "same ratio the whole way unless I branch".
- So it looks like a side effect of the rework, not a decision. I found nothing in DECISIONS.md or ARCHIVE.md choosing it.
- Not verified in a running game; confirm by checking whether a mid-line anchor station node is an end of any edge in WorldView.

## Fix idea (not done)
- Cut `trackStretches` also at anchor stations (platform on a piece, `node.anchor` set): split that edge's figures at the stop
  position. Stretch money by stop-to-stop is already computed per line (`stretchEdges` pieces by `stopS`), so the per-stretch
  fares and costs could be kept per line piece instead of per whole edge chain.
