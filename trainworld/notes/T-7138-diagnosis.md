# T-7138 diagnosis (d7138, 2026-12-19): are the red banners real, and why agents miss them

Her save `artifacts/trainworld/scratch/orchestrator/na-1219/north-america-day-861.save`, her build 9085 = 3cf521f8d (T-7025's
landing). Reproduced on master (9218) on my own Vite :6171. Probes, output and pictures: `artifacts/trainworld/scratch/d7138/`
(perview.js per view terms, ends.js drawn ends, `venice-line224-z15.7-marked.png`).

## What raises the banner
- `workers/clockInvariants.ts`: the sim's I1-I5 (`check_invariants_lines`, `check_invariants_edit` for I3/I4) plus two TS
  checks of I5: `i5Breaks` (railPolylines.ts: parted rails over `I5_JOIN_M` 0.5 m, stands over 2 m) and `drawnJoinBreaks`
  (map/drawnJoins.ts: "drawn gap" when two consecutive stroke ends sit **over 1 px** apart at the worst of six views:
  z12 at max line scale, z12, z14, z15, the close view about z15.7 (1 px per metre), the close view at min scale).
- Sweep: every line once after opening ("since opening"), then 5 lines/s while quiet, changed lines first ("found later").
- Shown by `ui/InvariantPill.tsx` only where `INVARIANTS_ON`: dev Vite, 8800, or `?invariants=1`; `?published=1` turns it
  off (game/localExtras.ts). Beta and live players never see it. Her diagnostics download carries no banner rows.

## Today's breaks
| Break | Real or noise | Evidence |
|---|---|---|
| Line 5 (224), Venezia Mestre, pieces 8113 <-> 8111, 5.32 px (her build), **16.00 px on master** | **Real**, visible | At z12-z15 both ends agree; at the close view piece 8113's end is pulled 15.9 px sideways. Screenshot at z15.7: the grey line stops with a round cap at the station box edge and restarts one line width lower (marked picture). |
| Line 4 (223), same spot, 2.00 px | Noise | Only at the close views. A single meets a pair stroke and is drawn 2 m off the pair's middle, inside the pair's ink (8.6 px line). The pair end reads lane 0, so the half-spacing allowance in `joinGapPx` is 0. |
| Line 5 (238), Adapazari Hanlikoy, 3.99 px, found later | Not reproduced | Master's opening sweep doesn't flag it and the z12-z17 shots look whole. It came after she built the line; not checked further. |

Cause of the real one: T-7025 (3cf521f8d) added `shared_mid_at` (sim/src/track/drawn.rs ~204). For a single that meets a
double it returns `-off_at(s)`, the single's offset from **its own piece's centre line**, and the readers pull the stroke
that far toward it at close zoom (`lineShiftPx`'s doubleMid term). Piece 8113 is a single 16 m off its piece centre (a
station spread at Mestre), so `mid` = -16.0 m at both ends (short piece, so the 30 m fade is full). T-7104 (rail-cover floor
gone, e3e39de4a) grew the same pull from 5.3 to 16 px. Seoul line 6's 5.32 px banner in T-7102's run is the same number on
the same build: very likely the same cause (not checked).

## Recent kinds, real or noise (from notes; diagnostics have no banner rows)
- I5 drawn gap: 12-14 NA, far-anchor float32 direction (real, under 1 px seen; T-6550). 12-18 NA, check double-counted the
  rail offset (noise, 38 places; T-7029). 12-19 Leeds, ribbon slot swap at a station split (real, 4-8 px; T-7090). Today:
  1 real, 1 noise.
- I5 parted rails: 12-14 NA float32 (real, under 1 m; T-6550). I3 Niigata infinite rail move (real; T-6439). Tallinn
  alignment (15 real, 5 false; T-6473). Seoul routed rows apart 7.6 m / parted 6.01 m (T-7102's run, 12-19): unfiled.
- Overall most banners were real disagreements; the noise was check bugs fixed each time. The 1 px threshold is too
  tight for "gap": a step under about a quarter of the line's drawn width shows no break between two round caps.

## Fixes I'd plan
1. **Fix the drawing (Line 5 Venice, real):** the pull toward a double's middle is measured from the double the single
   meets, and never exceeds that double's half spacing (lane x 2 m). A single offset more than that from its own centre
   line gets 0. One place: `shared_mid_at`. Done when her save opens with 0 drawn gaps at Mestre and Seoul line 6.
2. **Fix the check (Line 4, noise):** "drawn gap" counts a step only past max(1 px, a quarter of the drawn line width at
   that view), and a pair end uses the pair's half spacing as its allowance. Keep 1 px for true gaps between caps.
3. **Diagnostics carry the banner:** add `invariantBreaks` to the diagnostics export, so her download has them.

## Why agents don't catch them, and the change
- Agents do see banners when they open a save that has one: lib/play.mjs fails standing checks at close
  (`failOnInvariant`), and play.mjs fails a call on a banner that appears after `start`. But play.mjs lists banners present
  at start as "known invariant" and never fails on them, and orchestrators wave them off ("predate the edit", T-7102).
  Nobody files them.
- Most agent runs are on new games, the NYC real save or fixtures; her faults sit on her big saves (NA, Seoul, Leeds).
  `held-saves.mjs` opens her saves but is WASM only: it never runs the TS drawn check, where most of these live.
- Change: (a) play.mjs `start` fails on any banner unless started with `--banner-task T-####` naming an open task, so a
  banner can't be waved off without a task. (b) A Node check (no browser) that opens each held save, builds the lines the
  way the clock worker does and runs the same sweep (`check_invariants_lines`, `i5Breaks`, `drawnJoinBreaks`), failing on
  any break; run at landing for changes under app/src/map, workers/railPolylines.ts or sim/src/track.

## Her raising it
Since the banner came (T-5477, 12-05) she has brought it up at least six times: 12-13 Niigata I3, 12-14 Tallinn, 12-14 NA,
12-18 NA (same Mestre spot), 12-19 Leeds, 12-19 today. Each was fixed one cause at a time; none added a check that would
have caught the next one before her.
