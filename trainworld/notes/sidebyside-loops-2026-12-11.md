# Side-by-side bands loop (W 4th St) and keep a gap (Times Sq), 2026-12-11

Her report on 8800 (0a5fb3ce2), NYC, Line view: `artifacts/trainworld/review/her-8800-2026-12-11/w4th-wiggle-mid.png`
(orange and blue bands braid into a figure-eight between W 4th St and W Houston St), `w4th-wiggle-close.png`,
`times-sq-kink-mid.png` (red and yellow kink north of Times Square), `times-sq-kink-close.png` (a red double and a
yellow double side by side). Read-only diagnosis; no code changed.

## Save used
Her 8800 save is not downloaded: the newest `trainsworld-*.save` in Downloads is helsinki-day-107. Her shots do not match
`trainworld/T-007-real-nyc.save` exactly (her station names "W 4th St", "W Houston St", four tracks, MTA colours; T-007
has "W 4 St-Wash Sq", no station at Houston on the 6th/8th Av trunk, one edge per line, other colours). Everything
below is measured on T-007's same two corridors. Her save would confirm it on her layout; per CLAUDE.md the
orchestrator asks her for it.

Scripts (read-only, `artifacts/trainworld/scratch/diag-sidebyside/`): `dump.mjs` loads a save headless the way
`scratch/t6077/tb.mjs` does (needs `set_load_level` from the header, or no line runs) and dumps every line segment's
band (slot shift, metres to the ribbon's middle) between two points; `analyze.mjs` lays each line along the stretch
every 20 m, draws it at a line width W in metres (with T-2141's `ribbonPull` cap, or `NOPULL`, or `RIGID` = one middle
per place plus slot) and reports order swaps and the gap error against the slot pitch. Outputs: `ord*.txt`,
`pull*.txt`, `rigid*.txt`, `tsq*.txt`.

## What the bands do at W 4 St (T-007, 9 lines A A B C D E F FX M, W = 20 m, about her medium zoom)
- Slots hold still from 60 m south of the station to 420 m (F B A A FX E C M D, pitch 0.8 lw), apart from C and E,
  whose slots swap at the station and swap back 100 m later (a real slot flip-and-back, both blue in MTA colours).
- The drawn order still churns: B/A10 swap at +20 m and back at +120 m, FX/C swap at -80, back at -40, again at +20,
  M/D swap and back, F/A10 swap and back north of it. These are orange/blue loops with no slot change.
- Why: each line places the ribbon's middle itself, and they disagree by 15-20 m at the station and 27-48 m north of
  it (`middles ... spread` in `pull20.txt`); 200 m south, where the tracks run parallel, they agree within 1-3 m.
- Near Houston the 6th Av lines (D, M, FX) leave eastward and cross the 8th Av lines once: their tracks really cross.

## Three faults, one invariant broken
Invariant the bands should keep: **inside a ribbon, a band is drawn at the ribbon's middle at that place plus its slot;
the middle is one value per place, the same for every line; the track a stroke happens to be drawn on never enters
it.** Then bands cross only where slots change, which T-2058's order already limits to partings.

1. **Each track works out its own middle** (`ribbonSlots.ts#context` `placeAt`): offsets to the tracks beside it at
   this sample are local (`S.off`), but every other track of the ribbon gets the pair's offset averaged over the whole
   stretch they are beside (`read.pair`), or 0 when the two are never directly beside. So at W 4 St the 8th Av lines
   put the middle near their own tracks and the 6th Av lines near theirs. `lineBands.ts#ribbonAt` already walks the
   same ribbon with chained local offsets (`off`), used only for the 70 m span test.
2. **The metres are eased like a slot change, per line** (`ribbonSlots.ts#easeChain`, `put` splits pieces on 1 m of
   metres, `MID_TOL`; `sweepKnots` eases every such step over 250 m + 50 m a line, up to 800 m, placed by each line's
   own chain). A band is its own track plus those metres, so while the track splays round a platform or crosses
   another in 100 m and the metres follow over 600 m, the band follows its own track. D's metres at W 4 St run as a
   500 m S-curve while the right value changes within 100 m. T-2140 (11-03) had made the lines of one ribbon change
   take one placement (`alignChanges`); that went with `bandSweep.ts` in T-6078 and T-6077's per-chain eases.
3. **T-2141's ribbon pull cap** (`bandConstants.ts#ribbonPull`, `RIBBON_PULL` 0.4 lw, tanh): a band is pulled toward
   the middle by at most 0.4 line widths, so where tracks are further apart than that the ribbon loosens into each
   track's lines on their own track. Wherever the slot order differs from the tracks' order on the ground (it does at
   W 4 St: F has the first slot, its track is sixth), loosening and tightening along the way crosses and uncrosses
   bands.

Check with the model (`RIGID`: one middle per place, the middle of the tracks there, every band at it plus its slot):
W 4 St to Houston has no swaps at W = 12, 20 or 30 m; what is left are slot changes only (tracks joining north of the
station, the C/E flip, the 6th Av leaving, the 8th Av reordering after Houston), the same at every zoom.

## Her rule: "don't swap if they'd swap back very quickly"
- It fits one part: the C/E slot flip-and-back (100 m, inside one 9-line ribbon). "Quickly" is a length along the track:
  shorter than the ease that would carry the swap, `SMOOTH_M` 250 m + 50 m per line beyond two, at most 800 m (600 m
  for this ribbon). That is the existing rule "a narrower stretch shorter than its eases keeps its place" widened
  from ribbon size changes to order changes. To keep lines agreeing it belongs on the ribbon's order
  (`lineBands.ts#ribbonAt` / `networkOrder`: a place's order differing from one equal order on both sides for less
  than that length takes it, like T-2132's hold), not on each line's chain. About 30-45 min. Why C/E flip at the
  station was not traced; most likely the Copeland ranking over a different set of tracks there.
- It is not the simplest model for the loops: most of them (B/A, FX/C, M/D) are not slot swaps at all, so the rule
  would leave them. The invariant above removes them; her rule is then the small extra for real order blips.

## Times Square gap (her second ask)
- T-007, Times Sq to 49 St: the 1/2/3 tracks and the N/Q/R/W tracks are about 20 m apart and form one 7-line ribbon from
  about 120 m to 480 m north. Red lines place the middle at their own side, yellow at theirs (10-20 m apart, N alone
  8 m off the others at 300 m), and each is pulled at most 0.4 lw (8 m at W = 20) toward it. The gap between red and
  yellow is the track spacing minus the two capped pulls, and it changes as the spacing does: the kinks.
- Gap error against the slot pitch (16 m at W = 20), 140-460 m: today mean 23.5 m; with the cap alone removed (her
  "quick tune") still 19.1 m, since the middles disagree; with one middle per place 0.3 m. At W 4 St the same: 7.5,
  4.5, 1.1 m.
- So it is a quick tune only after fault 1 and 2: then `ribbonPull` returning its input (no cap) makes the gap between
  red and yellow exactly the in-pair gap (`BAND_GAP_PX`). What the cap removal touches: every reader goes through
  `ribbonPull` / `RIBBON_PULL_GLSL` (stroke shader `rendererShaders.ts`, trains, `pick.ts`, one-way chevrons
  `oneWayMarks.ts`, `bandShiftAt`), so one change; it reverses T-2141 (her Paris shots: a held ribbon drew lines up to
  25 m off their own track at z15-16). Held and wide ribbons (up to 50 m `HOLD_M`, 70 m `SPAN_M`) would again draw
  lines off their tracks there. Her Times Sq ask reads as choosing that.
- T-6143 does not change this: its plan keeps the side-by-side slots, their fold and T-2141's `ribbonPull`
  (notes/T-6143-plan.md, "Not tracks, kept"); it only moves lines and trains on a double's own two tracks.

## Earlier report
Her 11-03 look (T-2126): "a weave at Saitama", the braid of green, green and yellow (notes/T-2058.md 3d). Fixed then
by T-2132 (metres drawn at the zoom in view, the hold) and T-2140 (one placement per ribbon change). T-2140's rule is
gone since T-6077/T-6078 (12-10). T-6117 (12-10, lines swap sides zoomed out) was a different cause (the way-out frame).

## Open tasks
None removes it. T-6143 keeps ribbonPull and the slots; T-2292 is the schematic; T-5907 is dark bands on the base map.

## Fix (one task, Opus: the plausible-wrong-answer kind)
1. `lineBands.ts#ribbonAt`: the middle once per place from the walk's chained local offsets; each member track's metres
   to it stored with its shape code per sample (`RibbonPool`); `RibbonRead.mid(e, i)`. `ribbonSlots.ts#context`
   `placeAt` reads it; the `trOff` / `read.pair` fallback goes. About 45 min.
2. `ribbonSlots.ts#easeChain`, `#sweepKnots`: pieces by ribbon, slot and sign only (`MID_TOL` goes); the metres read
   at every sample bound as a knot, never eased; where they jump (a track joins or leaves, always with a slot step)
   they mix with that step's weights. Traffic reads the same knots. About 60-75 min.
3. `bandConstants.ts#ribbonPull` and `RIBBON_PULL_GLSL`: no cap. 15 min plus her yes (reverses T-2141).
4. Her rule on the ribbon order (above). 30-45 min.
Total about 2.5-3 h. Checks: `src/map/ribbonSlots.test.ts`, `checks/t2222-band-sweep.mjs`, `t4153-net`, and a new
property in the ribbonSlots test: at every place, every line of a ribbon reads the same middle.
