# T-4687 Peru replan: why 22 retired, not 8 (diagnosis, 2026-12-11, read-only)

Premise of the dry run (11-29, redone 11-30 with hma kept): Peru's unit people and unit outlines would be the same when the
job ran, so the only changes would be the mountain gate's (8 retired: tru hac stp cja jex sbt viu utc).

Test: same code as the job (today's tree), same input plan (fc49a241d, the plan just before the job's commit 6cd40235e,
hma already drawn), with Peru's census people switched off (`census_isos` minus PER), one core, 9 min.
Script and output: scratchpad diag-pe/ (`dry_nocensus.py`, `nocensus.log`, `nocensus.json`; `job.json` is 6cd40235e's plan).
- Census off: 12 retired (tru piu sbp hac stp cja jex sbs pbd sbt viu utc); cyl, lco, ccl, hau, csc, sbq, huz, moy, hal,
  mpo stay as shipped. The job (census on) retired those 10 too, so **10 of the 14 extra come from Peru's census switch**:
  T-2714 (631d96ce9, 12-06) gave PER `module admin_totals`, so the planner now groups on INEI 2025 people (the job log's
  "PE plan people (T-2296)" line; the 11-29 log has none). Same units, new people: Ica 0.85M to 1.03M, Coronel Portillo
  0.47 to 0.62, Maynas 0.70 to 0.57. Results: Huancavelica joins Huancayo, Puno joins Juliaca, Moyobamba joins Tarapoto,
  Lambayeque leaves Chiclayo (alone, 0.40M), Canchis/Espinar/Chumbivilcas leave Caylloma for Cusco, La Convencion joins
  Satipo, Huaraz and Huanuco regroup. T-2714's note planned Peru as "plan_edit then rebuild, no replan", and nobody re-ran
  the T-4687 dry run after it landed.
- The other 4 (piu, sbs, sbp, pbd) move even with the census off, so they come from plan inputs changed after 11-30, not
  the gate: on GHSL alone Talara's people went 128,264 to 140,552 and the Zarumilla-Tumbes border 67 to 76 km (unit outlines
  on the Ecuador border changed, likely the 12-07/12-08 plan state rebuild, 575aed4dc / T-5756), and Talara and Tumbes now
  "wrap" every join, so Piura and Sullana regroup; on the altiplano San Antonio de Putina no longer joins San Roman, so Puno
  does. Not traced to a single commit.
- The gate itself behaves as designed: the 8 intended retirements are all in the 22, and Trujillo (9 units), Cajamarca (11),
  Jaen (9) and Canete (2, alone) come out with exactly the units of the 11-29 dry run. hma kept, as she asked.

Of the 22: gate-intended 8 (tru hac stp cja jex sbt viu utc, though hac's and stp's successors now also differ by census);
census 10 (ccl hau csc sbq huz moy cyl hal mpo lco); changed plan inputs 4 (piu sbs sbp pbd). None is a code fault.

Next: (c), Anita's call. Peru's new map is 24 zones plus Lima and Arequipa, against the 30 on the map she approved 11-30
(zonediff "Peru 31 to 30"), and much bigger merges: Juliaca with Puno 1.45M, Huancayo with Huancavelica 1.37M, Tarapoto
with Moyobamba 1.28M, Piura with Morropon 1.46M. Redraw the zonediff from 6cd40235e's plan and ask her. My lean is yes:
it is the planner's own rule on the census she already chose for Peru, and every Peru row needed a rebuild under T-2714
anyway, so the build costs the same. If yes, (a): the retire + build as in t4687-pe-build's hold. If no, undo means putting
Peru's 31 rows from fc49a241d back into the live plan (no tool splices one country; later jobs have written the file since,
so no git revert), then keep.py on the shipped rows she wants kept, and a fresh dry run before the replan.

Loose ends either way:
- lim, are and hma still have module None, archetype D and GHSL people; T-2714's `notes/T-2714/plan_edit_PER.json` names 31
  rows, 22 of them gone, so it will refuse. Those three need module admin_totals / archetype C before the build, or they
  build on GHSL beside 23 census rows. hal's pop_vs_plan relax 0.70 went with hal.
- `notes/T-4686/kit/dry.py` sets `world_plan.OUT`, but since the T-4651 split (12-01) plan_zones reads its own `OUT`, so a
  dry run now reads the live plan and ignores the kept-row copy. Fix: set `plan_zones.OUT` (as dry_nocensus.py does).
