# T-4687 Peru: queue entries for the 12-11 replan's build (prepared 12-11, nothing run)

Anita 12-11: "hi, yeah these new peru regions look fine." The 12-11 replan stands: 24 zones plus Lima and Arequipa,
22 shipped zones retired, 17 new rows (why 22: notes/T-4687-replan-diag.md).

## How to apply

In notes/rebuildq.json: insert the three jobs below, in this order, right after `t3033-bd-w2`, and delete the old
`t4687-pe-build` entry (now further down, after `t2869-jak`). `t4687-pe-replan` and `t5056-pe-keep` are done; leave or
drop them. T-2714's `notes/T-2714/plan_edit_PER.json` has no queue job, so there is nothing to retire: the new plan edit
replaces it (it names 31 rows, 22 of them gone, and would refuse).

Checked 12-11 on a scratch copy of the queue so placed (scratchpad prep-pe/qcheck.py, live queue otherwise unchanged):
`rebuildq.py check` says "206 jobs, all well formed". The plan edit and retire commands carry no rows for the overlap
rule; the build's 26 rows overlap no other unfinished job.

Files:
- `notes/T-4687/plan_edit_PER.json`: lim, are, hma take module admin_totals, archetype C (the other 23 rows got it from
  the replan). Dry run on the live plan: units, people and origins unchanged, one piece each, nothing else touched.
  Census over GHSL on these rows from T-2714's dry: are 1.24, lim and hma inside 0.70-1.50, so no relax.
- `notes/T-4687/PE.json`: retire.py's spec. 22 old ids with successors, rows = the 20 planned after the plan edit, names.
  Successor = the new row holding the old row's unit named like it (zone_successors' centre rule): differs from a
  most-units count only for viu, which goes to cbz Chimbote (Viru province is Chimbote's now; 4 of its 5 units are tji's).
  Names: the 10 old entries dropped; six move to a successor whose plan name is the old shown name (ccf Chivay, hco
  Huanuco, jba Jaen, jlc Juliaca, tpo Tarapoto, cbz Chimbote, each keeping its old alias); Quillabamba, Chulucanas,
  Bagua Grande and Viru go (their towns now sit in sjz, pbm, jba, cbz).
  Dry: retire.py exits 1 today only because lim, are, hma are still shipped (the plan edit before it fixes that); past
  that check, the successors' chain check passes, 5 files each move, 22 successors added (1249 in the table).
  Ten of the 22 ids had old table entries from another country's retired zone of the same id (hac -> htc Haute-Corse,
  tru -> rse Rosenheim, ...); the retire replaces them. No change for any save: the app reads the registry first, so those
  ids have meant the Peru zones since Peru shipped.
- The build: `world_run.py plan` with its --rows and --rebuild T-4687 (12-11, nothing built) takes all 26 rows in one
  region (south-america/peru, to download), sets the 9 shipped ones planned, and would back up the packs of BO, BR, CL,
  CO, EC and PE first (311 packs, 1906 MB).
- hal's `pop_vs_plan` relax (0.70) went with hal. Its land is in hca, whose plan people are already census people, so
  no relax should be needed; if hca parks on pop_vs_plan, that is why.

## The gap between retire and build

The 22 old zones are holes in the registry from the retire until the build gates. The runner starts the build as the
next ready job, but a claim waiting in cores.py, a landing, or low disk holds every new start, so the gap can stretch.
If that matters more than a separate retire record, fold the retire into the build as the first step of one job:
`chain.py {py} -I -X utf8 trainworld/notes/T-4686/kit/retire.py trainworld/notes/T-4687/PE.json --go --then {py} -I
trainworld/pipeline/world_run.py run ...` with `locks: "own"` and `backup: true` (retire.py takes the packs lock itself
when the queue does not hold it). The precedent (t4686-ph-retire, t4686-au-retire) kept them as two jobs.

## The entries

```json
[
 {
  "id": "t4687-pe-plan",
  "task": "T-4687",
  "what": "Peru's three rows still on GHSL people (Lima, Arequipa, Huamanga) given the census hook (module admin_totals, archetype C), so all of Peru builds on the INEI 2025 census",
  "kind": "rebuild",
  "cmd": [
   "{py}",
   "-I",
   "-X",
   "utf8",
   "trainworld/notes/T-3688/kit/plan_edit.py",
   "trainworld/notes/T-4687/plan_edit_PER.json",
   "--go"
  ],
  "cores": 1,
  "writes": [
   "plan"
  ],
  "after": [
   "t3033-bd-w2"
  ],
  "est_min": 2,
  "note": "sets lim, are, hma planned (units, people and origins unchanged; dry run 12-11 clean, one piece each); replaces T-2714's notes/T-2714/plan_edit_PER.json, which names 22 rows the 12-11 replan retired and would refuse; the other 23 Peru rows have the hook from the replan already"
 },
 {
  "id": "t4687-pe-retire",
  "task": "T-4687",
  "what": "Peru's 22 rows the 12-11 replan dropped retired (unregistered, files to data/work/pre-T4687/retired/), their successors written for old saves and zone-names.json set",
  "kind": "rebuild",
  "cmd": [
   "{py}",
   "-I",
   "-X",
   "utf8",
   "trainworld/notes/T-4686/kit/retire.py",
   "trainworld/notes/T-4687/PE.json",
   "--go"
  ],
  "cores": 1,
  "writes": [
   "packs",
   "registry",
   "names",
   "successors"
  ],
  "locks": "packs",
  "backup": true,
  "after": [
   "t4687-pe-plan"
  ],
  "est_min": 10,
  "note": "exits 1, retiring nothing, unless Peru's planned rows are exactly the 20 in the spec (17 new + lim, are, hma); successors by each old zone's named unit (zone_successors' centre rule), so viu goes to cbz (Viru province is Chimbote's now), jex to jba, utc to jba; the old zones are holes in the registry until t4687-pe-build gates, so keep the two adjacent (her 12-11: 'these new peru regions look fine')"
 },
 {
  "id": "t4687-pe-build",
  "task": "T-4687",
  "what": "Peru's 26 zone rows built on the INEI 2025 census (17 new from the 12-11 replan, 9 kept rows), then the join for Peru and a freeze, then any lost id's successor",
  "kind": "country",
  "cmd": [
   "{py}",
   "-I",
   "trainworld/tools/chain.py",
   "{py}",
   "-I",
   "trainworld/pipeline/world_run.py",
   "run",
   "--rows",
   "lim,are,hma,tji,pbm,jlc,hca,tpo,ccy,cbw,cjm,hco,ica,sjv,sjz,jba,cbz,hax,cro,hra,mbh,tcn,anh,lma,ccb,ccf",
   "--rebuild",
   "T-4687",
   "--jobs",
   "{cores}",
   "--port",
   "6393",
   "--then",
   "{py}",
   "-I",
   "trainworld/pipeline/zone_successors.py"
  ],
  "min": 2,
  "writes": [
   "packs",
   "registry",
   "successors"
  ],
  "locks": "own",
  "backup": false,
  "after": [
   "t4687-pe-retire"
  ],
  "est_min": 120,
  "note": "every Peru row: the 20 planned and the 6 shipped ones the replan gave the census hook (ica hax cro mbh tcn anh), which --rebuild sets planned; the 26 cover the res-9 widening (T-5725). zone_successors finds nothing to add when t4687-pe-retire ran (it wrote the 22); it is the safety net for any other lost id. Was held (world data orch 17, 12-11 05:15) until the 22-retired replan was explained (notes/T-4687-replan-diag.md) and Anita said yes 12-11; exit 3 names the restore.py undo"
 }
]
```
