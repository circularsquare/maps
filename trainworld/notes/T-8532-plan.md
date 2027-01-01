# T-8532: what a paid download may not ship, and the way out

Planned 2026-12-31. Reading only: nothing built, no web, no download. Not legal advice. Builds on [licences-before-money.md](licences-before-money.md),
[T-3853-credits.md](T-3853-credits.md) section 1 and the four reports in `licences-before-money/`.
Marks: **[page]** = the audit of 12-30 opened the owner's own page. **[mine]** = my reading of it. **[disk]** = counted here in freeze 20261230-214916, the plan
or the raw files. **[guess]** = estimate. Minutes are an agent's work; machine time is named apart.

The download planned today is free or pay-what-you-want (T-3988, T-3729). The non-commercial items (EOX, NUTS, Kyrgyzstan, NJ Transit) bite only when it is sold
or gets paid DLC. The items under "Any download" bite a free one too.

## 1. What really ships, and the way out

| Item | What is in the game's files | Way out | A player notices | Rebuild |
|---|---|---|---|---|
| Satellite, EOX 2024 | nothing: streamed from EOX's server. In a sold app the same licence applies: CC BY-NC-SA [page], EOX counts paid software as commercial [page] | the 2016 layer of the same server, CC BY 4.0 [page]: one name in `basemap.ts`, credit reworded. Japan's and the US's own photos stay | older, hazier pictures (Chengdu, Chongqing, Lagos, Guangzhou worst); satellite is off by default | none |
| EU regions (NUTS) | no shape: 0 zone headers name it [disk]. Which areas go together in 487 zones of 35 countries [disk], and region codes in the public repo's `world_plan.json` | keep every zone as it is; replace the shape file by our own table (landing 6) | nothing | none |
| Kyrgyzstan's census | derived: 40 district totals scale the people in all 6 zones [disk]. CC BY-NC-SA [page] | OCHA's totals for the 9 regions (Bishkek and Osh apart), 2018, on disk in religiondots, used as shares of the national total, as Laos, Iran, Colombia, Turkey and Bhutan do. If its licence fails (section 5): the world grid (GHSL) alone | towns round Karakol up to 2-3 times off (GHSL holds Ak-Suu at 0.37 and Tup at 2.06 of the census); Bishkek and Osh stay right | 6 zones |
| Paris start | the whole network of one feed: names, colours, trains an hour of 47 lines (Metro, RER, Transilien, trams, the two airport shuttles) | OpenStreetMap for all of it, with round frequencies of our own (landing 5b; two alternatives there). Blocks a free download too | new Paris games: the same lines nearly everywhere, round frequencies; RER A loses the most | 1 start, no zone |
| New York start | station names, line names, colours, trains an hour; no timetable | only NJ Transit and PATH are in doubt: take those two from OpenStreetMap, keep the MTA's feeds (no commercial ban in its terms [page]) | NJ Transit and PATH trains at round frequencies | 1 start, no zone |
| London start | the same | two parts are in doubt. National Rail (aubin.app, "All Rights Reserved" [page]): OpenStreetMap. Tube and DLR: from PDFs by The Railway Data Centre, whose terms nobody has read (403), nor TfL's behind them (403): OpenStreetMap too, unless the terms turn out fine. Elizabeth line and Overground stay (OGL v3 [page]) | suburban trains, and perhaps the Tube, at round frequencies | 1 start, no zone |
| `snap.wav` | the recording itself | a snap computed here, as the harbor bell was | a slightly different click on placing track and stations, and on removing | none |
| Sao Paulo's jobs | derived: workers by 517 survey zones, spread over 1 zone's cells; the share working at home (0.091) | the hook Brazil's other 177 zones use (`brazil.plan_jobs`: RAIS register, IBGE addresses). Its caches for Sao Paulo state are on disk | jobs shift between districts, and total commuters move: the jobs total (9.10 million today [disk]) becomes the people at work by the state's rate, and the share at home goes from a flat 9.1% to Brazil's 7.9% plus part of the self-employed (Rio's comes to 8.9%, Recife's to 9.1% [disk]). Amount unknown until the dry run | 1 zone, solved with its neighbours |
| Monaco | two figures: 38,857 people, 65,117 jobs, in Nice's zone, header text included | World Bank population (CC BY; 37,276 for 2016 on disk). Jobs: 34,787 people who live in France and work in Monaco, from INSEE's commuting file we already use (Licence Ouverte [page]) [disk], plus residents at work, about 52,000 in all [guess] | Monaco's jobs down about a fifth | 1 zone (nic) |
| Car ownership (`nocar`) | the layer itself, unread: 2,527 of 4,950 zones, 51 MB raw [disk] | strip it from the packs, no rebuild: the gate already ignores it (`pack_gate.pack_hashes`) | nothing; downloads slightly smaller | none |

## 2. Where the old lists are wrong

- **NUTS: "the OSM outlines in data/work can stand in for the shapes" is not true today.** Those files are left for 25 of the 487 zones, and hold 68 of 1,232
  region codes [disk]. The OSM relations to redo the match are on disk for every extract but Hamburg's (Hamburg takes Germany's own shapes) and Monaco's [disk].
- **Car layer: DHS survey figures are in 591 zones, not the "156" of lic-west.md**, which counted only its own part of the world: Pakistan 190, Indonesia 116,
  Myanmar 59, Afghanistan 48 and others besides [disk]. lic-assets.md's "34 of 2,375" counted work copies.
- **Sao Paulo's survey reaches past its zone.** Three averages from it (errands, social, medical trips a resident) set the rates of all 178 Brazilian zones and
  sit in the worldwide median. Without it the median would go 0.497 to 0.508 (errands) and 0.291 to 0.328 (social) [disk], and every zone would change. I'd
  leave them: they are three averages we worked out, no table of the survey ships [mine]. Metro de Sao Paulo is who could say.
- **Missing from section 1 of the credits: IPUMS** ("Commercial use is strictly prohibited" [page]). Its public frequency tables helped pick the commute reach,
  one whole number of km a country, for Iran, Colombia, Ecuador, Morocco and Peru. No figure of theirs ships. Low risk [mine]; IPUMS could say.
- China's population grid (ASPECT, 716 zones, data licence not stated) is not part of this task: it waits for its authors' answer (Anita has the draft email).

**Any download, free or paid** (share-alike shapes against the ODbL we offer; not on this task's list, but the same rebuild): Nepal 177 pieces in 15 zones,
Kyrgyzstan 23 in 5, Oman 1 in `wix` [disk]; Turkmenistan's 9 zones uncounted, their files are gone. The cause is one rule: `osm_units.fill_licence_ok` is asked
only for NUTS units, never for geoBoundaries' own. Paris's timetable is under the share-alike Licence Mobilites [page].

## 3. Landings, in the order worth doing

| # | What | Minutes | When |
|---|---|---|---|
| 1 | A new snap sound | 35, plus her ear | **now, touches no pipeline/** |
| 2 | Strip the car layer | 45 | once the world run lets go of pipeline/ and data/packs, before its next freeze |
| 3a | Sources: Kyrgyzstan, Sao Paulo, Monaco | 65 | same; before the next pack run |
| 3b | The shape rule, and the old outlines against the new | 60 | same |
| 4 | The run of 33 zones | 30, plus machine hours | world data's session, folded into its next pack run (T-7723's) |
| 5b | Paris from OpenStreetMap | 60, plus machine | after T-8515; before any download, free or paid |
| 5 | New York | 45, plus machine | with the rebuild of the 63, after T-8515; before any sale |
| 5c | London | 60 (40 if the Tube's PDFs may stay), plus machine | same |
| 6 | Our own table instead of NUTS | 90 | when selling is decided |
| 7 | Satellite 2016 | 20 | when selling is decided |

2 to 4 are worth doing without a sale: they clear unlicensed data from the free game too. 5b keeps its number, since TASKS.md names it.
**Who runs what**: builders write code and unit tests only. World data's session runs every step that runs pipeline/ or writes data/packs, in every landing: the
strip in 2, the dry runs in 3, the run in 4, the starts in 5b, 5 and 5c, the match in 6.

**Landing 1 is dropped (orchestrator, 2026-12-31 20:32): today's snap stays.** Anita, 12-31: "i really like the current one though and its quite iconic. are we sure?" Its original is "Finger snap (recording)" by banan_ (then TKhelkar), CC0: https://freesound.org/people/banan_/sounds/387082/ . Our file is cut from the Pixabay copy (correlation 0.9999), whose page names TKhelkar on Freesound; same title and length, the audio not compared with Freesound's own file. Left: NOTICE.md, the credit notes and the about page name this link and CC0 in place of "freesound_community" (with T-8531's push); the open source copy may then include it. The text below is what was planned before.

**1. Snap.** Compute three or four short snaps, mono 16 bit 24 kHz like today's file, at the same peak and length. Put them on a small page beside the old one,
as the Rising tune was. She picks; the file is replaced under the same name, so no code changes. If none is as good, she picks a CC0 snap (needs a download and
her yes). `NOTICE.md` loses its "four are Pixabay" count; the about page's "Finger snap recording by freesound_community" goes with T-8531's push. Check: typecheck, one placement heard.

**2. Car layer.** A one-off in scratch, under the packs lock: for each of the 2,527 zones drop the array and header block, lay the .bin out afresh
(`packio.write`, as `merge_cells.write_pack` does), renew the merge stamp (`merge_cells.write_stamp`), and do the 34 res-9 copies. Prove `pack_hashes` is the
same before and after on every zone. Then the code that tolerates the layer goes: `packio.RETIRED_LAYER`, its two lines in `merge_cells.py`, its two in
`checks/pack_gate.py`, `checks/test_pack_gate_hashes.py` and its row in `checks/INDEX.md`, and NOTICE's paragraph. No figure changes.

**3a. Sources.** Kyrgyzstan: `country_rules.py` config `KG` takes OCHA's 9 regions, mode shares, polygons and totals copied from religiondots. Sao Paulo, all in
`build_city.py` `sao` and `brazil.py`: jobs from `plan_jobs`, which wants one argument more than today's hook, the states (`["SP"]`); `jobs_url` becomes
`RAIS_PAGE`; the `wfh` line goes. `SURVEYS`, `survey`, `survey_jobs`, `row_caches.BR_SURVEY`, the raw survey and the two lines at the foot of `brazil.py` that
print it go too. The survey's credit stays in `NOTICE.md`, reworded, while its three averages stay. Monaco: its line in `guests.csv`.

**3b. Shapes.** `osm_units.py`: one rule for every unit source. A piece ships only under a licence `fill_licence_ok` passes, else the gap takes an open level of
geoBoundaries, else OCHA's shapes (Nepal, Kyrgyzstan and Oman are on disk). Turkmenistan has 9 zones and only 6 open regions, so borders inside a region need
OpenStreetMap's districts (ODbL, like ours). Register, credits and `NOTICE.md` lines with it.
**How far things move, before anything ships**: a script in scratch sets each zone's shipped cells (from its pack, since Turkmenistan's outline files are gone)
against the cells the new outline gives, in all 15 Nepal and 9 Turkmenistan zones, the Kyrgyz ones and `wix`: km2 and residents gained and lost, towns that
change zone, holes and overlaps with neighbours. A hole, an overlap, over 1% of a zone's residents or a town of 10,000 moving stops that zone until someone has
looked [my limits]. After the solve, before the freeze: residents, jobs and commuters of each zone, old against new.

**4. The run.** 33 zones: Kyrgyzstan 6, Nepal 15, Turkmenistan 9, `wix`, `sao`, `nic`. Solves in their groups, then market tables and a freeze. Sao Paulo: total
commuters, its neighbours' too, and riders on one network, before and after, since that is the one a player could see.

**5b. Paris.** `realnet.py` `par` swaps its one source for an `osm` one, cut from noritetsu's French extract (on disk). An earlier trial (T-3225) found 98% of
today's stations and 96 of 97 lines this way. So the map stays; TGV, TER and Disneyland's railway must be skipped by name. What goes is the frequencies: only 2%
of the lines have one in OpenStreetMap. Trains an hour each way at the busiest stop, 8 to 9 and noon to 1 on a weekday [disk, my rough count]: the middle Metro
line has 30 and 18, RER A 39 and 21, RER B to E 16-23 and 8-12, the middle Transilien line 11 and 5, the middle tram line 13 and 8. On the builder's defaults
(Metro 20 and 10, trams 10 and 7, all the rest 8 and 4) a new Paris game is visibly worse: RER A at a fifth of its trains, the Metro at little over half at
midday. So the source gets a `lines` table by name, as Sendai's has: Metro 30 and 18, RER A 30 and 18, other RER 16 and 10, Transilien 10 and 5, trams 12 and 8,
with today's train lengths (ours). Then only differences between lines of one kind go. Round figures by kind copy no timetable [mine]. Existing saves don't
change. If the result still looks worse beside today's save (T-8515's comparison), two ways out:
- **Keep the timetable.** The licence allows selling [page]. It asks for its credit (`NOTICE.md` has it; the audit found ODbL on the about page), the start file
  offered under the same licence, and fresh data as far as possible: a new feed, a download, at each big update. Open: the file also holds track from
  OpenStreetMap, under its own share-alike licence. Ile-de-France Mobilites could say if the two go together.
- **Leave Paris out of the download's list** of ready-made networks (one entry). The city stays, with no network to start from. Fine as a stopgap.

**5 and 5c. New York, London.** The same `osm` source replaces `path` and `njt` (New York), `nr` and the Tube and DLR part of `tfl` (London; `calib_lon.py` then
makes the Elizabeth line and Overground only), with an "only these operators" filter and a `lines` table of round figures. Extracts are on disk. Stations join
by `merge_m` as today (Penn, Hoboken, Newark). Compare with the saves they replace (T-8515). New York's line bullets: see the last section.

**6. NUTS.** Run the match once more and write `pipeline/europe_units.json`: region code, name, the ids of its OSM relations (Germany and France: their own
Kreise and departements, which already draw those 127 zones). `load_nuts`, `drawn_units`, `osm_units`, France's name lookup and `census_targets/write.py` (the
Netherlands' commuting, joined by region name) read it; the GISCO file is deleted. Zones don't change. Open point [mine]: making the table uses the shapes one
last time, while the game is free. EuroGeographics could say; by default nobody writes to them (last section).

**7. Satellite.** Layer `s2cloudless_3857`, credit for 2016 as in `sat2.md`, `docs/ui-map.md`, privacy page unchanged.

## Production files

Landing 1:
- trainworld/app/public/sounds/snap.wav
- trainworld/tools/opensource/files/NOTICE.md

## 4. Whom to ask, if anyone

EuroGeographics (zones grouped by their regions). The MTA (line bullets). The Railway Data Centre and TfL (Tube, DLR). Port Authority (PATH).
Ile-de-France Mobilites (only if its timetable stays). Metro de Sao Paulo (three averages). IPUMS (commute reach). None is needed for landings 1 to 4.

## 5. Not checked

The licence of OCHA's Kyrgyzstan file itself: the audit read CC BY-IGO for that series in other countries, not this one. How many riders move in Sao Paulo,
Kyrgyzstan, Nice or the new Paris start. Machine time for landings 4, 5, 5b and 5c. Whether OpenStreetMap's NJ Transit, PATH, National Rail, Tube and DLR routes
are complete in the extracts. Turkmenistan's outline pieces, and whether OpenStreetMap has its districts. How close New York's bullets look to the MTA's.

## To ask Anita when selling is decided, not before (orchestrator, 12-31)

- New York's ready-made network shows its lines as letters in coloured circles, like the subway's own signs, and the MTA wants a licence for its route symbols. Default: square bullets in our own colours, in the sold version only.
- The EU regions map (EuroGeographics) is replaced by our own table; no email, unless she would rather write one.
