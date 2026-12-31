# T-8532: what a paid download may not ship, and the way out

Planned 2026-12-31. Reading only: nothing built, no web, no download. Not legal advice. Builds on [licences-before-money.md](licences-before-money.md),
[T-3853-credits.md](T-3853-credits.md) section 1 and the four reports in `licences-before-money/`.
Marks: **[page]** = the audit of 12-30 opened the owner's own page. **[mine]** = my reading of it. **[disk]** = counted here in freeze
20261230-214916, the plan or the raw files. **[guess]** = estimate. Minutes are an agent's work; machine time is named apart.

The download planned today is free or pay-what-you-want (T-3988, T-3729). The non-commercial items (EOX, NUTS, Kyrgyzstan, NJ Transit) bite only when
it is sold or gets paid DLC. The items under "Any download" bite a free one too.

## 1. What really ships, and the way out

| Item | What is in the game's files | Way out | A player notices | Rebuild |
|---|---|---|---|---|
| Satellite, EOX 2024 | nothing: streamed from EOX's server. In a sold app the same licence applies: CC BY-NC-SA [page], EOX counts paid software as commercial [page] | the 2016 layer of the same server, CC BY 4.0 [page]: one name in `basemap.ts`, credit reworded. Japan's and the US's own photos stay | older, hazier pictures (Chengdu, Chongqing, Lagos, Guangzhou worst); satellite is off by default | none |
| EU regions (NUTS) | no shape: 0 zone headers name it [disk]. Which areas go together in 487 zones of 35 countries [disk], and region codes in the public repo's `world_plan.json` | keep every zone as it is; replace the shape file by our own table (landing 6) | nothing | none |
| Kyrgyzstan's census | derived: 40 district totals scale the people in all 6 zones [disk]. CC BY-NC-SA [page] | OCHA's totals for the 9 regions (Bishkek and Osh apart), 2018, on disk in religiondots, used as shares of the national total, as Laos, Iran, Colombia, Turkey and Bhutan do. If its licence fails (section 5): the world grid (GHSL) alone | towns round Karakol up to 2-3 times off (GHSL holds Ak-Suu at 0.37 and Tup at 2.06 of the census); Bishkek and Osh stay right | 6 zones |
| New York start | station names, line names, colours, trains an hour; no timetable | only NJ Transit and PATH are in doubt: take those two from OpenStreetMap, keep the MTA's feeds (its terms have no commercial ban [page]) | NJ Transit and PATH trains at round frequencies | 1 start, no zone |
| London start | the same | only National Rail (aubin.app, "All Rights Reserved" [page]) is in doubt: take it from OpenStreetMap. Elizabeth line and Overground are OGL v3 [page]. Tube and DLR come from railwaydata.co.uk PDFs, terms unread (403) | suburban trains at round frequencies | 1 start, no zone |
| `snap.wav` | the recording itself | a snap computed here, as the harbor bell was | a slightly different click on placing track and stations, and on removing | none |
| Sao Paulo's jobs | derived: workers by 517 survey zones, spread over 1 zone's cells; the share working at home (0.091) | the hook Brazil's other 177 zones use (`brazil.plan_jobs`: RAIS register, IBGE addresses). Its caches for Sao Paulo state are on disk | jobs shift between districts; riders in Sao Paulo change, amount unknown | 1 zone |
| Monaco | two figures: 38,857 people, 65,117 jobs, in Nice's zone, header text included | World Bank population (CC BY; 37,276 for 2016 on disk). Jobs: 34,787 people who live in France and work in Monaco, from INSEE's commuting file we already use (Licence Ouverte [page]) [disk], plus residents at work, about 52,000 in all [guess] | Monaco's jobs down about a fifth | 1 zone (nic) |
| Car ownership (`nocar`) | the layer itself, unread: 2,527 of 4,950 zones, 51 MB raw [disk] | strip it from the packs, no rebuild: the gate already ignores it (`pack_gate.pack_hashes`) | nothing; downloads slightly smaller | none |

## 2. Where the old lists are wrong

- **NUTS: "the OSM outlines in data/work can stand in for the shapes" is not true today.** Those files are left for 25 of the 487 zones, and hold 68 of
  1,232 region codes [disk]. The OSM relations to redo the match are on disk for every extract but Hamburg's (Hamburg takes Germany's own shapes) and
  Monaco's [disk].
- **New York and London need no whole rebuild from OpenStreetMap.** That would throw away the subway's, LIRR's, Metro-North's and Elizabeth line's real
  frequencies for nothing. One or two feeds in each are the trouble.
- **Car layer: DHS survey figures are in 591 zones, not the "156" of lic-west.md**, which counted only its own part of the world: Pakistan 190, Indonesia 116,
  Myanmar 59, Afghanistan 48 and others besides [disk]. The strip clears all of it. lic-assets.md's "34 of 2,375" counted the
  work copies in `data/built/res9`, not what ships.
- **Sao Paulo's survey reaches past its zone.** Three averages from it (errands, social, medical trips a resident) set the rates of all 178 Brazilian
  zones and sit in the worldwide median. Without it the median would go 0.497 to 0.508 (errands) and 0.291 to 0.328 (social) [disk], and every zone would
  change. I'd leave them: they are three averages we worked out, no table of the survey ships [mine]. Metro de Sao Paulo is who could say.
- **Missing from section 1 of the credits: IPUMS** ("Commercial use is strictly prohibited" [page]). Its public frequency tables helped pick the commute
  reach, one whole number of km a country, for Iran, Colombia, Ecuador, Morocco and Peru. No figure of theirs ships. Low risk [mine]; IPUMS could say.
- **Kyrgyzstan has two problems, not one**: 23 of its 72 outline pieces are share-alike shapes [disk]. One rebuild should fix both.
- `NOTICE.md` already carries most of the missing credits, so section 5 of the credits file is partly out of date.

**Any download, free or paid** (share-alike shapes against the ODbL we offer; not on this task's list, but the same rebuild): Nepal 177 pieces in 15 zones,
Kyrgyzstan 23 in 5, Oman 1 in `wix` [disk]; Turkmenistan's 9 zones uncounted, their files are gone. The cause is one rule: `osm_units.fill_licence_ok` is asked
only for NUTS units, never for geoBoundaries' own. Paris's whole timetable is under the Licence Mobilites, whose data must be kept fresh [page].

## 3. Landings, in the order worth doing

| # | What | Minutes | When |
|---|---|---|---|
| 1 | A new snap sound | 35, plus her ear | **now, touches no pipeline/** |
| 2 | Strip the car layer | 45 | once the world run lets go of pipeline/ and data/packs, before its next freeze |
| 3 | Sources: Kyrgyzstan, Sao Paulo, Monaco, the shape rule | 80 | same; before the next pack run |
| 4 | The run of 33 zones | 30, plus machine hours | world data's session, folded into its next pack run (T-7723's) |
| 5 | New York and London | 85, plus machine | with the rebuild of the 63, after T-8515; before any sale |
| 5b | Paris from OpenStreetMap | 40 | before any download, free or paid |
| 6 | Our own table instead of NUTS | 85 | when selling is decided |
| 7 | Satellite 2016 | 20 | when selling is decided |

2 to 4 are worth doing without a sale: they clear unlicensed data from the free game too.

**1. Snap.** Compute three or four short snaps, mono 16 bit 24 kHz like today's file, at the same peak and length. Put them on a small page beside the
old one, as the Rising tune was. She picks; the file is replaced under the same name, so no code changes. If none is as good, she picks a CC0 snap
(needs a download and her yes). `NOTICE.md` loses its "four are Pixabay" count; the about page's "Finger snap recording by freesound_community" goes
with T-8531's push. No new in-game string. Check: typecheck, one placement heard.

**2. Car layer.** A one-off in scratch, under the packs lock: for each of the 2,527 zones drop the array and header block, lay the .bin out afresh
(`packio.write`, as `merge_cells.write_pack` does), renew the merge stamp (`merge_cells.write_stamp`), and do the 34 res-9 copies. Prove `pack_hashes`
is the same before and after on every zone. Then the code that tolerates the layer goes: `packio.RETIRED_LAYER`, its two lines in `merge_cells.py`,
its two in `checks/pack_gate.py`, `checks/test_pack_gate_hashes.py`, and NOTICE's paragraph. No solve, no figure changes. Players fetch those zones again.

**3. Sources.** (a) `country_rules.py` config `KG`: OCHA's 9 regions, mode shares, polygons and totals copied from religiondots. (b) `build_city.py` `sao`:
jobs from `plan_jobs`, `wfh` line gone so it takes the national share; `survey`, `survey_jobs`, `SURVEYS` and the raw survey go. (c) `guests.csv`: Monaco's
line with its two sources, jobs marked as our estimate. (d) `osm_units.py`: one rule for every unit source: a piece ships only under a licence
`fill_licence_ok` passes, else the gap takes an open level of geoBoundaries, else OCHA's shapes (Nepal, Kyrgyzstan and Oman are on disk; Turkmenistan has
only a regional level). Register, credits and `NOTICE.md` lines with it. Dry runs per zone before the run.

**4. The run.** 33 zones: Kyrgyzstan 6, Nepal 15, Turkmenistan 9, `wix`, `sao`, `nic`. Solves in their groups, then market tables and a freeze. Check riders on a
Sao Paulo network before and after, since that is the one a player could see.

**5. New York and London.** In `realnet.py` replace the sources `path` and `njt` (New York) and `nr` (London) by an `osm` source, as Sendai's: relations
cut from noritetsu's US and GB extracts (on disk), an "only these operators" filter, frequencies set by kind of line. Stations join by `merge_m` as today
(Penn, Hoboken, Newark). Compare with the saves they replace (T-8515). Bullets: see the question below.

**6. NUTS.** Run the match once more and write `pipeline/europe_units.json`: region code, name, the ids of its OSM relations (Germany and France: their own
Kreise and departements, which already draw those 127 zones). `load_nuts`, `drawn_units`, `osm_units` and France's name lookup read it; the GISCO file is
deleted. Zones don't change. Open point [mine]: making the table uses the shapes one last time, while the game is free. EuroGeographics is who could say
whether zones grouped with their file may be sold; an email settles it and might make this landing unnecessary.

**7. Satellite.** Layer `s2cloudless_3857`, credit for 2016 as in `sat2.md`, `docs/ui-map.md`, privacy page unchanged. Better pictures (our own EU blend, 3-8
days of machine time) stay a separate choice.

## Production files

Landing 1:
- trainworld/app/public/sounds/snap.wav
- trainworld/tools/opensource/files/NOTICE.md

## 4. Whom to ask, if anyone

EuroGeographics (zones grouped by their regions). MTA licensing (line bullets). The Railway Data Centre (Tube PDFs). Port Authority or Trillium (PATH).
Metro de Sao Paulo (three averages). IPUMS (commute reach). None is needed for landings 1 to 4.

## 5. Not checked

- The licence of OCHA's Kyrgyzstan file itself: the audit read CC BY-IGO for that series in other countries, not for this one. Its figures come from the
  same statistics office.
- How many riders move in Sao Paulo, Kyrgyzstan or Nice. Machine time for landing 4.
- Whether OSM's NJ Transit, PATH and National Rail routes are complete in the extracts.
- Turkmenistan's outline pieces, and whether its regional level can fill a gap without a visible step.
- On screen, how close New York's bullets look to the MTA's.

## To ask Anita when selling is decided, not before (orchestrator, 12-31)

- New York's ready-made network shows its lines as letters in coloured circles, like the subway's own signs, and the MTA wants a licence for its route symbols. Default: square bullets in our own colours, in the sold version only.
- The EU regions map (EuroGeographics) is replaced by our own table; no email, unless she would rather write one.
