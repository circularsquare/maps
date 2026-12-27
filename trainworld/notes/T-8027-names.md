# T-8027: names that change

Worked out 2026-12-27 by `artifacts/trainworld/scratch/t8027/names.py` over all 4,944 zones. 89 change: 53 by the rule and 36 by a hand-set name in `zone-names.json`. People are the zone plan's.
No two zones of one country share a name afterwards (Yingde and Qingyuan do today). Luliang and Lüliang in China differ only by the dots, as now.

**Anita, 12-27, shown the 20 biggest and the doubtful ones:** "the changes all look fine to me. for the ones where we are swapping a region name out for a city one, if the region name is more recognized than the city one , we can maybe keep the region. but up to you really." So Border became Donegal; the others that go from a region to a city had a statistical or little-known name.

## Counts

| Country | Kind of name | Zones | How |
|---|---|---:|---|
| RU | district | 41 | rule, 5 spelled by hand |
| RU | urban okrug | 8 | rule |
| RU | city or urban district | 5 | rule |
| RU | rayon | 2 | rule |
| RU | municipality | 1 | rule |
| RU | resort town | 1 | rule |
| CN | one syllable, half a name, or a neighbour's name | 6 | hand |
| IN | official or joined-up unit name | 5 | hand |
| DE | statistical area or county group | 4 | hand |
| NL | statistical area or county group | 4 | hand |
| GB | statistical area or county group | 3 | hand |
| HU | statistical area or county group | 2 | hand |
| IE | statistical area or county group | 2 | hand |
| BE | spelling or English name | 1 | hand |
| CA | spelling or English name | 1 | hand |
| ID | official or joined-up unit name | 1 | hand |
| IR | official or joined-up unit name | 1 | hand |
| PY | spelling or English name | 1 | hand |

## The 20 biggest

| Shown now | New name | Country | People | From | Id |
|---|---|---|---:|---|---|
| Shaligram Ram Narayanpur Alias Hunterganj | Chatra | IN | 2,025,553 | hand | `shp` |
| Darjeeling-Pulbazar | Darjeeling | IN | 1,979,568 | hand | `dap` |
| Heng | Hengzhou | CN | 1,622,034 | hand | `hbc` |
| Zhao | Zhao County | CN | 1,429,015 | hand | `zxx` |
| Mang | Mangshi | CN | 1,396,588 | hand | `mng` |
| Québec | Quebec City | CA | 1,354,583 | hand | `qeb` |
| Krasnodar Municipality | Krasnodar | RU | 1,347,919 | rule | `krc` |
| Permsky District | Perm | RU | 1,330,999 | rule | `prm` |
| Valva-Islampur | Ishwarpur | IN | 1,233,430 | hand | `vav` |
| Cuttacksadar | Cuttack | IN | 1,181,317 | hand | `cck` |
| Qingyuan | Yingde | CN | 1,061,179 | hand | `yid` |
| Belokalitvinsky District | Belaya Kalitva | RU | 1,059,334 | rule | `bey` |
| Gent | Ghent | BE | 986,107 | hand | `get` |
| Ciudad Del Este | Ciudad del Este | PY | 963,011 | hand | `cda` |
| Feng | Feng County | CN | 899,792 | hand | `fnx` |
| Kavkazsky District | Kropotkin | RU | 889,256 | rule | `kvk` |
| Groznensky District | Grozny | RU | 887,189 | rule | `grz` |
| Starooskolsky Urban Okrug | Stary Oskol | RU | 884,795 | rule | `stb` |
| Liskinsky District | Liski | RU | 852,715 | rule | `lii` |
| Voskresensky District | Voskresensk | RU | 790,842 | rule | `vok` |

## Doubtful

| Shown now | New name | Country | People | Why it is doubtful | Id |
|---|---|---|---:|---|---|
| Shaligram Ram Narayanpur Alias Hunterganj | Chatra | IN | 2,025,553 | Hunterganj is the unit's own town; Chatra (50,000) is the biggest | `shp` |
| Valva-Islampur | Ishwarpur | IN | 1,233,430 | the town was Islampur until it was renamed; Bengal's Islampur has that name in the game | `vav` |
| Belokalitvinsky District | Belaya Kalitva | RU | 1,059,334 | no main city near the middle: Novoshakhtinsk (103,000) is 80 km from it, Kamensk-Shakhtinsky (82,000) 43 km | `bey` |
| Voskresensky District | Voskresensk | RU | 790,842 | Orekhovo-Zuyevo (120,000) is bigger, but 58 km out | `vok` |
| Mid-East | Drogheda | IE | 773,404 | no main city; it is counties Louth, Meath, Kildare and Wicklow. The other choice is keeping Mid-East | `mis` |
| Ostalbkreis | Aalen | DE | 689,485 | three towns of one size: Aalen, Schwäbisch Gmünd, Göppingen. The other choice is Ostalb | `osk` |
| Karabudakhkentsky District | Izberbash | RU | 641,026 | Karabudakhkent (17,000) gives the area its name; Izberbash (58,000) is its biggest town | `krb` |
| Tuymazinsky District | Tuymazy | RU | 622,710 | Oktyabrsky (114,000) is bigger, 20 km from Tuymazy (67,000) | `tuk` |
| Naro-Fominsky District | Naro-Fominsk | RU | 532,924 | Obninsk (116,000) is bigger, but 32 km out; the zone is centred on Naro-Fominsk (62,000) | `naf` |
| Weilheim-Schongau | Garmisch-Partenkirchen | DE | 468,246 | no main city; the zone is four counties of the Alps' edge, Oberland to locals | `wei` |
| Border | Donegal | IE | 430,537 | no main city; counties Donegal to Monaghan. Donegal is far better known than its biggest town, Letterkenny | `bod` |
| Noginsky District | Noginsk | RU | 427,614 | Elektrostal (158,000) is bigger, 8 km from Noginsk (103,000) | `ngi` |
| Olhava District | Volkhov | RU | 368,664 | Tikhvin (58,000) is bigger, but 72 km out; the zone is centred on Volkhov (38,000) | `olh` |
| Pangkajene Dan Kepulauan | Pangkep | ID | 344,010 | a short form I know only from Indonesian use | `paj` |
| Oberbergischer Kreis | Gummersbach | DE | 268,173 | no main city; the other choice is Oberberg | `obr` |
| Alxa Left | Alxa | CN | 233,972 | the banner's town is Bayanhot; the zone is most of Alxa League | `alf` |

## The rest

| Shown now | New name | Country | People | From | Id |
|---|---|---|---:|---|---|
| Zuidoost-Noord-Brabant | Eindhoven | NL | 789,590 | hand | `zui` |
| Saransk Urban District | Saransk | RU | 785,485 | rule | `srb` |
| Sergiyevo-Posadsky District | Sergiyev Posad | RU | 723,232 | rule | `ses` |
| Gudermessky District | Gudermes | RU | 716,557 | rule | `gus` |
| Cheshire East | Cheshire | GB | 713,977 | hand | `ceh` |
| Vladikavkaz City District | Vladikavkaz | RU | 665,276 | rule | `vld` |
| Borsod-Abaúj-Zemplén | Miskolc | HU | 664,611 | hand | `boo` |
| Shakhty City District | Shakhty | RU | 650,870 | rule | `shs` |
| Resort Town of Sochi | Sochi | RU | 648,718 | rule | `res` |
| Gatchinsky District | Gatchina | RU | 645,862 | rule | `gak` |
| urban okrug of Derbent | Derbent | RU | 643,814 | rule | `urb` |
| Kop van Noord-Holland | Alkmaar | NL | 638,750 | hand | `kop` |
| Almetyevsky District | Almetyevsk | RU | 615,313 | rule | `alv` |
| Kolomna urban okrug | Kolomna | RU | 606,505 | rule | `kmu` |
| Zelenodolsky District | Zelenodolsk | RU | 605,752 | hand | `zel` |
| Sib and Suran | Saravan | IR | 602,517 | hand | `ssu` |
| Szabolcs-Szatmár-Bereg | Nyíregyháza | HU | 593,037 | hand | `sza` |
| Rajon Nischnekamsk | Nizhnekamsk | RU | 576,336 | rule | `rjo` |
| Klinsky District | Klin | RU | 573,082 | rule | `kls` |
| Balakovsky District | Balakovo | RU | 570,387 | rule | `bly` |
| Trier-Saarburg | Trier | DE | 556,342 | hand | `trb` |
| Noord-Overijssel | Zwolle | NL | 552,309 | hand | `noe` |
| Yeysky District | Yeysk | RU | 540,778 | rule | `yed` |
| Novomoskovsky District | Novomoskovsk | RU | 506,997 | rule | `noy` |
| Noord-Drenthe | Drenthe | NL | 504,809 | hand | `nox` |
| Cumberland | Cumbria | GB | 499,836 | hand | `cum` |
| Balashovsky District | Balashov | RU | 420,251 | rule | `bsk` |
| Budyonnovsky District | Budyonnovsk | RU | 419,164 | rule | `buv` |
| Shakhunya Urban Okrug | Shakhunya | RU | 388,296 | rule | `skh` |
| North Hampshire | Basingstoke | GB | 379,125 | hand | `nom` |
| Taganrog City District | Taganrog | RU | 372,154 | rule | `tga` |
| Yakutsk Urban District | Yakutsk | RU | 356,273 | rule | `yak` |
| Karasuksky District | Karasuk | RU | 321,931 | rule | `krt` |
| Syktyvkar Urban Okrug | Syktyvkar | RU | 311,782 | rule | `syk` |
| Kuybyshevsky District | Kuybyshev | RU | 296,213 | rule | `kuv` |
| Sovetsky District | Sovetsky | RU | 275,150 | hand | `svt` |
| Vyborgsky District | Vyborg | RU | 268,901 | rule | `vyb` |
| Troitsky district | Troitsk | RU | 266,354 | rule | `try` |
| Krasnokamsk District | Krasnokamsk | RU | 243,742 | rule | `ksn` |
| Borzinsky District | Borzya | RU | 241,479 | rule | `bzi` |
| Kamensky District | Kamen-na-Obi | RU | 233,915 | rule | `kme` |
| Tangi Choudwar | Choudwar | IN | 215,292 | hand | `tni` |
| Vorkuta Urban Okrug | Vorkuta | RU | 213,734 | rule | `vot` |
| Tavrichesky District | Tavricheskoye | RU | 195,592 | rule | `tvr` |
| Isilkulsky District | Isilkul | RU | 178,976 | rule | `iss` |
| Tarsky District | Tara | RU | 164,815 | rule | `tsk` |
| Velikoustyugsky District | Veliky Ustyug | RU | 161,616 | hand | `vey` |
| Nizhneudinsky Rayon | Nizhneudinsk | RU | 160,420 | rule | `nik` |
| Shilkinsky District | Shilka | RU | 151,970 | rule | `sld` |
| Ukhta Urban Okrug | Ukhta | RU | 140,520 | rule | `ukh` |
| Kukmorsky District | Kukmor | RU | 135,723 | rule | `kkm` |
| Jaama District | Kingisepp | RU | 133,930 | rule | `jac` |
| Akhtubinsky District | Akhtubinsk | RU | 125,634 | rule | `akh` |
| Krasnokamensky District | Krasnokamensk | RU | 121,002 | rule | `kre` |
| Velsky District | Velsk | RU | 116,781 | hand | `vex` |
| Segezhsky District | Segezha | RU | 115,185 | rule | `sez` |
| Khanty-Mansiysk Urban Okrug | Khanty-Mansiysk | RU | 111,694 | rule | `kny` |

## Hand-set names, with why

For `zone-names.json`. The registry's name stays searchable by itself.

- `tuk` Tuymazinsky District -> Tuymazy: OSM writes Tujmazy
- `zel` Zelenodolsky District -> Zelenodolsk: OSM writes Zelenodol'sk
- `vex` Velsky District -> Velsk: OSM writes Vel'sk
- `svt` Sovetsky District -> Sovetsky: OSM writes Sovetskiy
- `vey` Velikoustyugsky District -> Veliky Ustyug: OSM writes Velikiy Ustyug
- `kop` Kop van Noord-Holland -> Alkmaar
- `noe` Noord-Overijssel -> Zwolle
- `nox` Noord-Drenthe -> Drenthe: the zone is the whole province
- `zui` Zuidoost-Noord-Brabant -> Eindhoven
- `mis` Mid-East -> Drogheda
- `bod` Border -> Donegal: the best known of its counties
- `nom` North Hampshire -> Basingstoke
- `ceh` Cheshire East -> Cheshire: Cheshire East and Cheshire West together
- `cum` Cumberland -> Cumbria: both halves of old Cumbria
- `trb` Trier-Saarburg -> Trier
- `wei` Weilheim-Schongau -> Garmisch-Partenkirchen
- `osk` Ostalbkreis -> Aalen
- `obr` Oberbergischer Kreis -> Gummersbach
- `boo` Borsod-Abaúj-Zemplén -> Miskolc
- `sza` Szabolcs-Szatmár-Bereg -> Nyíregyháza
- `hbc` Heng -> Hengzhou: one syllable; the county is a city of this name now
- `zxx` Zhao -> Zhao County: one syllable
- `fnx` Feng -> Feng County: one syllable
- `mng` Mang -> Mangshi: one syllable; Mangshi is what the city is called
- `alf` Alxa Left -> Alxa: Alxa Left Banner without its kind reads as half a name
- `yid` Qingyuan -> Yingde: it is shown as Qingyuan today, the same as its neighbour Qingyuan
- `cck` Cuttacksadar -> Cuttack
- `shp` Shaligram Ram Narayanpur Alias Hunterganj -> Chatra
- `dap` Darjeeling-Pulbazar -> Darjeeling
- `vav` Valva-Islampur -> Ishwarpur
- `tni` Tangi Choudwar -> Choudwar
- `ssu` Sib and Suran -> Saravan
- `paj` Pangkajene Dan Kepulauan -> Pangkep: what people call Pangkajene Dan Kepulauan
- `get` Gent -> Ghent
- `cda` Ciudad Del Este -> Ciudad del Este: capital letter
- `qeb` Québec -> Quebec City
- `res` gets the alias "Resort Town of Sochi", the form shown until now (its registry name ends in a bracket).

## Not changed, but still official or statistical

Left alone because the name is in everyday use, or because a better one isn't clear:

- **United States** (7): Brevard, Kauai, Kern, Nantucket, Ventura, Volusia and Worcester County. Real everyday names.
- **Canada**: Lac Ste. Anne County. A real county, but the zone runs to Hinton, 216 km away; it has no main town.
- **China**: Binhai New Area (Binhai is a county in Jiangsu), Suixi County, Huai'an District, Qingyuan District (each told apart from a city of the same name), and the hand-set "X County" names of one syllable, all by the rule in docs/zones.md.
- **Korea**: Seoul Capital Area. "Seoul" would be the everyday name.
- **India**: Warangal Rural, a hand-set name from an official district.
- **Indonesia**: about 40 regencies in Indonesian with a compass word (Lampung Tengah is Central Lampung, Aceh Selatan is South Aceh) and Maluku Tenggara Barat, which people call Tanimbar.
- **Ireland**: Midlands, a hand-set statistical name.
- **Spain**: Bizkaia, Gipuzkoa and Navarra are the local forms; English also has Biscay and Navarre.
- **France, Hungary, Switzerland, Norway, Japan**: departments, cantons, counties and prefectures under their own names (Loire-Atlantique, Thurgau, Østfold, Shiga). Everyday names.

A different fault, not part of this task: many Indian zones are named after a small block or tehsil that is not their main town (Airayan, 1.8 million people; Zikzak; Bibhutpur, 2.8 million; Chamaria, whose biggest town is Barpeta). The names are plain, so the rule doesn't touch them.
