# T-6730 plan: trips abroad are the domestic rule over the whole world, times one number per country pair

**Decided (Anita, 12-25): "yeah this seems fine. lets do it.", then "and yeah things are no longer on hold. i dont see any issues with current plan".** Hers that day, all in the text below: nearby trips over a border at 30%, the ceiling at GTMD's all visits dropped, the holiday list at 70%.
And on what is left over: "things like paris barcelona are not really that bad if they are undercounted with shorter border hops overcounted a bit. cuz when u build a train line from paris to barcelona u are gonna stop at intermediate cities too. so yeah doesnt need to be super perfect." So no more work on single pairs.

Rewritten 12-24 (night) after a talk with Anita that this session took for a yes; it replaces every earlier version (this file's git history). Her calls: the first block of
`T-6730.md`. How each pair's real figure is set, with sources, tests and what was tried: `T-6730-targets.md` (built, in master). The domestic side:
`T-7600-plan.md`; holiday places: `T-7600-holidays.md`. Check: `T-6730-check.md`, its fixes are in. The one update both go out in: `T-7600-joint.md`. Figures are one-way trips by residents of the first country on the average day,
fitted to reality only (a final tune comes after everything, is no input to anything here and stays out of every figure), from what-if runs on the 12-24 rows with every decision in (`artifacts/trainworld/scratch/t6730-plan/r16/`: fit54.py and .txt the fit, s70fin_*.txt the holiday shares, scanfin.py place to place, pr58.py the pairs below). Tests of single parts are older runs in `r14/` and `r15/`.

## The rule

rule: trips abroad are what the domestic rule would give if the whole world were one country, times one number for the pair of countries;
exceptions: none in the rule (a closed border is a pair with no real figure: its number is its lift).

For place or zone i in country A and j in country B, a weekday, `s` the income factor (income over the US's, at most 1, to the power 0.7):

1. **Nearby** = `g_i` x `near_open_i` x ground(d) x `a_j`. `g_i`, ground and `a_j` are the domestic ones. `near_open_i` is the one correction: domestic
   shares a person's nearby pot over the people around them with foreigners at a reduced weight; for "no border" they count whole. It is
   (that reduced sum) / (the plain sum) at the place's centre: the middle person's is 0.93, one in twenty is under 0.44, the least about 0.04 (Dominica).
2. **Faraway** = people x `fx_i` x fade-in(d) x d^-1.4 x `ta_j` x `tx_j`. `fx_i` = W x s x (i's regional income factor, `makes_abroad`: section F) x F_i / Q_i: domestic's own function
   (`fh`) with "the country" being the whole world, **and with Q_i summing `ta_j x tx_j`, not `ta_j` alone**, so a person's faraway trips still add up to the pot. W is domestic's fitted 5.51 per 1,000 a
   weekday; **domestic's final tune must stay out of it**, or "no border", the lift and the targets held at no border all rise by it.
   `tx_j` = B's people x s / the sum of `ta` over B, the same for every place of B until holiday places go in: density moves trips inside a country and never adds any to it (her call), and a country draws by
   its people and income. Income here is the domestic term: `a` and `ta` carry s already; inside one country it cancels.
   **Holiday places**: a listed place gets a fixed share of B's faraway visitors from abroad, one percentage a place (at 70% strength Antalya 28%, Mallorca 11%; "The list" below); the unlisted places share the rest by weight, a place's weight being its people part + `s` x 100 x its hotel
   rooms beyond the usual number x the share of guests from abroad (`T-7600-holidays.md`, sections 1 and 3). Rooms and list both sit in the stored `tx`, one number a place, never in `ta`; the exact formula is in section F, "Holiday places in `fx` and `tx`".
   So holiday places move visitors inside their country and never add any to it. Today's resort boost is gone by then and is in none of them.
   **Nearby counts at 30%** (Anita, 12-25: "yes i think 30% idea fine"): over a border the pair is 0.3 x nearby + faraway, everywhere, in the game and in the fit; n is then fitted on that sum, so a pair's total stays and its trips move from the border to cities further in.
   "No border" (the lift, and the limit on a GTMD-only neighbor) stays 1 + 2 in full: 0.3 is part of what a border does, not of the trips there would be without one. The day-trip multiple uses the mix the game makes: (0.3 x nearby + faraway) over (0.3 x nearby likely overnight + faraway likely overnight).
   So the 30% lowers it where most long trips are short hops: US to Mexico 1.84 to 1.37, its real figure 355,600 to 264,800; all US - Mexico trips, commutes and everyday ones too, come to 967,000 a day, border counts about 1M by land.
3. **Times n(A, B)**, the border number, from the table `pipeline/border_fit.py` writes. It may be over 1 (Norway to Spain 12, Norway to Sweden 0.73).
   n = (real + lift x max(0, no border - real)) / (0.3 x nearby + faraway); lift = 0.07527 x A's income^0.5; "no border" is 1 + 2 above, nearby whole.
- No distance limit of its own: as for domestic trips, nothing faraway between places whose centres are under 250 km apart.
- Domestic's own level L (0.9993) is left out here, since domestic's stored L also carries domestic's last factor.

**Invariant:** changing a pair's number changes that pair's trips and nothing else. A trip a border stops is not made; it doesn't move elsewhere.

**Why `near_open` is needed** (r14/asis12.txt): without it "no border" is up to 6 times too big where most people around are foreign. World 12.1M to 13.7M a day,
Hong Kong to China 340,000 to 515,000 (real 311,000), Nepal to India 8,300 to 52,000 (real 900). **One number a place is enough** (r14/within13.txt,
30 border places, zone by zone): 1-5% of a place's nearby trips abroad would start in another zone, at most 10% (Tijuana, Dammam); the place's
total is put right by the fit. The old plan stored it per zone, which cost a 3 h pass over every place.
**Why pots at all** (r14/nopot11.txt): without them dense borders grow (Netherlands 5.7 to 7.5 trips abroad a person, real 4.7).

## What it gives

| | Today | Real | New |
|---|---|---|---|
| World, a day | 19.40M | 10.38M | 11.88M |
| Per person per year: Netherlands | 12.5 | 4.7 | 5.7 |
| France | 6.5 | 1.7 | 2.2 |
| Britain | 3.0 | 3.4 | 3.5 |
| Norway | 3.5 | 7.3 | 7.4 |
| US | 0.92 | 0.89 | 0.97 |
| Japan | 1.87 | 0.47 | 0.55 |
| China | 0.09 | 0.21 | 0.24 |
| India | 0.03 | 0.04 | 0.06 |
| Egypt | 1.34 | 0.15 | 0.18 |

"Real" is the fit's target; it moves a little with the model where an overnight count is turned into all long trips. Known misses, told to her: India to
Bangladesh about 37,000 a day (real 3,800); Mexico City 7% of Mexico's trips abroad (17% of its people); Tokyo 35% of Japan's (really about 45%).
Against flights (`r16/flyfin.txt`, each airport with everyone around it): of 1,157 airport pairs over 1,500 trips a day now, 476 fall by over 75%; on 437 of those today is over three times the flights, and 65 end under half the flights. **Known weak point:** big cities of neighboring countries come out low, since trips near the border take most of the pair's total. The 30% helps (Paris - Barcelona 1,500 to 3,900 a day by airport area before the day-trip multiple moved, flights 5,600; Seoul - Tokyo 10,100 to 18,000, flights 18,800) and is enough: she wants no more done for single pairs.

## The list of holiday places for visitors from abroad

**70% strength (Anita, 12-25: "maybe lets try 70% list for both domestic and international?", then "im pertty happy with holiday list too").** Share used = r + 0.7 x (full share - r), where r is the place's part of its country's whole weight with no list (its people and its rooms, not its rooms alone); the unlisted places share 1 - S by weight, S summed after the 70%.
Full share = what brings the place its real visitors, with no part of the country's extra (told to her; she is happy with the list as shown). "Half used" places keep the half and the 70% goes on top: the half is there because their visitors land in another city first, not for doubt.
**The shares to use: `r17/shares71.csv`, column `full_share`** (59 places; solved 12-26 by `r17/s71.py` on the switch tree's rows, step 4; `share_70` there is only what the code must come out at). Visitors at 70% stay within 4% of the list she saw but for Siem Reap (0.92M to 0.85M a year) and Dalmatia (6.4M to 6.9M); Kauai on the home list changes none. Before it `r16/shares70.json`, the list she saw, solved with the 30% in: Nice, Cancun, Bali, Mecca and Antalya are 2 to 4 points lower than in `r15`. Trips a day by foreign visitors, no list / full / 70%: Jakarta 28,000 / 12,600 / 17,300 (real about 13,800), Istanbul 147,700 / 86,900 / 105,800, Barcelona 142,400 / 90,000 / 108,500, Cairo 46,500 / 22,600 / 30,000.
A draft for Anita: `artifacts/trainworld/review/holiday-places-abroad.md`, 59 places (Sanya, the Scottish Highlands and Mashhad came off: at their real visitors the gap their rooms leave is too small to list). Made by `r14/s70fin.py` and `r16/write70.py` (a what-if on the fit's own pair totals; places at their centres; Sanya sits on the edge of the rule and stays off), counts from the T-7600 session's `s3/resorts/resorts.csv` and a web search for the US, Marrakesh and Siem Reap.
- **A share, not extra people** (the domestic list's unit): extra people runs to 9.7 billion for Bali, 676M for Hurghada, since a small country's places have little weight of their own; a share is a figure she can judge, and what-if and count agree to 1%, but for Croatia and Bali, which the 80% limit below holds under theirs.
- **Rooms alone are far too weak abroad**: they give a fifth of the counted visitors at the middle place, within 2 times at one in five.
- **Counts are used whole.** The domestic warning (published totals 2 to 3 times too high) doesn't hold here: at the middle place with its own airport, flights from abroad are 0.8 of the count. **Half** where most visitors come through another city of that
  country (Thailand, Nha Trang, Goa), since a trip in the game goes to one place; Mecca too, whose figure counts pilgrimages. The half is a judgement, not a measurement.
- The count is scaled by the extra its faraway visitors get, not the whole country's: Indonesia's is mostly Singapore to Batam (12-24 fix, Bali 77% to 74%).
- The number is solved so the place gets its count, because distance also matters (the Canaries need 17% for 9% of Spain's visitors). It is then a plain figure in the hand list. No country's list goes over 80%.
- Outside checks, nothing set to them: New York about 13M a year (counted 9.5M from overseas, Canada and Mexico not in it); Barcelona, Paris and Istanbul lose 20-45% of their visitors from abroad to their coasts.
- To look up before it is final: Okinawa, Sapporo (from memory), Las Vegas, Marrakesh (part guess). No figure: Medina, Luxor, Cusco, Krabi, Costa Brava.

## What is stored

| Number | How many | Where | Written by | Rewritten when |
|---|---|---|---|---|
| `near_open` | 1 a place | zone file, copied to its row by `market_pack` (as `px`) | `market_zones.build` | with `zone_ng`: same field, same inputs |
| `fx`, `tx` | 2 a place | rows | the rows step, beside `fh`, by the same function | every run |
| n(A, B) | 1 a directed pair, 145 x 145 | registry `market.rule.border_table`, from `border_factors.json` | `border_fit.py`, then `assign_places` | a fit, and whenever a country is added or a country grows much; it redoes every row (8 min) |

- The table is one string of numbers a country, 116 KB on the 3.5 MB registry (39 KB zipped). As plain lists the registry's indenting would make it about 360 KB.
- **A country the table doesn't know** (Nepal and Bhutan today; Libya and others from January): the rows step gives its pairs no trips and says so, and `market_check.py` fails, so it can't be frozen. Then border fit, rows again. It can't be
  a refusal in the rows step: the fit needs the new country's rows first. `docs/adding-a-country.md` gets the two commands.
- `market_pack` needs `near_open` before it adds up near places zone by zone, so it can't be added to the rows afterwards as `fh` is. That is why it sits in the zone file.
- `near_open` has to be made from the same sum as `zone_ng`. Holiday places' nearby visitors do go into it: H2's pass (`T-7600-holidays.md`) writes a new sum, `zone_nh`, leaves `zone_ng` alone until the switch, and remakes `near_open` to match `zone_nh`.

derived state: `near_open`, `fx`, `tx`, each written by the command that writes what it is made from, and the border table, rewritten by a fit when the model, the targets or the countries change; nothing refreshed in the game or after an edit.
edit time ok: a table lookup replaces a power, once per pair of countries per composition; no loop, cache or scan added. More or fewer solved pairs: the
joint file's solve-work check with its stop rule.

## Landings

| Landing | Owner | Minutes | When | Moves trips |
|---|---|---|---|---|
| D. Sandbox border values above 1 | trainworld | 60 | in the switch tree, right after F's run 1; lands with F | only where a sandbox set a border |
| B. `near_open` in the zone files and rows, unread | world data (one builder, pipeline and sim) | 50, then a fill of about 10 min, rows, corridor file, freeze | after T-7600 B | no |
| A3. The fit follows the model | world data | 110 | after B's rows run | no |
| F. The switch | trainworld (sim, app), world data (pipeline, runs) | 50 + 80 | step 4 of the switch days | yes |
| G. The viewer follows, leftovers go | world data | 20 | after F | no |

Gone against the old plan: E (T-7600's landing B does it), C and its 2.5 to 3 h data pass, the four per-zone arrays, everything for "elsewhere".
Minutes are guesses set beside T-7577 (47), T-7609 (33) and the old plan's figures. All Opus: a wrong number here is quiet.

### D. Sandbox border values above 1
**The part to build is `T-7796-plan.md`, D and F together, with the check's fixes in. Where it differs from this section, it is right.**
**Built and landed with F, never before it** (read of 12-25, `T-6730-read2-saves.md`, confirmed in the code). On master a saved 1 means "no border": `NO_BORDER` lifts both directions and the cap holds each at 1. The income rule gives the two directions different factors, so without `NO_BORDER` and the cap, but still on that rule, a saved 1
(and any value near it) would push the richer side over no border and drop the poorer side under it. F replaces the income rule by a number for each direction, and trips abroad all change then anyway: from there a value is the pair's number for both directions together, its two directions keep their proportion, and an old save's 1 loads as 1.
One shared limit beside `savedBorders` in `saveFile.ts` (finite, 0 to a top value), read by the clock worker's `border` op, `savedBorders` (so `sharedSave.ts` and both
`clockSaveOpen.ts` calls follow), `stepBorder` and CountryView's typed value, which clamps to it so the worker never refuses a value the page sent (a refused value breaks
undo: `T-6730-read-undo.md`). The cap at 1 and `NO_BORDER` go: a value is the pair's own number. Saved values of 0 to 1 load as they are. The top value: 100. **Commutes and everyday trips at 1 and up stand at their full level, as today at 1** (`ratioOf` in
`borderMults.ts`); below 1 they scale as today. The hand-listed pairs of zones (`named`) too: `borders.rs` and `borderTrips` hold them by the long trips' ratio (`r.k.min(1/f)`), which at 1 and up can be far under 1 where the pair's own number is big (Norway to Spain 12), so at 1 and up they take 1/f, worked out by `ratioOf` and handed to the sim, which can't tell; a pair at its own number, whatever it is, is untouched. A pair whose own number is
over the top value keeps its own number until the player changes it, and can always be set back to it. One test's expected result changes: `a_pairs_trips_scale_by_its_ratios` (t4632.rs) asserts that a huge
ratio is held at 1; it then asserts number x ratio, with no cap.

### B. `near_open`, unread
- `pipeline/market_zones.py`: a function `near_open(F, lon, lat, country, inc)` = `Field.normalisers`' ground sum / `Field.trip_terms`' plain ground sum; `build` calls it once, at its zones' people-weighted centre, and writes the number.
- A one-off `--near-open` command, shaped like `parts_only`, adds it to every zone file as it stands and changes nothing else (the field takes about 20 ms a place, 2 min; the rest is reading and writing 4,944 files). The
  orchestrator runs it with the world queue empty, then the rows step, which redoes every row since every file changed, then the corridor file, freeze and sync (T-7600-plan.md, step 7). The command is deleted in G.
- Sim: `ZoneRaw`, `ZoneIn`, `Place`, `Row` carry it (`#[serde(default)]`), as `px` is carried. Nothing reads it.
- `checks/market_check.py`: present, over 0 and at most 1 in every file.
- H2 comes after B: its pass remakes `near_open` with the extras in both sums.

### A3. The fit follows the model
- **Unit trips (the rule's 1 and 2 with n = 1) are counted as the game will make them:**
  - *Near places (centres under 250 km): zone by zone from the zone files*, no border weight, each direction apart. **Never from the rows' near totals**: `market_pack` leaves out zone pairs under 0.01 a day after today's border weight, which for poor
    countries is 0.002 to 0.01, so the rows hold only 19% of Lesotho to South Africa, 42% of Cambodia to Vietnam, 43% of Laos to Thailand (plan check, `cut.py`); fitted on those, Lesotho would get about 4.5 times its real figure. The cut is then
    applied at the fitted number: fit, drop the zone pairs that fall under 0.01, fit once more. Closed borders and places with centres close together (Macau and Zhuhai) need nothing special. This part gives the same answer on any rows, today's or the switch tree's.
  - *Far places*: place to place from the rows' `pop`, `ta` and centres, with `fx` and `tx`. No resort boost and no holiday list yet: in the switch tree `tx` carries the list, the unit trips change a little, and F's own fit takes that up.
  - *A pair's unit trips are 0.3 x near + far* (the rule's 30%), its no border is near + far; the day-trip multiple is made on the 0.3 mix. The zone-by-zone cut at 0.01 is on a weekday's trips of a zone pair, the mean of its two directions (`eachway`, build.rs), each with 0.3 x its own number. `pair_legs` (survey pairs) takes the 0.3 on its nearby part too. A3 keeps the 0.3 as a constant beside W until F puts it in the rule.
  - Nothing here reads today's border weight: `pair_legs` (survey pairs) stops using `borders.long_factor`.
- **The field pass stays for two things**: the day-trip multiple (all unit trips over those likely overnight, per cell), redone on the new faraway rule or it stays on the old curve; and today's trips `M0`, which `gtmdview_plan.py` reads.
- **Weekday and average day**: the rule and the rows are a weekday, every target is the average day. All unit trips are multiplied by `m.day` (1.167), as `unit_legs` and `place_legs` do now. Left out, every counted pair comes out 17% too high in the game and
  the fit's own checks still pass.
- **Targets are for the whole destination, the game holds the built part**: scale each by the destination's built share of people, as `Inputs.scale` does for the origin. In two places: `Inputs.legs`, which every count goes through, and **`Inputs.read_air`, which multiplies by `self.scale` itself**; missed there, flights to a partly built country come out up to 11 times too high, beat the other figures in `targets()`, and the fit's own checks still pass (Nigeria 0.09, Iceland 0.62, Palestine 0.78; most are 1). Else trips to Nigeria grow 11 times as it fills in.
- `fx`, `tx`: the function the rows step will call in F, called here directly, so fit and game can't differ. If T-7600's `fh` function isn't in master yet, A3 writes the shared one in `market_zones.py` (country or world by a flag), with W and 1.4 as constants beside
  it; T-7600 C moves them to `longhaul.json`. Not earlier: every key there is copied into the registry's rule, and a new one redoes every row.
- Levels go: `FAR_LEVEL`, `NEAR_LEVEL` (T-7600's landing A put it there), `far_levels`, `near_levels`, `no_border`'s two factors, the open-area read. The "no border" of a pair is near + far, its unit trips 0.3 x near + far.
- **The ceiling at GTMD's all visits goes** (Anita, 12-25: "i think lets drop this ceiling i think it would juts be more fun this way"). `self.cap` keeps only an official count of all visitors (NaN elsewhere, not `self.gtmd`), so a survey's or an official overnight count x its day-trip multiple stands as it is. The 8 directions held to an official count stay held (Hong Kong to China, Singapore to Malaysia).
  Before the 30% went in, 112 directions rose, 143,000 legs a day in all: US - Mexico both ways 76,000, Finland - Estonia 11,500 to 28,300, Denmark - Sweden 38,300 to 59,500 (`scratch/t6730-plan/r15/noceil47.txt`). `why()` and the "held to" texts, `targets()`'s comment and T-6730-targets.md's rules table follow.
- **`MULTIPLIER` stays what it is: the very last step, after everything.** It is not in any figure here. `border_fit.py` prints its totals before that step, and A3's checks read those; the written table has the step in, so F's checks (game against the table) need nothing special.
- `test_border_fit.py`: the case that reads `inp.cap` (line 228) expects the official count or nothing, not GTMD's figure; new asserts for the 0.3 in the unit trips and the multiple.
- Unchanged: the rest of the ladder of targets, the lift, the hand table.
- **A closed border has no real figure, and that is the whole rule** (Anita 12-25: "we should just treat all closed borders as 0 for \"real\"", then on keeping half or all of the extra: "ok, lets just go to 100%. we can drop the factor"). Its target is 0, whatever GTMD, flights or a survey say; it gets the same lift and 1.2 as any pair with no figure. The hand table still wins. **Delete `CLOSED`, `closed_share` and their tests**; `targets()` puts 0 on closed pairs, and `table()`'s note and the docstrings lose "a tenth". Trips a day both ways, on today's table (twice the last column of `scratch/orchestrator/t7842/zero.py`): Finland - Russia 5,200, the Koreas 2,700, India - Pakistan 31,200, Russia - Ukraine 9,800, Belarus - Ukraine 2,400, Azerbaijan - Russia 3,600, Azerbaijan - Georgia 1,200, Algeria - Morocco 1,200; all 28 directions 66,900. For reference, live 0.4.7 still let long trips over closed borders (T-4634 came with 0.5), from its own rows (`t7842/v047.py`): the Koreas 5,000, Finland - Russia 10,400 (not yet closed then), Russia - Ukraine 16,100, India - Pakistan 21,300; 0 in 0.5.
- **Nothing comes after the 1.2** (Anita 12-25: "it should always be the last step. ... we really need to make this the last step"). True today with `SURVEY_FLOORS` off, but `at_level` puts those floors after it: move them inside, `MULTIPLIER * np.maximum(f + share * room, floors)`, the floors then being figures before the 1.2. **A test**: with closed pairs, hand figures and floors on, another `MULTIPLIER` scales every factor by exactly that ratio.
- **Between H2's pass and the switch**, `near_open` belongs to `zone_nh` while the rates `g` still come from `zone_ng`, so a fit on master is off at holiday places by the ratio of the two sums. Run A3's fit before the pass; after it, only the fits in the switch tree count
  (H3b moves `border_fit.py` to `zone_nh` and `hol`).
- A worker runs `--dry` only. The orchestrator's run writes `border_factors.json`, then `gtmdview_plan.py`. Nothing in the game reads either yet.

### F. The switch
**The part to build is `T-7796-plan.md`. Where it differs from this section, it is right.**
Built in the switch days' one tree, after T-7600 C, income by region and visitors. Run 1, sim and app:
- T-7600 B's function (the four numbers of a zone or place for a domestic or an abroad pair) answers for an abroad pair: leaving nearby `g x near_open`, leaving faraway `pop`, arriving nearby `a`, arriving faraway `ta`. Everything about visitors from abroad, rooms and list, is in `tx`; F works it out with `extras()` (`market_zones.py`, H2's), and no file stores the extras.
- **The 0.3 on nearby trips abroad** is one constant in the rule, beside W and the 1.4 (`longhaul.json`, copied into the registry's rule), read by Rust, `marketRule.ts`, `longtrip_fit.py` and `border_fit.py`, so fit and game can't differ; required, no default. Most readers get it where they get the border number (`pair_trip_rule`, `rule_b`, `TripPrep::factors`, `pairFactors`, `Market.directed`). **One works its trips out by itself and has to be changed by hand: `free` in `marketRule.ts#workSums`** (the country view's trips over each border), which `t1148` doesn't test. It applies to every pair of two countries, closed ones too, in near totals, zone pairs and solved pairs alike; commutes and everyday trips never take it.
- The pair's faraway factor abroad is `fx x tx x` fade-in `x d^-1.4`, the expression T-7600 C wrote for domestic with `fh`. Both kinds then use one curve: `domestic_fall` stays as the one power.
- **Holiday places in `fx` and `tx`** (tried on all 4,944 rows of `rows/4-china` with tree t7790's own functions, `artifacts/trainworld/scratch/t6730-plan/r17/fx73.py`). For country B's places j, all figures from the rows but the rooms:
  - `own` = `ta` x (1 - `hh`), what its residents draw; `u` = `own` + s x 100 x rooms beyond the usual x (1 - the country's `home`): `Holidays` (`holiday_places.py`) has all of it and gets one method for it, beside `extras`.
  - share with no list `pr` = `u` / the sum of `u`; a listed place's share `q` = `pr` + `LIST_STRENGTH` x (`full_share` - `pr`). `LIST_STRENGTH` moves to `longhaul.json`, one number for both lists.
  - `draw` = `Field.country_draw` of B x the sum of `own` x (`q` for a listed place, else (1 - the sum of `q`) x `u` / the sum of the unlisted `u`); **`tx` = `draw` / `ta`**. Country totals can't move; land in no place keeps its residents' part.
  - **`fx` = `far_rate(F, cells, inc, None, makes_abroad, (km to every place, draw - country_draw x own))`**: `far_rate` as it stands, its `extras` holding what holiday places add or take at each place's centre (some are negative; `fx` came out above 0 everywhere, 0.82 to 1.15 of what it is without them).
  - `hx`, display only (T-7842): 1 - `own` / `u`; for a listed place 1 - (`own` / the sum of `own`) / `q`, never under 0. Left out where 0. No trip sum reads it.
  - All of this in one function beside `domestic_rates`, called with it on every rows run, since one place's change moves its whole country's `tx` and everyone's `fx`. `Holidays` takes 28 s to make: reuse the run's own where it has one. It took 15 s on 4 cores for `fx`: a minute on one.
  - Nearby visitors from abroad get no weight of their own: they use `a`, which holds the nearby extras of guests from home.
  - `th` (T-7955, richer places in China draw more) is for trips inside a country only.
- **Income by region is `makes_abroad`** in `pipeline/place_income.csv` (`T-7600-income.md`, step 2 of the switch, adds the table): (residents' income / the country's average)^0.7, mean 1 over each country's people. It multiplies `fx` through `far_rate`'s argument `makes`.
  Not the column `makes`, which is for `fh`: its mean is weighted by faraway domestic trips and would raise trips abroad (Honduras about 20%, Hungary 13%). A place with no line takes its nearest listed neighbor's in the same country: `income_factors(places, "makes_abroad")`, step 2's lookup, takes the column's name.
  **`border_fit.py` reads `fx` and `tx` from the rows** and stops working them out (`field_legs`, `Inputs.tx`): one source, so fit and game can't differ. Rows without them are refused, as those without `near_open` are.
- The border number comes from the table, in Rust and `marketRule.ts`. A closed border's long trips come from the table too; commutes and everyday trips across it stay 0.
- Refused at load: a rule without the table. A row without `near_open`, `fx` or `tx` is refused by `market_check.py` and `border_fit.py`, not at load: `market_pack` opens its rows before Python adds `fx` and `tx`, as with `fh`.
Run 2, pipeline and text: `assign_places` writes the table into the rule; the rows step writes `fx`, `tx`; docs, wiki, changelog, tests; **and everything that reads what run 1 deletes, in the same landing**, or every world run fails:
- `market_zones.Field._terms` reads `eps_t`, `D1_km`, `G` on every call: the old faraway sums go from `Field`, and `build` stops writing `zone_nt`; `build.rs` stops refusing files without it (files that have it stay valid).
- `longtrip_fit.py`: `KNOBS`, `Scenario.ratios`, `Market.normalisers`, `Field.with_rule`, the `closed` table go; abroad is table x unit trips, near totals as the new rows hold them. `tools/demandview/helper.py` uses `Scenario.legs` and `average_pair`: checked with it.
- `border_fit.py`: `M0` and the "today" columns go, since they are made of the old leaving rate `t`. `today_from_rows` stays and is compared with the fit's own trips instead: it is F's proof 2 without the game. Its test.
  (On step 3's and 4's rows the old rate gives 19.25M to 19.95M trips abroad a day and the fit's "today" 3.3% less: `ta` has the holiday extras by then and `t` is still shared without them. `fx` ends that. **So "today" for any before and after is `rows/0-before`, never step 3's or 4's rows.**)
- `longhaul_fit.py --write` would write deleted keys back: `--write` goes, `BANDS` and `REGIONS` stay for the helper. (`purpose_fit.py` and its test go earlier, in H3b.)

**What steps 1 to 4 already did** (read in t7790, 12-26): `PairRates::of(home, ...)`, `pairRates` and `Market.directed` know whether a pair is domestic; `domestic_factors` takes an arriving factor (`th`), so F's faraway factor abroad is the same function with `fx` and `tx`; `pull_off`, `pull_gamma` and `pull_gamma_x`, `purpose_fit.py`, `market_pull.*`, `market_resorts.*`, `market_tourism.*` are gone; near sums are `zone_nh`; `far_w` and `domestic_fall` are in `longhaul.json`; `NEAR_ABROAD` still is in `market_zones.py`.
Left for F to change by hand: `pair_trip_rule` and `TripPrep` (its `general`, `floor`, `rels`), `borders.rs#long_b#rule_b`, `selection.rs`'s sums (they read `r.rel`), `marketRule.ts#pairFactors#directed#workSums`, `Rule`'s and `marketRule.ts`'s fallbacks to `longhaul.json` for the open area.
With both kinds on one curve, `max(d, D1_km)^G / d^1.4` x the old tail becomes the fade-in x `d^-domestic_fall`: domestic trips then differ in the last bits of a double. The rows stay equal to the digit, since no near trip has a faraway part.

**Order in the tree**: F's code; rows (they need a table: A3's landed one goes in first); `border_fit.py` on them; `assign_places`; rows again.
**Border fits in the tree: two.** The first after F's code, on rows made after the holiday step: F's table is that one, not A3's, and F is proved against it. The second in the joint file's step 5, after the domestic refit: it gives the same trips per pair, not the same numbers, if the refit
moves W, so compare trips. Both can run on the tree's rows because A3 takes nothing from their near totals.

### G. The viewer follows, leftovers go
`gtmdview_plan.py` stops reading the income rule. The `--near-open` command goes, and what is left of `longhaul_fit.py`: it fits a model the game no longer has (`BANDS`, `REGIONS` and `region_of` move to `tools/demandview/helper.py`).

## Deleted

- A3: the levels, the field as the source of unit trips (it stays for the day-trip multiple and `M0`), the "no border" factors (above).
- D: the cap at 1 (`borders.rs` once, `marketRule.ts` twice) and `NO_BORDER`.
- F, trip side: the income border rule and the open-area floor (`border_factor`, `pair_floor`, `ruleBorder`, `pairFloor`, `long_factor`'s income branch), `border_floors`, "closed means no long trips" (`Borders::of`, `borderX`, `ownFactor`), the poorer-destination term `eps_t`, the
  old faraway curve and rate (`G` 0.703, `D1_km`, `Rt`, `THo`, `u_mean_us`, the `t` of zones, places and rows). No second model stays.
- Kept in `longhaul.json` and `market_zones.Field` only: `border`, `border_eps`, `open_area`, `open_area_border`, the weights in the domestic nearby share.

## Done when (set before the first run)

- **B**: the rows run after the fill gives master's rows byte for byte but for the new field; `market_check.py` 0 problems.
- **A3**: every pair with a target within 1% of target x built share + lift x room in the fit's own trips; a closed pair at its lift, its target 0; world total within 4% of 11.88M and targets within 2% of 10.38M before the destinations' built share goes in (the what-if counted on the field), and both printed after it; unit trips on the field and as counted printed for Macau, Hong Kong, Luxembourg,
  Bahrain, Macau to China, Kinshasa to Brazzaville, Lesotho to South Africa and Cambodia to Vietnam, any gap over 30% explained; every target into Nigeria, Iceland and Palestine at most its unscaled figure x the built share; the table under "What it gives" printed again, with nothing in it a player would call obviously wrong.
- **D**: 5 typed in a sandbox holds, survives save and reload, passes the shared-save check; undo then redo returns to it after 3 s.
- **F**, in the tree, new rows against the last rows before F (step 4 with the final holiday sizes):
  1. domestic equal to the digit (`artifacts/trainworld/scratch/t7600/s2/inventory/cmp_rows.py <old registry> <old rows> <new registry> <new rows> domestic`; rule keys F deletes are printed, not failed);
  2. every pair over 100 a day within 5% of the trips of F's own fit in the tree (not A3's), **read from the game on the average day**, the world within 2%; Lesotho to South Africa and Cambodia to Vietnam by name. The cut at 0.01 is in the fit, so it excuses nothing;
  3. Cairo to Tokyo and Dhaka to China under a tenth of today's (`rows/0-before`). The fit's totals within 3% of step 3's: targets 9.92M, lifted 11.53M (before the final tune), no border 40.9M;
     every country's `ta` x `tx` summed equal to the same with no holiday places (1e-6); each of the 59 listed places' part of that sum within 0.001 of `share_70` in `artifacts/trainworld/scratch/t6730-plan/r17/shares71.csv`; its visitors from abroad (counted as `r17/s71.py` does) within 10% of `at70_m` there, a wider gap explained;
  4. `t1148` passes (the app's copy), `longtrip_fit.py --check`, `market_check.py`;
  5. tests show: a changed number moves only its pair; a place whose neighbors are all abroad sends number x pot and not its whole pot; domestic trips are bit-equal with and without the table; a closed pair gets its table number; a rule or row lacking a key is refused.
- **Her look**, once, on the whole update: the five countries' top rows she picks in twtrips "Before and after", and her play.

Stop rules: any difference in F 1 stops the switch. A pair off in F 2 is explained, never tuned. After the landing F is only ever reverted with the other three steps.

### Checks for a builder

    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --dry                          A3
    venv/Scripts/python.exe -m pytest trainworld/pipeline/test_border_fit.py                 A3
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand                    B, D, F
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm                             D, F
    npm run check --prefix trainworld/app                                                    D, F
    node trainworld/checks/t1148-market-rule.mjs                                             D and F together
    venv/Scripts/python.exe trainworld/tools/wiki_build.py                                   F
    node trainworld/checks/gates.mjs --change feature                                        all

One game run each: D, the sandbox case above; F, the country view of Norway or Germany with numbers over 1.

## Tests that change (F)

`tests.rs`: `RULE` and the border and closed-border tests (closed means the lift only, not 0); `t4632.rs`'s closed cases; `t1148`'s `border_floors` case becomes a border table case; `test_crossunit_borders.py`; `test_longtrip_fit.py`; `tests.rs`'s test that `longhaul.json` and the borders file match the compiled rule.

## Production files

The landing under way only (A3, T-7798): the launch holds every file named here. The next landing's list moves up when it starts. B landed e4f92034a.

- A3: `pipeline/border_fit.py`, `pipeline/test_border_fit.py`, `tools/gtmdview_plan.py`, `pipeline/market_zones.py` (the `fh` function, shared)

## Files of the later landings

- After A3, the orchestrator's run writes `pipeline/border_factors.json` and `tools/gtmdview/plan-countries.json`
- D: `app/src/workers/saveFile.ts#savedBorders`, `app/src/workers/clock.worker.ts` (the `border` op), `app/src/game/borderMults.ts#stepBorder#ratioOf#NO_BORDER`, `app/src/game/marketRule.ts#border#borderLong`, `app/src/ui/inspector/CountryView.tsx#CountryView`,
  `sim/src/demand/intercity/borders.rs#long_b`, `sim/src/demand/intercity/t4632.rs`, `docs/ui-inspectors.md`
- F: `sim/src/demand/intercity.rs#Rule#pair_floor#border_factor#longhaul_defaults#pair_rule`, `intercity/build.rs#build_for`, `intercity/market.rs`, `intercity/borders.rs#Borders::of#long_b#rule_b#near_scale`, `intercity/corridor_file.rs#TripPrep`, `intercity/selection.rs`, `intercity/api.rs#place_trip_bands`,
  `app/src/game/marketRule.ts`, `app/src/game/borderMults.ts#ownFactor`, `pipeline/market_zones.py#assign_places` and its rows step (`fx`, `tx`, the list's shares), `pipeline/borders.py#long_factor#long_pair_floor`, `pipeline/longhaul.json`, `checks/t1148-market-rule.mjs`, `checks/market_check.py`, `pipeline/market_zones.py#Field#build`, `pipeline/longtrip_fit.py`, `pipeline/test_longtrip_fit.py`, `pipeline/border_fit.py`, `pipeline/test_border_fit.py`, `pipeline/longhaul_fit.py`, `tools/demandview/helper.py`, the tests above, the docs below
- G: `tools/gtmdview_plan.py`, `pipeline/market_zones.py#_main`

Readers of what F moves were listed on 12-17 and 12-23 (`T-6730-readers.md`); T-7600's landings 0, B and C change those callers first, so F's builder greps again by name.

## Text (drafts; the wiki needs no review)

- Wiki `between-cities.md`, "Crossing a border ...": "Crossing a border changes how many long trips people make. The game first works out the trips there would be if the whole world were one country, with the same rules as inside a country. Short hops over a border then count for less than they would inside a country. Each pair of countries has a number
  that brings those trips close to how many people really travel, with some extra on top. Most are under 1. Some are over 1: far more Norwegians go to Spain than its size and distance would suggest. A closed border counts as having no real travel, so it gets only the extra."
- "Each country's view ...": the last clause goes; it says that a higher number means more trips (at 1 a pair doesn't have its trips with no border, since short hops count at 30%).
- The first paragraph's sentence on the thin tail of far trips goes with the old curve; T-7600 rewrites that paragraph.
- Changelog, area demand: "trips between countries now follow how much people really travel between them. expect fewer trips between far countries like egypt and japan, and more on pairs like the us and mexico".
- In-game strings: none added or changed by F. D changes none unless the builder finds one naming the cap.
- Docs: `regional.md` 5.1, `demand-worldwide.md` "The world market's long trips", `demand-plain.md`, `ui-inspectors.md` "The country view", `code-map.md`, `world-run.md` (what `near_open` needs), `data-register.md`, `adding-a-country.md` (border fit, then rows again); `DECISIONS.md`: T-4617's line on balancing again is replaced.

## What the player will see

Fewer trips abroad in the world, by over a third, very different by country. Open European borders fall most (Germany to the Netherlands 270,000 a day to 106,000); Singapore to Malaysia 208,000 to 109,000; Hong Kong to China 538,000 to 340,000; far pairs that were inflated nearly vanish
(Cairo to Tokyo, Dhaka to China). Busy pairs of places, long trips both ways: Singapore - Batam 169,000 to 29,000, Hong Kong - Shenzhen 613,000 to 303,000, Tokyo - Seoul 67,000 to 12,000, San Diego - Tijuana 79,000 to 61,000, Copenhagen - Skane 134,000 to 51,000.
Some rise: US to Mexico as a whole 100,000 to 272,000, Germany to Spain 23,000 to 71,000, Norway to Spain. Domestic trips don't change with F. Old saves load as before: they hold no trips, only a sandbox's own border values.
visible: as asked. The sandbox values above 1 are her 12-17 yes.

## Not in this plan

Holiday places' rooms, the domestic list and where a place's visitors land inside it (T-6846, in the T-7600 session). This plan holds only the shares for visitors from abroad, a column beside the domestic numbers in that landing's list file, read by the rows step. Everyday trips over borders (T-7559). The explorer's airport catchments (T-6847).

goals: none further away. Demand 6 (border trips match real counts) is about commutes and everyday trips: untouched. limits: ok, no fixed speed or memory number.

VERDICT: simplest
