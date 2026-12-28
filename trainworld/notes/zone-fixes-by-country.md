# Zone fixes waiting for their country's next rebuild

Read this before preparing any country's rebuild and fold in what it lists; strike an entry when it ships. Kept by T-5059: people in no zone
(was T-4918) and land in the wrong zone. The entries are the task texts as they stood when folded in here on 2026-12-21.

## People in no zone (T-4918)

Islands first (Anita 11-30: islands get a little priority). Checked 12-27 against outlines, packs and place lists; people from GHSL 2025.

### India (Lakshadweep, Nicobars)
- T-4918 Lakshadweep (Kavaratti's group 22,341, Andrott 9,428, Minicoy 8,948, Agatti 7,800) and the Nicobars (Car Nicobar 17,223, Great Nicobar 7,200, Nancowry 4,900)
  are in no zone: islands with no zone within reach. Goal: each inhabited group in a zone. notes/T-3434.md

### Colombia (San Andres)
- T-4918 San Andres (56,000) and Providencia (3,500) are in no zone. Goal: in a zone (her 11-19 rule, every inhabited Caribbean island group, T-3762).

### Ecuador (Galapagos)
- T-4918 The Galapagos (Santa Cruz 21,500, San Cristobal 10,600, Isabela 3,300) are in no zone. Goal: in a zone.

### Vietnam (Con Dao)
- T-4918 Con Dao (6,800) is in no zone, below the floor for a zone alone (T-1744). Goal: in a zone.

### Brazil (Fernando de Noronha)
- T-4918 Fernando de Noronha (3,000) is in no zone. Goal: in a zone.

### Venezuela
- T-3701 [P3] {L:region-redraws} Merge Carora into a neighbour
  - Context: From T-3671: tsx (Carora, 0.20M) is parked, so dark, because one square holds 41% of its jobs. A neighbour that touches it (irb Iribarren, scv or cbl) can take it at Venezuela's next join.
  - Goal: Carora's 0.20M people in the game inside a neighbour's zone.
  - Other: notes/T-3671.md

### Canada
- Small pieces of land apart from their zone after the 12-21 redraw (T-6995; artifacts/trainworld/t6995-split-zones.json): Saskatoon 134 km2 at
  (-107.79, 54.33), Prince George 84 km2, Winnipeg 37 and 17 km2, Kenora 31 km2, all remote; Sudbury 31 km2 at (-80.30, 45.53), which touches Barrie's zone.

### Guatemala (Solola) and Canada (Madeleine)
- T-1376 [P3] {L:region-redraws} Madeleine Islands zone fails the park check
  - Context: The park check now fails a build only when 2.0 or more of the park draw is off the cells (T-1738), so retry lel and scd. Solola (scd, 0.56M, 6 of 31 parks off every cell) is dark beside Chimaltenango, with Lago de Atitlan's unit (31,196, T-3660). Les Iles-de-la-Madeleine has 12,000 people.
  - Goal: Both zones built with parks on cells (or the check let through for parks at the water's edge), or Madeleine left as dead space; Solola, at 0.56M, not left dark.
  - Other: notes/T-1239.md

### Brazil, Saudi Arabia, South Africa
- T-2966 [P3] {L:region-redraws} Reach-country dead space
  - Context: Altamira, Itaituba, Sharurah and Dawid Kruiper (118,000-145,000 people each) are dead space in countries built before reach_from_people.
  - Goal: Those four towns in the game, each in a zone, at their countries' next replan.
  - Other: notes/T-2897.md

### Iran (Isfahan) and China (Ninghe)
- T-3843 [P3] {L:region-redraws} Land in no outline at Isfahan and Ninghe
  - Context: A 141 km2 strip on Isfahan's north edge (51.624, 32.739), between the outlines of bcs and isf, holds about 70,000-137,000 people and is in no pack. Ninghe's 4,645 people (T-1232) sit in tag's outline only by a hand fix that tag's next rebuild loses. Duhok's 1.45x of Iraq's census rides with T-4656.
  - Goal: The strip's people in bcs's or isf's zone; Ninghe stays in tag after a rebuild.
  - Other: notes/T-3763.md

### Malaysia
- T-5276 [P3] {L:world-rebuild} Add central parts of Malaysia
  - Context: Anita 12-02 (low prio overall, player request): fill in the central parts of Malaysia missing from the current packs.
  - Goal: Central Malaysia zones are built and joined into the Malaysia packs.

### Myanmar
- T-1738 Bhamo, Myanmar's last zone (0.44M, `bmo`, parked): its busiest square sits on a GHSL pile-up of 23,697 people in one village square in
  Mansi, not on a town. Goal: built with its people spread off that square (or held). notes/T-1738.md section 16

### Venezuela
- T-3706 [P4] {L:new-countries} Venezuela's trips to Caracas look low
  - Context: Discord bug-reports 2026-11-18 (lekker puh): Venezuela intercity travel "should be boosted", most of all the Valles del Tuy cities (Charallave, Cúa, Ocumare) to Caracas, less the Altos Mirandinos. You, 11-18: "no need to worry about the venezuela intercity demand yet, thats fine tuning we can do later".
  - Goal: Compared with any published commute or travel figure for those pairs; a fix proposed to you if one is clearly off, else recorded as within the worldwide rule.
  - 12-21: Venezuela still has the commuting cut; compare after its no-cut solve (T-5548).

## Land in the wrong zone (T-5059; its own list is notes/T-5059.md)

### Vietnam
- T-5582 Four pairs of small Mekong Delta zones merged: Go Cong Dong + Go Cong (811,000 people), Tan Thanh + Duc Hoa (710,000), Sa Dec + Cao Lanh
  (1.16M), My Tho + Cai Lay (1.10M). Players find the zones south of Ho Chi Minh City too small: they cover about a quarter of the land of Thailand's.
  Anita 12-27, asked whether to merge only these four at the next rebuild: "sure idk". No rebuild for this alone, and she looks at a map of the redraw
  first. The five northern pairs are left as they are. notes/T-5582.md

### Egypt
- T-2969 [P3] {L:region-redraws} {after:T-2714} Kharga oasis needs its own zone
  - Context: Kharga is in the Juhayna zone with a Sohag valley markaz 200 km of desert away. Proposed order: T-2714's Egypt census screen, then one Egypt replan whose dry run shows Kharga alone (a rule change first if not), with t4876-asy-eg's two rows built inside it.
  - Goal: Kharga gets a zone of about 0.1M on Egypt's next replan.
  - Other: notes/T-2897.md

### Norway
- T-3942 [P3] {L:region-redraws} Norway zone borders
  - Context: Your scratch pad, 11-21: "someone keeps complaining about norway zone borders, not super high prio can do with other zone redraws". The player (artifacts/trainworld/board/20261120-233223-7f4b.png): split the Bergen zone so Stavanger has its own, and the islands now in Oslo's zone belong with Ostfold.
  - Goal: Stavanger its own zone and those islands in Ostfold's, with Norway's next zone rebuild.

### UAE
- T-5563 [P3] {L:region-redraws} Split Abu Dhabi and Al Ain with OSM's regions
  - Context: T-2714 screen: the UAE has no census figures below the emirate; separating Abu Dhabi city and Al Ain needs the plan's UAE units replaced with OSM's three Abu Dhabi regions (in the gcc extract), then a UAE replan.
  - Goal: Abu Dhabi and Al Ain are separate zones with sensible populations after the UAE replan.
  - Other: notes/T-2714.md

### Spain, Uzbekistan, China, US
- T-7123 [P3] {L:region-redraws} Four zone fixes in Madrid west, Uzbekistan, Dazhou and Chicago
  - Context: 4 reports from 4 players, 12-14 to 12-18: Madrid's west edge (Peguerinos, El Pimpollar) is in no zone, Almalyk is split and part of Samarkand is missing, Dazhou and Dachuan are one city, Chicago and Lake County are separate. T-3843 and T-5059 are nearest and name none. Reach: few each.
  - Goal: Each of the four places is in the zone players expect.
- **Europe, all of it: its own overnight run after the long trips switch has landed**, or earlier with any other recalculation of all Europe (T-7559, medium priority, Anita 12-25: "yeah lets raise europe to 10% and also add those published counts", "just like medium priority ig. like lower than this bigger long trips change"): open land borders 0.07 to 0.10 (Italy - Slovenia stays 0.05), and published worker counts placed on Austria - Hungary, Austria - Slovakia, Denmark - Sweden, Czechia - Germany and Poland - Germany, a bit under the counts. Figures: the end of notes/T-7559.md. About 6 h. The switch can't carry it: it makes long trip rows and a border fit (minutes), solves no commutes, wants the queue empty and proves each step against the state before it (T-7600-joint.md section 4). The code half (the multiplier and the count rows) can be built and reviewed before.
- Bhutan (thp, looked at on 8800 12-25, T-7721): Paro International (VQPR, PBH) isn't in the game, skipped as "no passenger count" because Wikidata has none. Add a published yearly count to pipeline/airport_passengers.csv, then refresh the zone's airports (no rebuild). Samdrup Jongkhar on the southeast border has about 500 people within 4 km because the town is still in an Indian zone (T-7722).
- Tashkent (tas) opens south of the city, its centre off the top of the screen: registry `center` is 69.2106, 41.1947 (a copy of `origin`), the
  city is near 69.25, 41.31. Move `center` only, never `origin` (151 zones already have the two apart). Needs no rebuild: do it with the next
  registry change. From report r-098ecfaa, 2026-12-23.

### Pakistan
- T-4685 [P4] {L:region-redraws} Mirwah and Mehrabpur names in capitals
  - Context: From T-2251: zone names "MIRWAH" and "MEHRABPUR" show in raw capitals; six border towns' centres also sit just outside their outlines (points in notes/T-2251.md).
  - Goal: Normal-case names, and the six centres inside their outlines, at those zones' next rebuild.

12-21 check: Norway's Rogaland has been its own zone since 11-26 (T-3942's Stavanger half is done; the islands are left).
Isfahan's strip (51.624, 32.739) is still in neither isf nor bcs.

## Zone centres far from the town the zone is named for (checks/zone_origins.py, 2026-12-21; none in China)

Of 28 over 25 km, the rest already carry the name of the town their centre is in (zone-names.json). Look at these at their
country's next rebuild: THA phi Phimai 28 km.
Centre in no zone: PRK sms Samsu, IRN bcs Barkhar (T-3843's strip).

## Handed over by the trainworld orchestrator, not yet in a rebuild

- 12-15, T-5059's five calls (Greater Cairo's new cities, Al-Kharga, Lesosibirsk, Trairao; ask a-2026-12-15-3), her words: "zone
  pieces: i dont particularly care about these places. we should do them on next rebuild of these regions." (Egypt, Russia, Brazil)
- 12-12, players' place requests, her "yeah we can add these as build queue, none that high prio": Scranton and Wilkes-Barre
  (1797019689, US), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk (1796725019, Russia), Chicago's real network in
  sandbox (1796695391).
- 12-12, data bugs (artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md 11-13): Shanghai's and Nanjing's real
  networks differ (1796716289, 1796717491); Macau's land mostly in Zhuhai's zone (1796956127); North Korea's Chagang shows as
  Jeogang-do (Discord 1581283195847049350).
- 12-24, Russia at 10 km (T-7634): four towns with no neighbour (vot, xac, xad, yak) are in no joint solve, so they keep 8 km until they are built again. Small effect.
- 12-24, people in a region in 0.4.7.4 and in none now (cells of tree t5900's packs against today's outlines): Sharurah, SA, 126,000 (47.114, 17.495; was in Dammam's, gone since T-6994's rebuild; cause not looked up, T-2897 lists it as past reach); Dalian's 58,000 at 121.745, 39.474; Formosa, AR, 21,000 at -59.363, -26.322. Look at each at its country's next rebuild.
- Any country: 115 zones have a hairline spike in their outline (T-4722, 11-29). A zone built again gets it fixed (boundary_spikes.py); the two queue
  jobs that would have recut them all were dropped 12-22, as their task is closed.
