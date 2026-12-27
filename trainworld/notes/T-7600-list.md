# Holiday places: the domestic list, for `pipeline/holiday_places.csv` (H1)

The 53 rows (and Kauai, added 12-26) of `artifacts/trainworld/review/holiday-places.md` with their place ids and unrounded sizes. Million people **at full**, before the income factor; blank = rule 1 (rooms). The 70% is `list_strength`, put on in `extras()`, never in the CSV.
The point is the resort itself (Kish, not Bandar Abbas), inside the place with the id. Japan's 79 towns come from `market_tourism.csv` (`T-7600-holidays.md`, section 3). Faraway sizes solved 12-26 on step 3c's rows (`rows/4-china`) by `artifacts/trainworld/scratch/t7600/s3/final/solve.py` (5 s); before that they came from `hand2.py` and `size4.py`, on a trial without income by region. The two nearby numbers haven't changed.

| Country | Id | Place | Faraway, M | Nearby, M | Sized from |
|---|---|---|---|---|---|
| AU | cis | Cairns | 4.3 |  | half of arriving domestic flyers |
| AU | gol | Gold Coast | 2.3 |  | half of arriving domestic flyers |
| BR | flr | Florianopolis | 2.6 |  | half of arriving domestic flyers |
| BR | cav | Foz do Iguacu | 2.1 |  | half of arriving domestic flyers |
| BR | mao | Maceio | 3 |  | half of arriving domestic flyers |
| BR | naa | Natal | 2.6 |  | half of arriving domestic flyers |
| BR | ted | Porto Seguro | 2.5 |  | half of arriving domestic flyers |
| CN | lpx | Lijiang | 11.6 |  | half of arriving domestic flyers |
| CN | wag | Sanya | 24.8 |  | half of arriving domestic flyers |
| CN | jgh | Xishuangbanna | 10.3 |  | half of arriving domestic flyers |
| CO | crs | Cartagena | 8.3 |  | half of arriving domestic flyers |
| ES | gra | Gran Canaria and Fuerteventura | 14.9 |  | half of arriving domestic flyers |
| ES | laz | Lanzarote | 5.3 |  | half of arriving domestic flyers |
| ES | tee | Tenerife | 16.2 |  | half of arriving domestic flyers |
| FR | htc | Corsica (northern part) | 3.6 |  | half of arriving domestic flyers |
| HR | spi | Dalmatia |  | 0.9 | counted visitors |
| IN | pru | Andaman Islands | 9.2 |  | half of arriving domestic flyers |
| IN | slx | Goa | 57.4 |  | visitors, rough |
| IN | tky | Ladakh | 4.5 |  | half of arriving domestic flyers |
| IR | bnb | Kish | 0.8 |  | half of arriving domestic flyers |
| IT | cgr | Cagliari | 1.9 |  | half of arriving domestic flyers |
| IT | ssi | Northern Sardinia | 1.2 |  | half of arriving domestic flyers |
| JP | oka | Okinawa | 38.5 |  | counted trips |
| JP | spk | Sapporo | 8.9 |  | counted trips |
| KR | jej | Jeju |  | 6.3 | counted visitors |
| MX | bej | Cancun | 24.3 |  | half of arriving domestic flyers |
| MX | loc | Los Cabos | 4.7 |  | half of arriving domestic flyers |
| MX | puv | Puerto Vallarta | 2.9 |  | half of arriving domestic flyers |
| NZ | dun | Queenstown | 1.2 |  | half of arriving domestic flyers |
| PH | klb | Boracay | 19.5 |  | half of arriving domestic flyers |
| PH | pty | Palawan | 2.7 |  | half of arriving domestic flyers |
| RU | pyt | Mineral Waters (Pyatigorsk) | 3.1 |  | half of arriving domestic flyers |
| RU | res | Sochi | 9.4 |  | visitors, rough |
| SA | mec | Mecca (pilgrims) | 37.3 |  | half of umrah performers |
| TH | bng | Pattaya | 56.9 |  | half of guests staying |
| TH | mnu | Samui | 2.1 |  | half of arriving domestic flyers |
| TR | anl | Antalya | 4.9 |  | half of arriving domestic flyers |
| TR | bdm | Bodrum | 5.9 |  | half of arriving domestic flyers |
| US | ata | Atlantic County | 4.2 |  | counted trips |
| US | esa | Escambia County | 3.5 |  | counted trips |
| US | hwa | Hawaii County | 16.3 |  | half of mainland visitors |
| US | hoo | Honolulu | 15 |  | half of mainland visitors |
| US | kuc | Kauai | 5.6 |  | half of mainland visitors |
| US | lav | Las Vegas | 15.1 |  | counted trips |
| US | let | Lee County | 9.9 |  | counted trips |
| US | mim | Miami | 16 |  | counted trips |
| US | msu | Missoula County | 5.1 |  | counted trips |
| US | neo | New Orleans | 3.2 |  | counted trips |
| US | orl | Orlando | 21.4 |  | counted trips |
| US | sst | Sarasota County | 1.2 |  | counted trips |
| US | tap | Tampa | 6.7 |  | counted trips |
| VN | dax | Da Lat | 44.2 |  | half of overnight guests |
| VN | nha | Nha Trang | 6.4 |  | half of arriving domestic flyers |
| VN | rah | Phu Quoc | 17.5 |  | half of arriving domestic flyers |

## What the new solve changed (12-26)

- **Same method and same targets**: US and Japanese places so that their counted pairs get the share of real that ordinary pairs get (US 0.335, Japan 0.672, weekday trips x 1.167), the others half of their arriving flyers or guests, a country's list cut where its other places would lose over 15%. Only Honolulu and Hawaii County changed method. Only Thailand is cut now (to 0.57).
- **Extras that moved over 10%, M people.** Up: Honolulu 5.4 to 15, Hawaii County 12.4 to 16.3, Pattaya 45.4 to 56.9, Andaman Islands 7.6 to 9.2, Phu Quoc 14.6 to 17.5, Mecca 31.7 to 37.3, Okinawa 32.9 to 38.5, Lanzarote 4.6 to 5.3, Sapporo 7.8 to 8.9, Bodrum 5.3 to 5.9, Antalya 4.4 to 4.9. Down: Sarasota County 1.9 to 1.2, Miami 22.3 to 16, Tampa 9 to 6.7, Escambia County 4.7 to 3.5, New Orleans 4 to 3.2, Lee County 12.2 to 9.9, Cagliari 2.3 to 1.9, Missoula County 6 to 5.1, Northern Sardinia 1.4 to 1.2.
- **Visits at 70%, against what Anita approved** ("At 70%" in `review/holiday-places.md`), M a year: Miami 12.4 to 11.3, Orlando 11.7 to 10.9, Tampa 5.4 to 4.7, Lee County 4.5 to 3.9, Escambia County 3.0 to 2.5, Las Vegas 12.2 to 11.4, Okinawa 3.0 to 3.5, Mecca 6.2 to 7.8, Goa 4.1 to 4.1, Da Lat 1.6 to 1.9, Honolulu 0.6 to 1.3.
- **What a country's unlisted places lose** at 70% against hotel rooms alone: Vietnam 11.6%, Saudi Arabia 11.5%, Thailand 10.5%, Spain and New Zealand 7.3%, Japan 7.1%, US 6.5%, the rest under 7%.
- Every row's expected faraway trips a weekday at 70%, for the check on the real rows: `s3/final/sizes.csv`, column `legs_weekday` (both directions, from the same country, 250 km and up).

## Hawaii was sized too small (12-26)

On step 3's rows, the faraway trips a year that people from the mainland make to each place, beside the visitors counted (Hawaii's tourism department, 2025, US West and US East by air, a person counted once on each island: 3.89M Oahu, 3.60M Maui County and Hawaii Island, 1.24M Kauai; times 0.85 so they add up to the 7.42M who came). The game's Hawaii County holds Maui.

| Place | Real | Now | Sized to half its visitors, at 70% | Extras now / at 70% / at full, M people |
|---|---|---|---|---|
| Honolulu | 3.31 | 0.61 | 1.27 | 4.3 / 10.7 / 14.5 |
| Hawaii County (with Maui) | 3.06 | 0.96 | 1.11 | 9.0 / 10.4 / 14.5 |
| Kauai, not on the list then | 1.06 | 0.03 | 0.38 | 0.3 / 3.8 / 5.3 |

- **Why**: the US places were sized so that counted trips on their pairs come out right, both directions together. All of Honolulu's million residents' long trips go to the mainland (1.47M a year against 0.61M visits), and those filled the count, so little was left for visitors.
- **Fix**: size Honolulu and Hawaii County (and Kauai, if it goes on the list) to half their counted visitors, as the places outside the US and Japan are. The survey allows it: Honolulu's three counted pairs are at 0.27 of real, all US pairs over 500 km at 0.34 (weekday against average day, both).
- **What it gives**: trips a weekday from 250 km and more, live / now / then: Honolulu 3,157 / 2,454 / about 5,300; Hawaii County 257 / 3,908 / about 5,100; Kauai 32 / 143 / about 1,800 with a list entry. The rest of the US loses 0.3%.
- **Kauai is on the list** (Anita said ok, 12-26, ask a-2026-12-26-26): the CSV has 54 rows with a size, all in `rows/5-final`. 48 of 52 places land within 1% of `legs_weekday`; Dunedin, Northern Sardinia, Kish and Sarasota County are 1 to 2% off from rounding to 0.1M.
- Checked on those rows (`s3/final/check5.py`): only listed places' `ta` and `hh` moved, no country without a listed place changed its `fh`, and no place makes over 0.6% more or fewer faraway trips.
- **Not the list's doing**: Honolulu - Hawaii County and Honolulu - Kauai are under 250 km, so nearby trips. The game has 45.8 and 15.5 thousand a day, both ways; airlines carry about 12.4 and 3.8 (BTS T-100 through Wikipedia, 10-2025 to 9-2026). Live was 33.5 and 11.4. The nearby rule doesn't know there is sea between them.

Script: `artifacts/trainworld/scratch/t7600/s3/ten/hono2.py`.
