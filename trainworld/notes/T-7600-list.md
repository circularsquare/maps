# Holiday places: the domestic list, for `pipeline/holiday_places.csv` (H1)

The 53 rows of `artifacts/trainworld/review/holiday-places.md` with their place ids and unrounded sizes. Million people **at full**, before the income factor; blank = rule 1 (rooms). The 70% is `list_strength`, put on in `extras()`, never in the CSV.
The point is the resort itself (Kish, not Bandar Abbas), inside the place with the id. Japan's 79 towns come from `market_tourism.csv` (`T-7600-holidays.md`, section 3). The sizes are made once more on the switch tree's rows before release.
Made by `artifacts/trainworld/scratch/t7600/s3/n14.py` from `hand2.py` (US, Japan) and `size4.py` (the rest).

| Country | Id | Place | Faraway, M | Nearby, M | Sized from |
|---|---|---|---|---|---|
| AU | cis | Cairns | 4.1 |  | half of arriving domestic flyers |
| AU | gol | Gold Coast | 2.3 |  | half of arriving domestic flyers |
| BR | flr | Florianopolis | 2.4 |  | half of arriving domestic flyers |
| BR | cav | Foz do Iguacu | 2.1 |  | half of arriving domestic flyers |
| BR | mao | Maceio | 2.9 |  | half of arriving domestic flyers |
| BR | naa | Natal | 2.4 |  | half of arriving domestic flyers |
| BR | ted | Porto Seguro | 2.3 |  | half of arriving domestic flyers |
| CN | lpx | Lijiang | 11.6 |  | half of arriving domestic flyers |
| CN | wag | Sanya | 24.3 |  | half of arriving domestic flyers |
| CN | jgh | Xishuangbanna | 9.9 |  | half of arriving domestic flyers |
| CO | crs | Cartagena | 9.0 |  | half of arriving domestic flyers |
| ES | gra | Gran Canaria and Fuerteventura | 13.9 |  | half of arriving domestic flyers |
| ES | laz | Lanzarote | 4.6 |  | half of arriving domestic flyers |
| ES | tee | Tenerife | 15.7 |  | half of arriving domestic flyers |
| FR | htc | Corsica (northern part) | 3.4 |  | half of arriving domestic flyers |
| HR | spi | Dalmatia |  | 0.9 | counted visitors |
| IN | pru | Andaman Islands | 7.6 |  | half of arriving domestic flyers |
| IN | slx | Goa | 53 |  | visitors, rough |
| IN | tky | Ladakh | 4.2 |  | half of arriving domestic flyers |
| IR | bnb | Kish | 0.8 |  | half of arriving domestic flyers |
| IT | cgr | Cagliari | 2.3 |  | half of arriving domestic flyers |
| IT | ssi | Northern Sardinia | 1.4 |  | half of arriving domestic flyers |
| JP | oka | Okinawa | 32.9 |  | counted trips |
| JP | spk | Sapporo | 7.8 |  | counted trips |
| KR | jej | Jeju |  | 6.3 | counted visitors |
| MX | bej | Cancun | 24.6 |  | half of arriving domestic flyers |
| MX | loc | Los Cabos | 4.8 |  | half of arriving domestic flyers |
| MX | puv | Puerto Vallarta | 3.1 |  | half of arriving domestic flyers |
| NZ | dun | Queenstown | 1.2 |  | half of arriving domestic flyers |
| PH | klb | Boracay | 19.4 |  | half of arriving domestic flyers |
| PH | pty | Palawan | 2.8 |  | half of arriving domestic flyers |
| RU | pyt | Mineral Waters (Pyatigorsk) | 3.2 |  | half of arriving domestic flyers |
| RU | res | Sochi | 10 |  | visitors, rough |
| SA | mec | Mecca (pilgrims) | 31.7 |  | half of umrah performers |
| TH | bng | Pattaya | 45.4 |  | half of guests staying |
| TH | mnu | Samui | 1.9 |  | half of arriving domestic flyers |
| TR | anl | Antalya | 4.4 |  | half of arriving domestic flyers |
| TR | bdm | Bodrum | 5.3 |  | half of arriving domestic flyers |
| US | ata | Atlantic County | 4.7 |  | counted trips |
| US | esa | Escambia County | 4.7 |  | counted trips |
| US | hwa | Hawaii County | 12.4 |  | counted trips |
| US | hoo | Honolulu | 5.4 |  | counted trips |
| US | lav | Las Vegas | 15.3 |  | counted trips |
| US | let | Lee County | 12.2 |  | counted trips |
| US | mim | Miami | 22.3 |  | counted trips |
| US | msu | Missoula County | 6.0 |  | counted trips |
| US | neo | New Orleans | 4.0 |  | counted trips |
| US | orl | Orlando | 23.3 |  | counted trips |
| US | sst | Sarasota County | 1.9 |  | counted trips |
| US | tap | Tampa | 9.0 |  | counted trips |
| VN | dax | Da Lat | 40.2 |  | half of overnight guests |
| VN | nha | Nha Trang | 5.9 |  | half of arriving domestic flyers |
| VN | rah | Phu Quoc | 14.6 |  | half of arriving domestic flyers |

## Hawaii is sized too small (12-26)

On step 3's rows, the faraway trips a year that people from the mainland make to each place, beside the visitors counted (Hawaii's tourism department, 2025, US West and US East by air, a person counted once on each island: 3.89M Oahu, 3.60M Maui County and Hawaii Island, 1.24M Kauai; times 0.85 so they add up to the 7.42M who came). The game's Hawaii County holds Maui.

| Place | Real | Now | Sized to half its visitors, at 70% | Extras now / at 70% / at full, M people |
|---|---|---|---|---|
| Honolulu | 3.31 | 0.61 | 1.27 | 4.3 / 10.7 / 14.5 |
| Hawaii County (with Maui) | 3.06 | 0.96 | 1.11 | 9.0 / 10.4 / 14.5 |
| Kauai, not on the list | 1.06 | 0.03 | 0.38 | 0.3 / 3.8 / 5.3 |

- **Why**: the US places were sized so that counted trips on their pairs come out right, both directions together. All of Honolulu's million residents' long trips go to the mainland (1.47M a year against 0.61M visits), and those filled the count, so little was left for visitors.
- **Fix**: size Honolulu and Hawaii County (and Kauai, if it goes on the list) to half their counted visitors, as the places outside the US and Japan are. The survey allows it: Honolulu's three counted pairs are at 0.27 of real, all US pairs over 500 km at 0.34 (weekday against average day, both).
- **What it gives**: trips a weekday from 250 km and more, live / now / then: Honolulu 3,157 / 2,454 / about 5,100; Hawaii County 257 / 3,908 / about 4,500; Kauai 32 / 143 / about 1,650 with a list entry. The rest of the US loses 0.3%.
- The CSV changes with all the other sizes, once, on step 3c's rows. Kauai is a new entry and waits for Anita.
- **Not the list's doing**: Honolulu - Hawaii County and Honolulu - Kauai are under 250 km, so nearby trips. The game has 45.8 and 15.5 thousand a day, both ways; airlines carry about 12.4 and 3.8 (BTS T-100 through Wikipedia, 10-2025 to 9-2026). Live was 33.5 and 11.4. The nearby rule doesn't know there is sea between them.

Script: `artifacts/trainworld/scratch/t7600/s3/ten/hono2.py`.
