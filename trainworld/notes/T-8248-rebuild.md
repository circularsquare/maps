# T-8248 rebuild of shipped networks

**34 ready, 8 held by lost_service.** All 1,825 rebuilt lines run. No place exceeds 90% at any of the three levels. The four remaining detours also occur in the shipped saves. High-demand trains fall from 21,695 to 20,900. Repeated line names fall from 626 extra copies to 37. No files shipped.

## Comparison

The label column counts changes in the number of copies of each name, so a joined station can reduce the count without removing the name. The inventory below lists distinct names that disappear or appear. The stopped and capacity columns cover the rebuild. The first number is shipped and the second is rebuilt. Stations count named station records, including separate platforms, excluding plain track joins. Trains are the high-demand fleet. Repeats count copies beyond the first identical line name. Sizes are compressed bytes before removing build-only header fields from the new files. Lost counts routes and served station names separately. Capacity counts places over 90% at levels 0, 1 and 2. Detours count directional hops exceeding both 300 m extra and 1.5 times the model distance.

|City|Lines|Stations|Lost R/S|Stopped|Over 90%|Trains|Repeats|Detours|Label copies −/+|Bytes|
|---|---|---|---|---|---|---|---|---|---|---|
|bei|38 → 38|595 → 595|0/0|0|0/0/0|692 → 692|4 → 1|0 → 0|0/0|57166 → 57583|
|ber|122 → 122|1375 → 1375|0/0|0|0/0/0|1175 → 1119|29 → 1|0 → 0|0/0|165377 → 178118|
|cai|8 → 7|124 → 116|1/4|0|0/0/0|125 → 122|2 → 0|0 → 0|8/0|8437 → 10735|
|chg|21 → 21|494 → 494|0/0|0|0/0/0|516 → 516|3 → 2|0 → 0|0/0|42635 → 43201|
|cho|20 → 20|358 → 376|1/1|0|0/0/0|307 → 330|6 → 0|0 → 0|1/19|31326 → 40835|
|chs|9 → 9|180 → 180|0/0|0|0/0/0|200 → 197|1 → 0|0 → 0|0/0|16004 → 16111|
|fuk|37 → 37|386 → 386|0/0|0|0/0/0|318 → 318|5 → 0|0 → 0|0/0|50474 → 51784|
|gua|40 → 40|475 → 475|0/0|0|0/0/0|488 → 480|13 → 0|0 → 0|0/0|55936 → 56702|
|hag|18 → 18|343 → 350|0/3|0|0/0/0|379 → 373|5 → 0|4 → 0|3/10|27769 → 34113|
|hij|17 → 17|214 → 214|0/0|0|0/0/0|201 → 188|2 → 0|0 → 0|0/0|27612 → 28561|
|hon|37 → 37|321 → 321|0/0|0|0/0/0|298 → 276|14 → 0|0 → 0|0/0|40329 → 42319|
|ist|23 → 23|316 → 316|0/0|0|0/0/0|270 → 264|3 → 0|0 → 0|0/0|34554 → 34901|
|lon|171 → 168|1120 → 1113|0/0|0|0/0/0|1043 → 932|139 → 3|0 → 0|13/6|142472 → 216123|
|mad|33 → 33|469 → 469|0/0|0|0/0/0|476 → 475|5 → 0|0 → 0|0/0|55631 → 57608|
|mel|108 → 108|1220 → 1220|0/0|0|0/0/0|650 → 554|59 → 4|3 → 0|0/0|115117 → 123987|
|mex|14 → 14|220 → 220|0/0|0|0/0/0|234 → 232|0 → 0|0 → 0|0/0|18971 → 18958|
|mos|103 → 103|1190 → 1190|0/0|0|0/0/0|1358 → 1241|24 → 7|2 → 2|0/0|136418 → 146542|
|nan|16 → 16|304 → 304|0/0|0|0/0/0|352 → 349|0 → 0|0 → 0|0/0|29388 → 29432|
|ned|17 → 17|342 → 342|0/0|0|0/0/0|314 → 311|4 → 0|0 → 0|0/0|33577 → 34159|
|ngo|69 → 69|956 → 956|0/0|0|0/0/0|619 → 615|13 → 0|0 → 0|0/0|119958 → 122230|
|nyc|111 → 108|1058 → 1027|0/1|0|0/0/0|660 → 676|50 → 2|1 → 1|33/2|143206 → 139702|
|osa|160 → 160|1515 → 1515|0/0|0|0/0/0|1322 → 1231|93 → 8|2 → 1|0/0|210206 → 223293|
|par|97 → 97|1247 → 1230|0/0|0|0/0/0|1058 → 1019|50 → 2|0 → 0|24/7|110284 → 160325|
|qin|11 → 10|164 → 153|1/1|0|0/0/0|178 → 169|4 → 0|0 → 0|13/2|12627 → 16045|
|sai|89 → 89|814 → 814|0/0|0|0/0/0|934 → 859|9 → 3|1 → 0|0/0|85181 → 88190|
|san|16 → 16|162 → 162|0/0|0|0/0/0|178 → 178|6 → 3|0 → 0|0/0|14857 → 15106|
|sao|18 → 18|211 → 211|0/0|0|0/0/0|174 → 172|2 → 0|0 → 0|0/0|27384 → 27579|
|sdj|17 → 17|160 → 160|0/0|0|0/0/0|70 → 67|3 → 0|0 → 0|0/0|24379 → 24596|
|seo|42 → 42|744 → 744|0/0|0|0/0/0|670 → 669|20 → 0|0 → 0|0/0|70588 → 72855|
|sha|30 → 30|625 → 625|0/0|0|0/0/0|648 → 637|6 → 0|0 → 0|0/0|58761 → 60092|
|shy|7 → 7|182 → 182|0/0|0|0/0/0|191 → 191|0 → 0|0 → 0|0/0|11503 → 13999|
|shz|25 → 25|491 → 491|0/0|0|0/0/0|521 → 516|5 → 0|0 → 0|0/0|48151 → 49813|
|sin|22 → 15|264 → 237|1/9|0|0/0/0|211 → 204|11 → 1|0 → 0|27/0|19502 → 23742|
|spk|9 → 9|112 → 112|0/0|0|0/0/0|115 → 115|1 → 0|0 → 0|0/0|13099 → 13374|
|suz|18 → 18|401 → 401|0/0|0|0/0/0|386 → 384|7 → 0|0 → 0|0/0|33647 → 34320|
|tai|18 → 18|243 → 243|0/0|0|0/0/0|269 → 269|5 → 0|0 → 0|0/0|30410 → 30888|
|tia|13 → 13|257 → 280|0/1|0|0/0/0|273 → 297|1 → 0|0 → 0|1/24|15858 → 21608|
|tor|40 → 40|771 → 537|0/10|0|0/0/0|290 → 300|16 → 0|0 → 0|243/9|58892 → 48403|
|tyo|133 → 133|1933 → 1933|0/0|0|0/0/0|2515 → 2346|3 → 0|0 → 0|0/0|157224 → 224047|
|wuh|18 → 18|401 → 401|0/0|0|0/0/0|425 → 425|1 → 0|0 → 0|0/0|36583 → 36838|
|xia|13 → 13|290 → 290|0/0|0|0/0/0|321 → 321|1 → 0|0 → 0|0/0|20515 → 20527|
|zhe|12 → 12|237 → 237|0/0|0|0/0/0|271 → 271|1 → 0|0 → 0|0/0|17565 → 17579|

## Detours in both directions

Shipped distances are estimates along each saved path through its control points, with consecutive spans of the same track counted once and Mercator scale removed. Stored return paths are read separately. The rebuilt figures are run distances from realsave. Both use the rebuilt corridor model and realauto.detours.


The old saves do not record hop distances. I matched consecutive stops in either orientation, including 57 reversed Tokyo stop lists. I aligned apparent renames only for measuring distances. The service check uses the original names. The shipped Gudangxincun appears below under its rebuilt spelling, Gudang Xincun. Its position moved about 640 m, so the old Line 3 flags include that change.

The old figures cover comparable pairs only. These shipped hops had no direct match in the rebuilt model, counted once per pair along each line before checking both directions — cai 3/139, lon 8/2,246, nyc 8/1,655, par 14/1,598, sin 5/299 and tor 12/822. The rebuilt check covers all lines. The distances on old paths approximate curves and turnbacks. Each rebuilt flag has a shipped match on the same line, station pair and direction.

- hag · Shipped · 3 (out) · Gudang → Gudang Xincun · 1613 m vs 974 m
- hag · Shipped · 3 (back) · Gudang Xincun → Gudang · 1613 m vs 974 m
- hag · Shipped · 3 (out) · Gudang Xincun → Gudang · 1613 m vs 974 m
- hag · Shipped · 3 (back) · Gudang → Gudang Xincun · 1613 m vs 974 m
- mel · Shipped · CBE (back) · Dandenong → Lynbrook · 68117 m vs 8420 m
- mel · Shipped · WIL (back) · Newport → North Williamstown · 11878 m vs 1766 m
- mel · Shipped · 72 (out) · Stop 57: High Street → Stop 58: Bell Street · 1524 m vs 291 m
- mos · Shipped · 23 (back) · Shkola imeni Zoi i Aleksandra Kosmodemyanskikh → Metro «Voykovskaya» · 1005 m vs 588 m
- mos · Shipped · 30 (back) · Shkola imeni Zoi i Aleksandra Kosmodemyanskikh → Metro «Voykovskaya» · 1005 m vs 588 m
- mos · Rebuilt · 23 (back) · Shkola imeni Zoi i Aleksandra Kosmodemyanskikh → Metro «Voykovskaya» · 936 m vs 588 m
- mos · Rebuilt · 30 (back) · Shkola imeni Zoi i Aleksandra Kosmodemyanskikh → Metro «Voykovskaya» · 936 m vs 588 m
- nyc · Shipped · G (out) · Church Av → Fort Hamilton Pkwy · 16100 m vs 902 m
- nyc · Rebuilt · G (out) · Church Av → Fort Hamilton Pkwy · 1408 m vs 902 m
- osa · Shipped · JR Wakayama Line (back) · Oji → Hatakeda · 12287 m vs 2711 m
- osa · Shipped · KB (back) · Suzurandai → Suzurandai Nishi-guchi · 8803 m vs 730 m
- osa · Rebuilt · KB (back) · Suzurandai → Suzurandai Nishi-guchi · 1436 m vs 730 m
- sai · Shipped · Turisticheskiy tramvay T1 (out) · Muzey gorodskogo elektricheskogo transporta → stantsiya metro «Vasileostrovskaya» · 1725 m vs 1017 m

## Build and checks

The orchestrator supplied realsave from clean master sim 736fa1eff. One two-core claim covered the run. The outputs are in artifacts/trainworld/scratch/t8248b/out. All 35 extracts match the t8193/out originals byte for byte. The seven hand-built networks used local feeds, including the New York GTFS and MTA records, Tokyo census and S12 records, Seoul timetable and generated TTC groups. The map graphs missing locally came from t8073/graphs. No downloads.

The network bodies and detour results match the t8248m reference rebuilds for mel, hij and mos. The reference header level was 128 and this run writes 129. Moscow is one compressed byte larger. No reference file replaced a build.

## Why eight cities are held

- **cai** — The extract excludes APM MiniMetro as an internal airport shuttle. All four stops from TB1 through Air Mall and Car Park to TB2 & TB3 disappear.
- **cho** — Line 1, Bishan SkyShuttle now uses code 1 from Subway Line 1 to Chengyu Railway Station. Line 10 uses Terminal 3 of Jiangbei Airport at the old coordinates. Line 15 adds Jingkou to Liangjiang Movie City. Two identical BT patterns between Dalu and Bishan become one.
- **hag** — Line 3 changes Gudangxincun to Gudang Xincun and Taohuahugongyuan to Taohuahu Park. Line 6 changes Tanhuaan Road to Tanhua'an Road. The latter two positions match. Line 9 extends from Long’an to Tangqi.
- **nyc** — The raw NLR patterns still include Penn Station Light Rail Arrival. Both saved arrival patterns now use Penn Station Light Rail Departure at Newark, so the old name fails the check. The Speonk–Southampton Montauk Branch, South Amboy–New York Penn NJCL and Waldwick–Hoboken MNBN patterns also disappear as separate lines. All three route names survive.
- **qin** — Route 11 becomes Oceantec Valley Line from Miaoling Road to Qiangu Mountain. International Horticultural Expo Garden becomes International Horticultural Expo Park at the same coordinates. The two identical R1 stop lists from Chengyang Wholesale Market to Qingte Xiaozhen become one.
- **sin** — The extract excludes Changi Airport Skytrain as an airport shuttle, removing five lines. The two Sengkang SKLRT loops retain only clockwise-labelled patterns. The two anticlockwise labels disappear. Their other stops survive in reverse order.
- **tia** — Line 8 uses Haihejiaoyuyuanqu in place of Haihe Educational Park, 135 m away, and now starts at Zhongbei instead of Lushui Avenue. The Jinjing line extends past Jingwu to Tuanboyixueyuan.
- **tor** — The TTC group and station joins leave fewer separate stops. The 504 uses Dundas West and the other side of Marion, 504 and 508 use the west side of Bay, and 501 and 508 use a shared Glendale name. On 512 five west-side labels have east-side counterparts. Vaughan Road has no same-intersection label in the rebuilt stop list. The closest is Bathurst, 34 m away. The ten lost labels are listed below.

## Opening the scratch saves

Headless game on localhost port 6131, sandbox starts with the scratch file supplied in memory and the build-only lineEnds field removed as at ship time. Each request was served once. All six reached final demand with no browser errors. Screenshots and alert text are in scratch/t8248b under the city code, PNG and JSON respectively.

- **mel** — Blue and purple tracks curve together at Dandenong. No alert.
- **hij** — The west tram branch joins the north–south tracks at Dobashi beside the river. No alert.
- **ber** — The ring surrounds the dense east–west tracks through central Berlin. No alert.
- **hon** — Rail lines cross the harbour above the island tram corridor. All 13 alerts concern passenger crowding, led by EAL Lok Ma Chau to Admiralty.
- **nyc** — Dense purple destination circles obscure much of Midtown. One crowding alert on PATH World Trade Center to Hoboken.
- **tyo** — Multiple central routes converge east of the Imperial Palace. One crowding alert on 荒川線.

## Remaining repeated names

- bei · S1 Qiaozhuangdong - Liangxiang express ×2
- ber · RE5 Fürstenberg (Havel) - Berlin Südkreuz ×2
- chg · 18 South Railway Station - Tianfu Railway Station ×2, 19 Jinxing - Tianfu Railway Station ×2
- lon · Southeastern Cannon Street LU ×2, Stansted Express Liverpool Street LU - Stansted Airport express ×2, c2c Tower Hill - Stanford-le-Hope ×2
- mel · GWY Glen Waverley - Flinders Street express ×2, HBE Hurstbridge - Flinders Street express ×2, LIL Mooroolbark - Flinders Street express ×2, RCE Flemington Racecourse - Flinders Street express ×2
- mos · Leningradskiy vokzal - Klin ×2, Leningradskiy vokzal - Zelenograd-Kryukovo ×3, Paveletskiy vokzal - Barybino ×2, Paveletskiy vokzal - Domodedovo ×2, Paveletskiy vokzal - Ozherele ×2, Savyolovskiy vokzal - Dubna ×2
- nyc · MNBN Suffern - Hoboken ×2, NLR Grove Street Light Rail - Penn Station Light Rail Departure ×2
- osa · A;B Himeji - Yamashina ×2, A;B Yamashina - Aboshi ×2, Arima-Sanda Line Express (Shinkaichi - Sanda) ×3, D Kyoto - Nara express ×2, HK Osaka-Umeda - Kyoto Kawaramachi express ×3, NK Namba - Wakayamadaigakumae express ×2
- par · 10 Gare d'Austerlitz - Boulogne Pont de Saint-Cloud ×2, 7B Louis Blanc - Pré-Saint-Gervais ×2
- sai · Finlyandskiy vokzal - Melnichnyy Ruchey ×2, Moskovskiy vokzal - Tosno ×3
- san · L2 Hospital El Pino - Vespucio Norte express ×2, L4 Plaza de Puente Alto - Tobalaba express ×2, L5 Plaza de Maipú - Vicente Valdés express ×2
- sin · PGLRT Punggol ×2

## Changes on the map

The t8193 files for cai, cho, hag, qin, shy, sin and tia postdate their shipped saves. Position changes below compare the saves and can include track joins as well as source changes. For shy, all seven lines and station names remain. London loses three line patterns overall but retains every route and served station name. Paris keeps all 97 lines. The lists include every missing served label with the original line and nearest rebuilt stop. Proximity alone does not establish equivalent service. All other cities retain their distinct station names.

### nyc

- NLR · Penn Station Light Rail Arrival · nearest rebuilt stop Newark Penn (16 m)
- NLR · Penn Station Light Rail Arrival · nearest rebuilt stop Newark Penn (35 m)

Station labels new to the map — Aqueduct Racetrack.

### tor

- 504 · Edna Ave at Dundas St West · nearest rebuilt stop Dundas West (27 m)
- 504 · King St West at Bay St East Side · nearest rebuilt stop King St West at Bay St West Side (6 m)
- 508 · King St West at Bay St East Side · nearest rebuilt stop King St West at Bay St West Side (8 m)
- 504 · Roncesvalles Ave at Marion St South Side · nearest rebuilt stop Roncesvalles Ave at Marion St North Side (6 m)
- 512 · St Clair Ave West at Christie St West Side · nearest rebuilt stop St Clair Ave West at Christie St East Side (19 m)
- 512 · St Clair Ave West at Deer Park Cres West Side · nearest rebuilt stop St Clair Ave West at Deer Park Cres East Side (8 m)
- 512 · St Clair Ave West at Northcliffe Blvd West Side · nearest rebuilt stop St Clair Ave West at Northcliffe Blvd East Side (9 m)
- 512 · St Clair Ave West at Spadina Rd West Side · nearest rebuilt stop St Clair Ave West at Spadina Rd East Side (10 m)
- 512 · St Clair Ave West at Vaughan Rd West Side · nearest rebuilt stop St Clair Ave West at Bathurst St West Side (34 m)
- 512 · St Clair Ave West at Winona Dr West Side · nearest rebuilt stop St Clair Ave West at Winona Dr East Side (6 m)
- 501, 508 · The Queensway at Glendale Ave East Side - St Joseph's Health Centre · nearest rebuilt stop The Queensway at Glendale Ave - St Joseph's Health Centre (50 m)

Station labels new to the map — Queen St West at Sudbury St, Spadina Ave at Bloor St West, Spadina Ave at Bremner Blvd North Side, The Queensway at Colborne Lodge Dr East Side, The Queensway at Ellis Ave East Side.

### cai

- APM · Air Mall · nearest rebuilt stop Omar Ebn Elkhatab (1906 m)
- APM · Car Park · nearest rebuilt stop Qubaa (2633 m)
- APM · TB1 · nearest rebuilt stop Omar Ebn Elkhatab (1684 m)
- APM · TB2 & TB3 · nearest rebuilt stop Qubaa (2858 m)

Shipped station positions over 1 m from the closest rebuilt station of the same name, rounded — Adly Mansour (8 m), El-Obour (8 m), Future (7 m), El-Shorouk (8 m).

### cho

- 10 · Jiangbeijichangt3hangzhanlou · nearest rebuilt stop Terminal 3 of Jiangbei Airport (0 m)

Station labels new to the map — Chongguanglijiao, Fuhuidadao, Guotanglu, Jinfulu, Jingkou, Liangjiang Movie City, Lixuelu, Longgangdadao, Shuanglonghu, Southwest University of Political Science and Law, Terminal 3 of Jiangbei Airport, Tianbao.

Shipped station positions over 1 m from the closest rebuilt station of the same name, rounded — Jujin Avenue (9 m), Children's Park (26 m), Dongyue Park (11 m), Xiushuiwan (9 m), Xiuhu Park (8 m), Qiancengyan (10 m), Jingshan Road (8 m), Kechuang Town (8 m), Subway Line 1 (12 m), Lianhuahu (8 m), Shuangyu (6 m), Chengyu Railway Station (12 m), Shapo (10 m), Gaoguanyin (12 m), Liujiazui (7 m), Tongjiayuanzi (7 m), Jinyu (70 m), Chongqing West Railway Station (7 m), Niujiaotuo (5 m).

### hag

- 3 · Gudangxincun · nearest rebuilt stop Gudun Road (560 m)
- 6 · Tanhuaan Road · nearest rebuilt stop Tanhua'an Road (0 m)
- 3 · Taohuahugongyuan · nearest rebuilt stop Taohuahu Park (0 m)

Station labels new to the map — Gangbeilu, Gudang Xincun, Kangtailu, Kangxinlu, Quanzhang, Tangqi, Tanhua'an Road, Taohuahu Park, Xingshenglu, Xingyuanlu.

Shipped station positions over 1 m from the closest rebuilt station of the same name, rounded — Xiaoshanguojijichang (43 m), Xiaoshanguojijichang (31 m).

### qin

- 11 · International Horticultural Expo Garden · nearest rebuilt stop International Horticultural Expo Park (0 m)

Station labels new to the map — International Horticultural Expo Park.

Shipped station positions over 1 m from the closest rebuilt station of the same name, rounded — Qingdao North Railway Station (40 m), Canganlu (7 m), Shuiqinggou (7 m), Zhongxinyiyuan (17 m), Shengliqiao (6 m), Anshunlu (9 m), Dajian (6 m), Hongdaohuochezhan (6 m), Jiankangzhongxin (12 m), Jianshenzhongxin (68 m), Guantao (13 m), Dayang (9 m), Xiaodong (1 m), Xiaodongjichang (50 m), Haipo Bridge (Hiser Hospital) (6 m), Xiwujiacun (22 m), Cuobuling (4 m), Fuliao Flyover (6 m), Hongshanpo (Qingdao Women and Children's Hospital) (11 m), Jingsong 3rd Road (11 m), Buxi (11 m), Dabudong (11 m), Liaoyang East Road (12 m), Dongjiaxiazhuang (11 m), Xiong'an Road (11 m), Zhangcun (11 m), Pengjiazhuang (12 m), Nanzhaike (11 m), Xiaolaoshan (11 m), Shazikou (12 m), Duanjiabu (12 m), Dengying (11 m), Dahedong (11 m), Hall of the People (11 m), Xinhaoshan (11 m), Guanxiangshan (12 m), Taishan Road (12 m), Changle Road (12 m), Haipohe Park (11 m), Licun (8 m), Zaoshan Road (10 m), Liaoyang East Road (2 m), Miaoling Road (4 m), Shilaoren Beach (7 m), Hai'an Rd (3 m), Qingjiang Road (6 m), Chengyang Wholesale Market (68 m), Minsheng Park (19 m), Mingyang Road (7 m), Qingdao Agricultural University (6 m), Changcheng Road (6 m), Chuncheng Road (6 m), Guocheng Road (7 m), Jingcheng Road (6 m), Baiyunshan Park (7 m), Xiancheng Road (6 m), Qianwangtuan Community (7 m), Qingte Xiaozhen (8 m), Chengyang Wholesale Market (69 m), Qingdao Agricultural University (8 m), Changcheng Road (8 m), Jingcheng Road (8 m).

### shy


Shipped station positions over 1 m from the closest rebuilt station of the same name, rounded — Xingzhengfuwuzhongxin (5 m), Hunnantushuguan (13 m), Lujunzongyuan (13 m), Hunnanshiyanxuexiao (11 m), Mokexinlicheng (15 m), Jianzhudaxue (6 m), Jianzhudaxue (6 m), Changqingnanjie (8 m), Xuantujunyizhigongyuan (6 m).

### sin

- Skytrain · A (Airside) · nearest rebuilt stop Changi Airport (515 m)
- Skytrain · A (Airside) · nearest rebuilt stop Changi Airport (517 m)
- Skytrain · A South (Airside) · nearest rebuilt stop Changi Airport (965 m)
- Skytrain · B · nearest rebuilt stop Changi Airport (188 m)
- Skytrain · B · nearest rebuilt stop Changi Airport (177 m)
- Skytrain · C · nearest rebuilt stop Changi Airport (519 m)
- Skytrain · D · nearest rebuilt stop Changi Airport (524 m)
- Skytrain · E · nearest rebuilt stop Changi Airport (178 m)
- Skytrain · E · nearest rebuilt stop Changi Airport (167 m)
- Skytrain · F (Airside) · nearest rebuilt stop Changi Airport (443 m)
- SKLRT · Sengkang - East Loop Anticlockwise · nearest rebuilt stop Sengkang - East Loop Clockwise (8 m)
- SKLRT · Sengkang - West Loop Anticlockwise · nearest rebuilt stop Sengkang - West Loop Clockwise (9 m)
- SKLRT · Sengkang - West Loop Anticlockwise · nearest rebuilt stop Sengkang - West Loop Clockwise (7 m)

Shipped station positions over 1 m from the closest rebuilt station of the same name, rounded — Cheng Lim (11 m), Farmway (11 m), Kupang (12 m), Thanggam (10 m), Fernvale (11 m), Layar (11 m), Tongkang (10 m), Renjong (11 m), Ranggung (10 m), Kangkar (11 m), Bakau (12 m), Rumbia (10 m), Compassvale (10 m).

### tia

- 8 · Haihe Educational Park · nearest rebuilt stop Haihejiaoyuyuanqu (135 m)

Station labels new to the map — Changtaihedong, Chengdudao, Fujianglu, Haihejiaoyuyuanqu, Lanpinglu, Leshandao, Lüshuigongyuan, Machangdao, Meijiangdaodong, Nanfenglu, Nanniwanlu, Renmingongyuan, Tuanbojiankangcheng, Tuanboyixueyuan, Xiangjiangdao, Yishanlu, Zhongbei.

Shipped station positions over 1 m from the closest rebuilt station of the same name, rounded — Minhangdaxue (1 m), Lushui Avenue (3 m), Shuangjiang (50 m), Jinghedao (5 m), Jinglidao Station (4 m), Tianjindaxuebeiyangyuanxiaoqu (3 m), Nankaidaxuejinnanxiaoqu (1 m), Heihuinanlu (198 m), Xianshuiguxi (3 m), Nanzhuqiao (91 m), Chunhailu (6 m), Jingwu (5 m), Jinghuadongdao (6 m), Lishuidao (7 m), Tianjindaxueliulitai (43 m), Xikanglu (46 m), Jinwan­'guangchang (1 m), Yuanyang­guoji­zhongxin (65 m), Shuangqiaohe (12 m), Xianshuigubei (7 m), Donggulu (14 m), Xiawafang (12 m), Anshanxidao (11 m), Jinghuadongdao (2 m).

### lon


Station labels new to the map — Faygate, Heron Quays, Kempton Park.

### par


Station labels new to the map — Aéroport CDG 1, Aéroport d’Orly, Chevilly-Larue, Thiais - Orly.
