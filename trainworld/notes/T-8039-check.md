### Rows to change (9)

All 9 rows below are currently marked `?` in [T-8039-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md):

1. **`cmr`** ([T-8039-plan.md:24](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L24)): `Barpeta, Assam ?` → **`Barpeta`**
   - [cmr.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/cmr.places.json#L1) has `Barpeta` (city, 100,000), `Barpeta Road`, `Pathsala`, `Howly`. Nobody says "Barpeta, Assam"; once `mdx` becomes `Goalpara`, plain `Barpeta` is unique worldwide. As [T-8039-plan.md:164-169](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L164-L169) notes, `, Assam` only exists to work around text-based achievement lookup.
2. **`gap`** ([T-8039-plan.md:138](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L138)): `Dhubri, Assam ?` → **`Dhubri`**
   - [gap.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/gap.places.json#L1) has `Dhubri` (city, 63,388), `Lakhipur`. Same issue as `cmr`: once `kcu` becomes `Bilasipara`, plain `Dhubri` is unique worldwide and needs no state qualifier.
3. **`ksh`** ([T-8039-plan.md:28](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L28)): `Chandrakona ?` → **`Ghatal`**
   - [ksh.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/ksh.places.json#L1) contains `Ghatal` (mis-tagged as village, 0 pop) alongside `Chandrakona` (town, 5,000). Ghatal is the subdivision HQ and main town (~55,000 vs Chandrakona ~23,600).
4. **`dig`** ([T-8039-plan.md:30](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L30)): `Asika ?` → **`Aska`**
   - [dig.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/dig.places.json#L1) has `Asika` (21,428, alias `["Aska"]`, plus `College chhaka Aska`). Right town, but **Aska** is the everyday English spelling used in Odisha (Aska Lok Sabha constituency, Aska Road, etc.); keep `Asika` as an alias.
5. **`dhw`** ([T-8039-plan.md:31](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L31)): `Bagodar ?` → **keep `Dhanwar`** (no rename)
   - [dhw.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/dhw.places.json#L1) lists `Bagodar` at 158,100, which is a CD block population rather than a town (~10k). `Dhanwar` (`Raj Dhanwar`, 8,777) is already a real town/subdivision HQ at the zone centre, so renaming to Bagodar is not an improvement.
6. **`krk`** ([T-8039-plan.md:41](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L41)): `Piro ?` → **`Arwal`**
   - [krk.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/krk.places.json#L1) has `Arwal`, `Nasriganj`, and `Piro` all at 5,000. `Arwal` is a district headquarters (~51,000), larger and more widely known than Piro (~33,700).
7. **`hsg`** ([T-8039-plan.md:83](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L83)): `Mohan ?` → **`Bangarmau`**
   - [hsg.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/hsg.places.json#L1) has `Bangarmau` (town, 5,000), `Bilhaur` (5,000), `Safipur` (5,000), `Mohan` (town, 0). Bangarmau (~44,200 municipality) is by far the largest town in the pack (Mohan is ~15,000).
8. **`ced`** ([T-8039-plan.md:124](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L124)): `Deogarh ?` → **`Deogarh, Odisha`** (or official Odia transliteration `Debagarh`)
   - [ced.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/ced.places.json#L1) has `Deogarh` (alias `["Debagarh"]`). Plain `Deogarh` collides in practice with Jharkhand's **`Deoghar`** (`deo` in [registry.json:18675](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/registry.json#L18675), which even carries `"Deogarh"` as an alias in [zone-aliases.json:535](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/zone-aliases.json#L535)). `Deogarh, Odisha` matches the game's `Aurangabad, Bihar` / `Udaipur, Tripura` pattern.
9. **`nng`** ([T-8039-plan.md:133](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8039-plan.md#L133)): `Chhata ?` → **`Kosi Kalan`**
   - [nng.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/nng.places.json#L1) contains `Kosi Kalan` (village, 0), `Chhata` (village, 5,000), `Barsana`, `Nandgaon`. Kosi Kalan (~60,000 municipality & major highway/rail town) is more than 2.5× larger than Chhata (~23,000).

*(All 56 non-`?` rows are reasonable everyday names matching their packs and the game's official-renaming conventions, e.g. `Narmadapuram`, `Bagalkot`, `Tarn Taran`, `Sirohi`, `Dharamshala`, `Kargil`.)*

---

### Verdicts on the remaining 60 `?` rows (all Accept as proposed — drop `?`)

- **L21 `bib` → `Bakhri`**: Accept — only real town in [bib.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/bib.places.json#L1) (`Sonma` 20k is a village; `Rusera`/Rosera is also present at 0 pop as a viable alternative).
- **L26 `kda` → `Kalpi`**: Accept — largest town (~51k) and at the zone centre ([kda.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/kda.places.json#L1)).
- **L27 `gos` → `Bachhrawan`**: Accept — largest recorded town (15,000) in [gos.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/gos.places.json#L1) (`Amethi` there is Lucknow's Amethi town, not the district).
- **L34 `sgi` → `Amethi`**: Accept — familiar district name covering Amethi/Gauriganj ([sgi.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/sgi.places.json#L1)).
- **L35 `mch` → `Perambalur`**: Accept — district HQ and largest town in [mch.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/mch.places.json#L1).
- **L36 `sdh` → `Mahmudabad`**: Accept — 41,911, clearly largest town in [sdh.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/sdh.places.json#L1).
- **L37 `dhi` → `Dungarpur`**: Accept — district HQ (47,700), ~3× Salumbar ([dhi.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/dhi.places.json#L1)).
- **L39 `cpu` → `Yadgir`**: Accept — district HQ (60,000), usual English spelling ([cpu.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/cpu.places.json#L1)).
- **L42 `amp` → `Sultanganj`**: Accept — clear largest town (41,800) in [amp.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/amp.places.json#L1).
- **L43 `nip` → `Sinnar`**: Accept — tied at 65,300 with Kopargaon; fits the Nashik side ([nip.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/nip.places.json#L1)).
- **L44 `rap` → `Nayagarh`**: Accept — district HQ; higher figures in [rap.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/rap.places.json#L1) look like block counts.
- **L45 `bhg` → `Egra`**: Accept — subdivision HQ (~30k) and only town with pop in [bhg.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/bhg.places.json#L1).
- **L47 `srh` → `Kaushambi`**: Accept — familiar district name covering Manjhanpur/Sirathu/Bharwari ([srh.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/srh.places.json#L1)).
- **L48 `bij` → `Bansgaon`**: Accept — tehsil HQ & Lok Sabha seat, top entry in sparse [bij.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/bij.places.json#L1).
- **L49 `bhm` → `Gadchiroli`**: Accept — district HQ (54,100), clearly larger than Brahmapuri (36,025) ([bhm.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/bhm.places.json#L1)).
- **L50 `kcu` → `Bilasipara`**: Accept — subdivision HQ (~37k), main town inside `kcu` once Dhubri moves to `gap` ([kcu.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/kcu.places.json#L1)).
- **L51 `nrs` → `Rajgarh`**: Accept — district HQ covering Narsinghgarh/Biaora/Rajgarh ([nrs.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/nrs.places.json#L1)).
- **L54 `prb` → `Naugachia`**: Accept — subdivision HQ & major rail junction (~49k) ([prb.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/prb.places.json#L1)).
- **L55 `mhi` → `Nanpara`**: Accept — tehsil HQ (~48k), largest town in [mhi.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/mhi.places.json#L1).
- **L57 `mdr` → `Poonch`**: Accept — district HQ at zone centre (Mendhar is in Poonch district; Rajouri is 49 km away) ([mdr.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/mdr.places.json#L1)).
- **L58 `abh` → `Rajim`**: Accept — central; Kanker (30,000) is 86 km south at the edge ([abh.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/abh.places.json#L1)).
- **L59 `sob` → `Sirsi`**: Accept — largest town (62,882) and central vs coastal Karwar ([sob.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/sob.places.json#L1)).
- **L62 `hdg` → `Umarkhed`**: Accept — largest town (47,400) right beside Hadgaon ([hdg.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/hdg.places.json#L1)).
- **L64 `skr` → `Lalsot`**: Accept — largest town (34,300) in [skr.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/skr.places.json#L1).
- **L67 `knn` → `Harda`**: Accept — district HQ (~74k), clear main town ([knn.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/knn.places.json#L1)).
- **L68 `spu` → `Mandla`**: Accept — district HQ (~49k), avoids generic `Shahpura` ([spu.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/spu.places.json#L1)).
- **L69 `hri` → `Karanjia`**: Accept — subdivision HQ (~23k), closer to origin than Rairangpur ([hri.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/hri.places.json#L1)).
- **L70 `dhd` → `Bemetara`**: Accept — district HQ (~28k), central ([dhd.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/dhd.places.json#L1)).
- **L72 `nid` → `Ramnagar`**: Accept — 12,416, only non-clashing town in [nid.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/nid.places.json#L1).
- **L75 `khn` → `Barhni`**: Accept — only tagged town in [khn.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/khn.places.json#L1), rail/border town.
- **L78 `psg` → `Shahabad`**: Accept — Hardoi's Shahabad is ~80k people and the only recorded town in [psg.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/psg.places.json#L1).
- **L81 `ghr` → `Anupgarh`**: Accept — largest town (30,900) in [ghr.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/ghr.places.json#L1).
- **L82 `nrp` → `Birpur`**: Accept — subdivision HQ and only tagged town in [nrp.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/nrp.places.json#L1).
- **L86 `kaw` → `Barsoi`**: Accept — subdivision HQ & major rail junction ([kaw.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/kaw.places.json#L1)).
- **L87 `sru` → `Semariya`**: Accept — only tagged town at origin, avoids confusion with Sirmaur, HP ([sru.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/sru.places.json#L1)).
- **L88 `mst` → `Janjgir`**: Accept — district HQ of Janjgir–Champa ([mst.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/mst.places.json#L1)).
- **L89 `pnr` → `Kawardha`**: Accept — district HQ (~46k), larger than Mungeli (~31k) ([pnr.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/pnr.places.json#L1)).
- **L90 `kpt` → `Chauri Chaura`**: Accept — only tagged town in [kpt.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/kpt.places.json#L1) and nationally recognisable.
- **L91 `bbe` → `Phulpur, Uttar Pradesh`**: Accept — replaces confusing block name `Bihar`, and `, Uttar Pradesh` is genuinely needed because Bangladesh already has a `Phulpur` zone ([registry.json:32887](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/registry.json#L32887)).
- **L94 `ghx` → `Daudnagar`**: Accept — subdivision HQ (~52k), much larger than Obra (14,800) ([ghx.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/ghx.places.json#L1)).
- **L99 `ptk` → `Ghatshila`**: Accept — subdivision HQ (~40k), main town in [ptk.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/ptk.places.json#L1).
- **L101 `ktx` → `Belonia`**: Accept — South Tripura district HQ (~20k), central ([ktx.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/ktx.places.json#L1)).
- **L102 `bdr` → `Nimbahera`**: Accept — 62,000, >3× any other town in [bdr.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/bdr.places.json#L1).
- **L105 `khe` → `Narnaul`**: Accept — district HQ, clearly largest town in [khe.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/khe.places.json#L1).
- **L106 `mka` → `Utraula`**: Accept — ~32k municipality & tehsil HQ, only tagged town in [mka.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/mka.places.json#L1).
- **L107 `nka` → `Bethuadahari`**: Accept — familiar rail town at the origin ([nka.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/nka.places.json#L1)).
- **L108 `sbg` → `Tamkuhi Raj`**: Accept — tehsil HQ and only tagged town in [sbg.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/sbg.places.json#L1).
- **L111 `kmr` → `Nadbai`**: Accept — largest town (26,400) in [kmr.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/kmr.places.json#L1).
- **L112 `sda` → `Chohtan`**: Accept — 12,500, 2× next largest in [sda.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/sda.places.json#L1).
- **L113 `hta` → `Anandapur`**: Accept — subdivision HQ (~40k), usual Odisha English spelling ([hta.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/hta.places.json#L1)).
- **L115 `mtw` → `Mehdawal`**: Accept — ~28k tehsil HQ, only tagged town in [mtw.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/mtw.places.json#L1).
- **L117 `dgg` → `Baduria`**: Accept — ~52.5k municipality, only tagged town in [dgg.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/dgg.places.json#L1).
- **L123 `ita` → `Chanchal`**: Accept — subdivision HQ in [ita.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/ita.places.json#L1).
- **L127 `bom` → `Nabarangpur`**: Accept — district HQ, usual English spelling ([bom.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/bom.places.json#L1)).
- **L128 `dhh` → `Pandua`**: Accept — largest recorded rail town (10,000) in [dhh.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/dhh.places.json#L1).
- **L137 `mjg` → `Aonla`**: Accept — ~55k municipality, tehsil HQ & Lok Sabha seat ([mjg.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/mjg.places.json#L1)).
- **L139 `rni` → `Bhagwangola`**: Accept — only tagged town (10,000) in [rni.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/rni.places.json#L1).
- **L140 `mva` → `Lonavala`**: Accept — 57,700, nationally famous town/rail junction ([mva.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/mva.places.json#L1)).
- **L141 `dlo` → `Sahnewal`**: Accept — ~21k NH-44/rail town at origin; Raikot is 43 km away ([dlo.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/dlo.places.json#L1)).
- **L143 `kdk` → `Puthukkad`**: Accept — only tagged town, at origin ([kdk.places.json:1](file:///C:/Users/anita/projects/maps/trainworld/data/packs/kdk.places.json#L1)).

---

### Cross-country clashes

- **Existing cross-country zone clash (already handled):** **`Phulpur`** exists as a Bangladesh zone in [registry.json:32887](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/registry.json#L32887) (and `:132875`). The plan already avoids this by naming `bbe` **`Phulpur, Uttar Pradesh`**.
- **Alias / regional overlap (no current display-name clash):**
  - **`Chandpur`** (`jli`, UP): Chandpur is a major district/city in Bangladesh, currently an alias of `com` (Cumilla) in [zone-aliases.json:2442](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/zone-aliases.json#L2442), not a standalone zone name—so there is no display clash today, though South Asian players searching "Chandpur" will see both India and Bangladesh matches.
  - **`Mansa`** (`bdl`, Punjab) and **`Kandi`** (`krr`, WB) have no clash in the current registry, though Zambia (Mansa) and Benin (Kandi) would clash if those countries are added later.
  - *(Within India, **`Deogarh`** vs Jharkhand's **`Deoghar`** is caught in item 8 above.)*

VERDICT: FIX 9
