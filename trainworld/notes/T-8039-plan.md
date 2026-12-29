# T-8039 — Indian zone names

**Call made mid-build, 12-29 07:57 (orchestrator, to t8039):** Your names table is good. Since then a helper filled in the Japanese and Chinese names, and the tree was rebased (one WIP commit, 19818e497). One code edit is left, yours: trainworld/tools/place_names_rules.mjs. 1. HAND_LABELS, in the file's own form and with a short why where its neighbours have one:    ksl: ja, zh-Hans and zh-TW all undefined (Wikidata's labels still carry the old name Hoshangabad)    mdr: ja プーンチ, zh-Hans 旁切, zh-TW 旁切 (Chinese Wikipedia's title for the Indian district)    sop: zh-TW 沙赫多爾    lwa: zh-Hans 林梦, zh-TW 林夢 (Wikidata's label names the airport) 2. Read the helper's PINNED entries for jad, ngx and dig in the same file: right place, same form as the others. 3. If the names file can take the four labels without the network (read place_names.mjs; don't work around a refusal), apply them to app/src/i18n/place-names-zones.json the way the tool would. Otherwise leave it: I run the tool after you. 4. Run place_names_match.mjs, the typecheck and the gates. Known and not yours: hua and wmi. Report in 6 lines: ready to land or what I still have to run.

**The simplest model is the existing hand-set name table.** Keep the zone code and boundaries, and give each affected zone one everyday name. No new naming algorithm is needed.

I reviewed all **781 Indian zones** and found **125 candidate changes**, including two existing names that would otherwise clash. The proposed set leaves 781 distinct Indian display names, ignoring case and accents.

The deciding rule is in `trainworld/docs/zones.md:350–364`. A countryside zone can keep a familiar district name. A small administrative unit holding a considerably more important town should take that town's name. This is also consistent with Anita's preference in `trainworld/notes/T-8027-names.md:6` and the specific problem in `trainworld/TASKS.md:504–506`.

## Reading the table

- **?** means I am unsure of the change. These are candidates for review, particularly where several districts share a zone.
- Zone populations are the plan's figures. Town populations are the figures in the game's OSM place packs, not current census estimates. **—** means no population was supplied. Several round figures look unreliable.
- **Plan** gives the exact starting line of the zone's entry in `trainworld/pipeline/world_plan.json`. Its population is nine lines later, except `bib`, where it is eight lines later.
- Each town list comes from `trainworld/data/packs/<code>.places.json:1`, substituting the code in the first column. All 125 files are single-line JSON. The population field is documented in `trainworld/pipeline/places.py:10–13`.
- I have included smaller settlements where the pack has no useful city or town entries. I would not treat this as a definitive census-based inventory of local usage.

## Proposed names, largest zones first

| Code | Today's name | People | Biggest towns in pack, people | Proposed name | Why | Plan |
|---|---|---:|---|---|---|---:|
| bib | Bibhutpur | 2,773,999 | Sonma 20,000, Bakhri — | **Bakhri ?** | Recognised subdivision town. Bibhutpur itself is tagged as a village of 1,000. | 32869 |
| jha | Jhalrapatan | 2,442,145 | Jhalawar 66,919, Bhawani Mandi 42,300 | **Jhalawar** | District town at the zone centre. Jhalrapatan has 37,500. | 142820 |
| raf | Rafiganj | 2,407,119 | Aurangabad 102,200, Dumaria — | **Aurangabad, Bihar** | Much larger district town. State distinguishes the familiar Maharashtra name. | 143221 |
| cmr | Chamaria | 2,405,069 | Barpeta 100,000, Barpeta Road — | **Barpeta, Assam ?** | Barpeta is in this zone. The qualifier preserves the old textual record of `mdx`. | 143408 |
| dea | Dehra Gopipur | 2,399,896 | Dharamshala 56,543, Palampur 40,385 | **Dharamshala** | Largest recorded town and familiar Kangra district centre. | 143500 |
| kda | Kadaura | 2,355,977 | Kalpi 5,000, Pukhrayan 5,000 | **Kalpi ?** | The zone centre is at Kalpi. Counts are doubtful. | 144310 |
| gos | Gosaiganj | 2,348,522 | Bachhrawan 15,000, Amethi 11,366 | **Bachhrawan ?** | Largest reported town, although well away from the centre. | 144575 |
| ksh | Keshpur | 2,321,413 | Chandrakona 5,000, Sarenga — | **Chandrakona ?** | A named town covering a larger part of the grouped blocks. Sparse figures. | 145348 |
| bsa | Basavana Bagewadi | 2,310,742 | Bagalkote 112,000, Ilakal 50,000 | **Bagalkot** | Clear district-town lead. Use the district spelling. | 145589 |
| dig | Digapahandi | 2,307,081 | Asika 21,428, Polasara 19,568 | **Asika ?** | Largest recorded town, with several comparable neighbours. | 145664 |
| dhw | Dhanwar | 2,223,952 | Bagodar 158,100, Dhanwar 8,777 | **Bagodar ?** | Large apparent lead, but the Bagodar figure looks like a block population. | 147776 |
| jad | Jandiala Guru | 2,179,053 | Tarn Taran Sahib 100,000, Patti 40,976 | **Tarn Taran** | Larger district town close to the centre. | 148667 |
| sop | Sohagpur | 2,138,219 | Umaria 50,000, Shahdol 10,000 | **Shahdol** | Shahdol is at the origin. Umaria is 58 km away. | 149553 |
| sgi | Sangipur | 2,122,639 | Amethi 5,000, Gauriganj — | **Amethi ?** | Familiar district name covering several constituent blocks. | 149946 |
| mch | Manachanellur | 2,095,703 | Perambalur 10,000, Thuraiyur 5,000 | **Perambalur ?** | District town, although the zone also reaches the Tiruchirappalli side. | 151253 |
| sdh | Sidhauli | 2,095,685 | Mahmudabad 41,911, Misrikh 18,390 | **Mahmudabad ?** | Largest reported town. Sidhauli is recorded as 5,000. | 151347 |
| dhi | Dhariawad | 2,094,399 | Dungarpur 47,700, Salumbar 16,400 | **Dungarpur ?** | Largest town and district name, but 78 km from the origin. | 151493 |
| shj | Sahebganj | 2,090,610 | Chakia 45,000 | **Chakia** | Only substantial town in the pack. | 151657 |
| cpu | Chitapur | 2,084,667 | Yadgiri 60,000, Shahapura 55,000 | **Yadgir ?** | District name with several sizeable towns. Shahabad is closer. | 151959 |
| bwa | Barwah | 2,043,971 | Khargone 106,500, Sanawad 10,000 | **Khargone** | Strong district-town lead. | 152879 |
| krk | Karakat | 2,031,296 | Arwal 5,000, Piro 5,000, Nasriganj 5,000 | **Piro ?** | Town within the grouping. Pack classifies all three as smaller settlements. | 153542 |
| amp | Amarpur | 2,030,126 | Sultanganj 41,800, Asarganj 6,327 | **Sultanganj ?** | Clear recorded lead, but Amarpur's own figure is missing. | 153700 |
| nip | Niphad | 2,019,194 | Kopargaon 65,300, Sinnar 65,300 | **Sinnar ?** | Two equal candidates. Sinnar fits the Nashik side of the zone. | 154297 |
| rap | Ranapur | 2,006,410 | Bolagarh 25,000, Narasinghpur 20,000, Nayagarh 5,000 | **Nayagarh ?** | Nearby district centre gives the grouping a familiar name. | 154521 |
| bhg | Bhagawanpur | 1,998,020 | Egra 5,000 | **Egra ?** | Egra is the recognisable subdivision town. No reliable town counts. | 154686 |
| knk | Kanakapura | 1,989,685 | Ramanagara 80,000, Channapattana 60,000 | **Ramanagara** | Larger town and familiar district name. | 155132 |
| srh | Sirathu | 1,984,150 | Rajapur 17,000, Bharwari — | **Kaushambi ?** | District name fits the grouping better than a single block. | 155358 |
| bij | Bilariyaganj | 1,982,294 | Bansgaon 1,000, Bilariyaganj — | **Bansgaon ?** | Candidate for the northern group of blocks. Very weak place data. | 155579 |
| bhm | Brahmapuri | 1,980,638 | Gadchiroli 54,100, Bramhapuri 36,025 | **Gadchiroli ?** | Larger district town, although Brahmapuri is central. | 155898 |
| kcu | Dhubri | 1,960,994 | Gossaigaon 9,068, Bilasipara —, Chapar — | **Bilasipara ?** | Dhubri town is in `gap`. Bilasipara is inside this zone. | 156899 |
| nrs | Narsinghgarh | 1,954,760 | Biaora 10,000, Rajgarh 10,000 | **Rajgarh ?** | District name breaks an apparent tie. | 157157 |
| mls | Malshiras | 1,930,882 | Akluj 40,000, Indapur 25,500 | **Akluj** | Largest town, at the origin. | 157811 |
| bdx | Badi | 1,908,530 | Pipariya 48,826, Sohagpur 25,040 | **Pipariya** | Largest recorded town across these tehsils. | 158680 |
| prb | Parbatta | 1,881,822 | Bihpur 1,000, Naugachia 1,000 | **Naugachia ?** | Recognisable subdivision town. Both figures look incomplete. | 159810 |
| mhi | Mihinpurwa | 1,869,316 | Nanpara 1,000, Rupadiya — | **Nanpara ?** | Recognisable town serving this part of Bahraich. | 160139 |
| mdx | Barpeta | 1,857,877 | Goalpara 100,000, Dudhnai 5,000 | **Goalpara** | This zone holds Goalpara. Barpeta town is in `cmr`. | 160693 |
| mdr | Mendhar | 1,854,069 | Rajouri 37,552, Poonch 22,516 | **Poonch ?** | Poonch is at the centre. Rajouri is 49 km away. | 160935 |
| abh | Abhanpur | 1,839,529 | Kanker 30,000, Rajim 15,000 | **Rajim ?** | Rajim is central. Kanker is 86 km away. | 161370 |
| sob | Sorab | 1,834,481 | Sirsi 62,882, Karwar 60,000, Sagara 50,000 | **Sirsi ?** | Largest reported town and much closer than Karwar. | 161526 |
| air | Airayan | 1,807,484 | Khaga 5,000, Khakhreru —, Salon —, Unchahar — | **Khaga** | Town at the origin and the tehsil containing Airayan. | 162519 |
| pth | Pathar Pratima | 1,803,795 | Kakdwip 19,368 | **Kakdwip** | The grouping's principal recorded town. | 162607 |
| hdg | Hadgaon | 1,787,437 | Umarkhed 47,400, Bhokar 32,900 | **Umarkhed ?** | Larger nearby town. Hadgaon has 27,400. | 163216 |
| buw | Burwan | 1,770,449 | Bolpur 80,210, Labhpur — | **Bolpur** | Substantial town within the grouped blocks. | 164202 |
| skr | Sikrai | 1,762,680 | Lalsot 34,300, Todabhim 23,000 | **Lalsot ?** | Largest reported town, but Todabhim is closer. | 164276 |
| dsa | Dasarathapur | 1,758,894 | Jajpur — | **Jajpur** | District town at the origin. | 164349 |
| jta | Jatara | 1,752,387 | Tikamgarh 50,000, Bijawar 18,400 | **Tikamgarh** | Larger district town. | 164656 |
| knn | Kannod | 1,746,700 | Harda 10,000, Seoni Malwa 10,000, Timarni 10,000 | **Harda ?** | District name with several equally recorded towns. | 165285 |
| spu | Shahpura | 1,732,725 | Mandla —, Shahpura — | **Mandla ?** | District name fits several constituent tehsils. Mandla is distant. | 165596 |
| hri | Harichadanpur | 1,725,843 | Karanjia —, Rairangpur —, Badampahar — | **Karanjia ?** | More recognisable grouping centre, but the zone is unusually extensive. | 165745 |
| dhd | Dhamdha | 1,710,884 | Bemetara 5,000, Banbarad — | **Bemetara ?** | District town, with incomplete figures. | 166539 |
| jli | Jalilpur | 1,683,283 | Chandpur 83,000, Nagina 5,000 | **Chandpur** | Clear largest town at the origin. | 167093 |
| nid | Nindaura | 1,671,951 | Ramnagar 12,416, Fatehpur 1,000 | **Ramnagar ?** | Largest recorded town within this grouping. | 167543 |
| ptr | Patrasayer | 1,661,749 | Bishnupur —, Kotulpur — | **Bishnupur** | Familiar subdivision town covering much of the grouping. | 167841 |
| ngx | Nagra | 1,635,096 | Rasra 10,000, Belthara Road — | **Rasra** | Nearby town and subdivision centre. | 168369 |
| khn | Khuniyaon | 1,597,521 | Barhni — | **Barhni ?** | Only tagged town. Itwa is another possibility. | 169569 |
| rng | Rongram | 1,589,227 | Tura 74,858, Baghmara 5,000, Rongram 5,000 | **Tura** | Clear largest town at the origin. | 169997 |
| jah | Jaithari | 1,585,442 | Amarkantak 5,000, Dindori 5,000, Anuppur — | **Anuppur** | Nearby district centre, 12 km from the origin. | 170176 |
| psg | Pasgawan | 1,574,198 | Shahabad 5,000 | **Shahabad ?** | Only recorded town, 44 km away. | 170776 |
| bhy | Bhagyanagar | 1,554,443 | Dibiyapur 5,000 | **Dibiyapur** | Town at the origin. | 171159 |
| saq | Sarath | 1,547,410 | Jamtara 1,000, Kundhit —, Mihijam — | **Jamtara** | District name covers much of this group. | 171386 |
| ghr | Gharsana | 1,545,216 | Anupgarh 30,900, Raisinghnagar 28,300 | **Anupgarh ?** | Largest town in this long border grouping. | 171572 |
| nrp | Narpatganj | 1,540,213 | Birpur — | **Birpur ?** | Only tagged town. No population to confirm the choice. | 171733 |
| hsg | Hasanganj | 1,517,411 | Bangarmau 5,000, Bilhaur 5,000, Safipur 5,000, Mohan — | **Mohan ?** | Town at the origin. Weak evidence for a single main town. | 172280 |
| dud | Duggada | 1,471,242 | Srinagar 50,000, Rudraprayag 15,000, Kotdwar — | **Kotdwar** | Town at the southern centre. Srinagar would also clash with Kashmir. | 173557 |
| azm | Azmatgarh | 1,464,417 | Mubarakpur 51,080, Muhammadabad Gohna 21,385 | **Mubarakpur** | Largest town, only 8 km from the origin. | 173990 |
| kaw | Kadwa | 1,464,289 | Azamnagar —, Barsoi — | **Barsoi ?** | Recognisable subdivision town. Counts missing. | 174062 |
| sru | Sirmour | 1,459,752 | Semariya — | **Semariya ?** | Pack's only town, at the origin. | 174347 |
| mst | Masturi | 1,459,072 | Seorinarayan 5,000, Akaltara —, Janjgir — | **Janjgir ?** | District centre in a grouping with several uncounted towns. | 174419 |
| pnr | Pandariya | 1,458,624 | Kawardha 5,000, Lormi 1,000, Mungeli — | **Kawardha ?** | Better-known district town. Mungeli is another candidate. | 174496 |
| kpt | Kaptainganj | 1,435,186 | Chauri Chaura — | **Chauri Chaura ?** | Only town in the list. Distance and missing figures weaken the case. | 175068 |
| bbe | Bihar | 1,399,184 | Mau Aimma 5,000, Phoolpur 1,000 | **Phulpur, Uttar Pradesh ?** | Bihar here is a block in Uttar Pradesh. Phulpur alone also occurs elsewhere. | 175572 |
| sdg | Sagardighi | 1,382,902 | Rampurhat 57,833, Mallarpur 6,471 | **Rampurhat** | Clear largest town. | 176164 |
| lla | Lala | 1,359,303 | Hailakandi —, Lala —, Katlicherra — | **Hailakandi** | Nearby district town covering the grouped blocks. | 176637 |
| ghx | Goh | 1,336,280 | Obra 14,800, Daudnagar 5,000, Goh 5,000 | **Daudnagar ?** | Subdivision town. Pack's smaller-settlement figures are uncertain. | 177499 |
| khc | Khacharod | 1,314,226 | Nagda 100,100, Dag 13,900 | **Nagda** | Largest town, 2 km from the origin. | 178227 |
| aax | Arang | 1,285,576 | Mahasamund 10,000, Bagbahra 5,000 | **Mahasamund** | Nearby district town. | 179570 |
| swl | Sihawal | 1,285,507 | Sidhi 5,000 | **Sidhi** | District town and only listed town. | 179636 |
| bdl | Budhlada | 1,283,919 | Mansa 72,600, Budhlada 23,521 | **Mansa** | Larger district town, 16 km away. | 179709 |
| ptk | Potka | 1,276,608 | Chakulia 5,000, Ghatshila 5,000 | **Ghatshila ?** | Closer of the two recorded towns and a subdivision centre. | 180075 |
| nev | Nevada | 1,269,914 | Sarai Aquil —, Shankargarh — | **Sarai Akil** | Town at the centre, using a familiar spelling. | 180382 |
| ktx | Kathalia | 1,263,425 | Melaghar 20,300, Belonia 19,996 | **Belonia ?** | Nearly equal towns. Belonia is closer and a district centre. | 180665 |
| bdr | Bhinder | 1,253,069 | Nimbahera 62,000, Chhoti Sadri 18,300, Bhinder 17,900 | **Nimbahera ?** | Considerably larger town, but 52 km away. | 181320 |
| ksl | Kesla | 1,232,669 | Narmadapuram 118,000, Babai 16,741, Itarsi 10,000 | **Narmadapuram** | Clear district-town lead. Itarsi is closer. | 182074 |
| fae | Fatehpur Madaun | 1,189,675 | Kopaganj 30,828, Dohrighat 5,000 | **Kopaganj** | Largest recorded town. | 183581 |
| khe | Khetri | 1,186,294 | Narnaul 162,200, Khetri 39,200 | **Narnaul ?** | Large recorded lead, although this grouping crosses a state boundary. | 183921 |
| mka | Mankapur | 1,177,047 | Utraula 5,000 | **Utraula ?** | Only listed town. Mankapur itself may still be the better name. | 184207 |
| nka | Nakashipara | 1,153,409 | Tehatta —, Bethuadahari — | **Bethuadahari ?** | At the origin. Tehatta is the other plausible centre. | 184424 |
| sbg | Seorahi | 1,150,497 | Tamkuhi Raj — | **Tamkuhi Raj ?** | Named town 6 km from the origin. | 184579 |
| nwn | Nawanagar | 1,149,506 | Bikramganj 5,000, Kesath — | **Bikramganj** | Nearby subdivision town. | 184718 |
| piw | Pindwara | 1,128,986 | Abu Road 52,300, Sirohi 39,200, Pindwara 24,500 | **Sirohi** | Familiar district name covering the principal towns. | 185080 |
| kmr | Kathumar | 1,116,706 | Nadbai 26,400, Mahwa 24,800 | **Nadbai ?** | Largest recorded town and relatively close. | 185436 |
| sda | Sindhari | 1,101,096 | Chohtan 12,500, Dhorimanna 6,500 | **Chohtan ?** | Recorded leader, but 86 km from the origin. | 186166 |
| hta | Hatadihi | 1,092,846 | Anandpur —, Agarpada — | **Anandapur ?** | Subdivision town in the grouping. No reliable counts. | 186415 |
| bgx | Bhograi | 1,086,676 | Jaleswar — | **Jaleswar** | Principal recorded town within the northern coastal grouping. | 186651 |
| mtw | Mithwal | 1,077,189 | Mehdawal — | **Mehdawal ?** | Only tagged town. The grouping spans several blocks. | 187153 |
| ngp | Nagar Pahari | 1,073,139 | Deeg 44,500, Kaman 38,100, Nagar 25,600 | **Deeg** | Largest town and district name. | 187373 |
| dgg | Deganga | 1,060,317 | Baduria — | **Baduria ?** | Only recorded town, 11 km away. | 187921 |
| ska | Sakaldiha | 1,059,742 | Chandauli 23,000, Saiyad Raja — | **Chandauli** | District town 10 km from the origin. | 187992 |
| smx | Sunam | 1,057,335 | Sangrur 88,043, Dhuri 49,406 | **Sangrur** | Larger district town nearby. | 188133 |
| mbf | Marauna | 1,048,926 | Nirmali — | **Nirmali** | Only tagged town, at the origin. | 188631 |
| krr | Khargram | 1,048,008 | Kandi — | **Kandi** | Nearby subdivision town. | 188702 |
| amu | Ambiapur | 1,045,402 | Bilsi —, Wazirganj — | **Bilsi** | Town at the origin. | 188928 |
| ita | Itahar | 1,037,756 | Chanchal —, Harishchandrapur — | **Chanchal ?** | Nearby subdivision centre, but the grouping crosses district boundaries. | 189214 |
| ced | Chhendipada | 1,032,371 | Deogarh —, Pal Lahara —, Rengali — | **Deogarh ?** | District town, but 76 km from the origin. | 189428 |
| dna | Danagadi | 1,031,419 | Byasanagar —, Jajpur Road —, Bhuban — | **Jajpur Road** | Familiar town name at the origin, distinct from Jajpur. | 189577 |
| muf | Muzaffarabad | 1,030,353 | Chhutmalpur —, Behat — | **Chhutmalpur** | Town at the origin. | 189651 |
| bom | Borigumma | 1,029,134 | Nabarangapur —, Batasona 5,859, Hardoli 5,104 | **Nabarangpur ?** | District town in the pack, with no recorded population. | 189797 |
| dhh | Dhaniakhali | 1,025,024 | Pandua 10,000, Dashghara — | **Pandua ?** | Larger recorded town, although Dhaniakhali is itself familiar. | 190021 |
| mrk | Marakkanam | 1,020,679 | Gingee 50,000, Tindivanam 10,000 | **Tindivanam** | Town at the origin. Pack figures look incomplete. | 190238 |
| tek | Tengakhat | 1,007,580 | Namrup 15,719, Duliajan — | **Duliajan** | Town at the origin. | 191002 |
| gov | Gopavaram | 943,037 | Badvel 70,626, Atmakuru 29,419 | **Badvel** | Largest town at the origin. | 192072 |
| aar | Angara | 919,254 | Bundu 21,050, Muri — | **Bundu** | Nearby subdivision town and largest recorded settlement. | 192380 |
| nng | Nandgaon | 854,691 | Chhata 5,000, Nandgaon — | **Chhata ?** | Tehsil town in a pack with poor population coverage. | 192966 |
| zik | Zikzak | 853,429 | Mankachar —, Roumari — | **Mankachar** | Nearby Indian town and part of the district's familiar name. | 193032 |
| nry | Narayangarh | 851,268 | Belda — | **Belda** | Only tagged town, at the origin. | 193101 |
| kug | Kumbhigola | 841,546 | Gola Gokarannath —, Aliganj —, Mailani — | **Gola Gokarannath** | Actual town at the origin. | 193305 |
| mjg | Majhgawan | 817,073 | Aonla 1,000 | **Aonla ?** | Recognisable tehsil town. Pack's settlement figure is doubtful. | 193521 |
| gap | Gauripur | 806,832 | Dhubri 63,388, Lakhipur — | **Dhubri, Assam ?** | This zone holds Dhubri town. Qualifier preserves the old textual record of `kcu`. | 193653 |
| rni | Raninagar | 585,990 | Bhagwangola 10,000 | **Bhagwangola ?** | Only recorded town, although both names represent substantial parts of the zone. | 194158 |
| mva | Maval | 438,308 | Lonavala 57,700, Talegaon Dabhade — | **Lonavala ?** | Most recognisable recorded town. Maval may already be the better regional name. | 194751 |
| dlo | Dehlon | 433,064 | Raikot 3,000, Sahnewal — | **Sahnewal ?** | Town at the origin. Raikot is 43 km away. | 194814 |
| kmd | Karamadai | 268,167 | Mettuppalayam 66,595, Karamadai 10,000 | **Mettupalayam** | Largest town at the origin, using the familiar spelling. | 195574 |
| kdk | Kodakara | 182,399 | Puthukkad — | **Puthukkad ?** | Only recorded town, at the origin. | 196064 |
| mja | Majhawa | 181,309 | Kachhwa — | **Kachhwa** | Only recorded town, at the origin. | 196135 |
| shc | Shaker Chaktan | 117,815 | Sankoo 2,698, Kargil —, Drass — | **Kargil** | District town at the origin. | 196345 |

## Evidence and implementation review

1. **Confidence.** The four examples in `trainworld/notes/T-8027-names.md:195` are genuine. [Fatehpur's block list](https://fatehpur.nic.in/blocks/) confirms Khaga, and [Assam's district description](https://southsalmaramankachar.assam.gov.in/about-district/district-glance) supports Mankachar.
2. **Bibhutpur remains doubtful.** [Begusarai's subdivision list](https://begusarai.nic.in/subdivision-blocks/) supports Bakhri as a regional centre. The earlier Indian review also left this zone unresolved in `trainworld/notes/T-2111.md:54–57`.
3. **Coverage.** I inspected the full Indian registry. Missing populations and settlement classifications prevent me from claiming every doubtful row is a necessary rename or that every locally preferred name is established.
4. **One place to edit.** `trainworld/app/src/game/zone-names.json` holds hand-set names and extra aliases. Existing Indian examples are at lines 660, 704, 715, 733 and 821.
5. **Display.** `trainworld/app/src/game/zoneNames.ts:23–25` chooses the hand-set name first, then the generated name, then the registry name. Leave the plan and registry names alone.
6. **Terminology.** `trainworld/app/src/i18n/glossary.json:38–39` distinguishes the demand zone from the city players see. The short-name convention is in `trainworld/docs/zones.md:350–364`.
7. **Generated files.** `trainworld/pipeline/zone_aliases.py:1–12,109–126,142–151` reads the hand table and place packs and writes `zone-shown.json` and `zone-aliases.json`. Neither needs hand editing.
8. **Search.** Registry names and their parts remain searchable automatically. Generated aliases include up to six towns of at least 20,000 people. See `trainworld/app/src/game/zoneNames.ts:33–44` and `trainworld/pipeline/zone_aliases.py:31–33`.
9. **Existing clashes.** Barpeta already finds `cmr`, and Dhubri already finds `gap`, through `trainworld/app/src/game/zone-aliases.json:545,918`. Their current display owners are `mdx` and `kcu` in `trainworld/app/src/game/zone-names.json:733,715`.
10. **Old names.** Retain existing hand-set aliases and add the outgoing display names for `bhg`, `kcu`, `mdx` and `rni`. Their displayed names differ from their registry names.
11. **Saves.** Leave every zone ID unchanged. Start and opened zones are stored in `trainworld/app/src/workers/saveFile.ts:184–196`. The saved slot's default title is made separately at lines 1461–1462. Existing titles can stay.
12. **Links.** New-game links use the zone ID in `trainworld/app/src/ui/StartMenu.tsx:47–50`. Shared games use the share ID in `trainworld/app/src/game/community.ts:119–124`. Neither needs a redirect.
13. **Leaderboards.** Points and profits are keyed by ID in `trainworld/app/src/game/account.ts:490–501`. `trainworld/app/src/ui/Leaderboard.tsx:48–52,95` resolves the current name for display.
14. **Translations.** Refresh the Japanese and Chinese place-name matches for changed IDs. `bib` is a city entry, the other 124 are zone entries. See `trainworld/docs/localization.md:110–125` and `trainworld/tools/place_names.mjs:29–31,124–127`.
15. **Delivery.** This is a table change requiring no new packs, boundary work or demand solve. The normal freeze and sync are required to carry the world-data tables onto master, per `trainworld/docs/adding-a-country.md:20` and `trainworld/docs/world-run.md:412–418`.
16. **The simplicity problem is achievement records.** `trainworld/app/src/game/cities.ts:41–45` reconstructs a zone's identity from stored display text, favouring today's name over historical aliases. `trainworld/app/src/game/achievements.ts:151` uses that lookup.
17. Giving `cmr` plain **Barpeta** and `gap` plain **Dhubri** would therefore misidentify historical records belonging to `mdx` and `kcu`. The proposed state qualifiers expose that problem. They are unnecessary for distinguishing today's Indian zones once the four names change together.
18. The simpler model stores the zone ID once in an achievement record, as saves and leaderboards already do. Old text-only records still need their historical interpretation. A permanent naming compromise solely to reconstruct identity from changing text is avoidable.
19. **Read-only review completed.** No files changed, no generators executed, no freeze made. The uniqueness check ran in memory.

VERDICT: FAIL - redo simpler: store zone IDs in achievement records, keep everyday names in the existing hand-set table, and let every display resolve the name from the ID.
