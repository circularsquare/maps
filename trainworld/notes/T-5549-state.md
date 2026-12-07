# T-5549: where the zone-border work stands for Europe and Japan (seams-state, 2026-12-06, read only)

**Conclusion.** None of the border work is in the shipped packs for Europe or Japan yet. Every European and Japanese
pack was last solved on 11-28, before any of it landed. The code is in, but it only changes trips when a unit is solved
again. Europe can be re-solved now for the border-commuter slice (Luxembourg and the Swiss cantons, once T-5547 lands)
without waiting for T-5548. Japan gains almost nothing until T-5548 fits the near-line taper, so Japan should wait.

## What is live and what waits for a re-solve
- Seam bug fixes (bd0112e81): solver code only. They take effect at the next solve. No figures change by themselves.
- Near-line taper (9bbab9983): **off**. `borders.json` has `domestic_taper_km: 0` ("off until fitted"). Fitting its
  length on the German and Japanese census, and refitting Japan's 0.5 base with it on, is T-5548 (plan steps A1-A2).
- seams.py ramp (9bbab9983): already run. The uncommitted `borders.json` (kept uncommitted on purpose, written by a join's
  seams step at 17:48) has 353 seamless pairs, up from 71 at HEAD. No pack has been solved with the new ones. The pairs
  in Europe and Japan: Milan-Como (cmx-mil) 0.515 -> 1.0; new pairs dor-dus (DE) 0.8, lon-nom (GB) 0.755, bir-sta (GB)
  0.546, chy-mda (GB) 0.508, gnm-tcg (JP) 0.636, fuk-sag (JP) 0.519. The ordinary value is 0.5, so most of these are small lifts.
- Border-commuter slice (21e992698) plus counts (a4e5fb958): no pack solved with them. `seam_record.py` now lists 118
  packs as stale: 54 French plus lum on FR->lum, and 45 Chinese plus hon on CN->hon. T-5547's 20 rows (land-round is
  landing them from `.tw-trees/border-counts`) widen it to 278. In Europe that is AT 9, BE 11, CH 9, DE 74, FR 54, IT 56 and LU 1.
- Japan: 41 packs, unit tyo-jp, no net-commuting row, no taper: a re-solve now picks up only the two small pairs above.

## Does Europe need T-5548 first?
No, for the slice. It places published worker counts directly and fits nothing. Luxembourg would take about 229k
workers in (FR 125.8k, BE 51.1k, DE 51.9k). Today it takes 6k. Geneva and Ticino stop running backwards.
T-5548 adds three things: fitted domestic bases per country (DE, FR, GB, NL, IT, JP), the taper, and fitted Schengen
national factors. Each of those makes the same European units stale again, so Europe would be solved twice, about 5 h
on 8 cores each time. Her approved order (plan, 12-06) was one combined Europe, Japan and China re-solve. Going Europe
first changes that order, so tell her (Ask below).

## The job to add (after T-5547 is in the main tree)
Modelled on t1193-dry and t1193-in. `<EU>` = the stale list: rerun `seam_record.py` once T-5547 lands. Computed against the tree's table:
`grx,ins,kla,liw,moi,nrd,saz,vie,wev,ant,bge,bru,crr,get,hss,ktj,leu,lie,nmu,tuh,aag,brx,gee,stg,tci,tgu,vai,vux,zur,asb,aui,auu,bdz,ber,bic,bif,bkn,bmb,bmx,bun,but,clp,col,dad,dor,drd,dus,ems,ere,eru,fra,frr,fud,gex,gix,gtt,guh,ham,han,heo,hid,hle,hrz,ing,kle,klh,kss,lig,lne,luk,lut,mah,mcn,mde,mun,myn,nex,nur,oba,obr,oru,osk,pab,pss,reb,rge,rse,rst,rut,rve,sbr,sdx,ssx,stc,stn,stu,trb,vix,vop,wei,wer,wur,zwi,ain,ais,bor,bsr,ces,cex,clv,coe,crm,cte,dbs,doe,drx,eur,fin,gar,hat,hea,htc,hte,hup,huv,ill,int,ise,lil,loe,loi,lor,loz,lyo,maf,mar,mie,mob,mol,mrt,nic,ois,pas,pum,pyi,pys,sbk,sei,soe,som,tan,tou,vau,ved,vee,vxx,yne,aez,agg,alx,ano,avl,bai,bbp,bea,bnt,boz,bre,caw,cbc,cgr,cmx,cos,cun,fog,frn,gno,lec,ltn,lxx,mav,mct,mes,mil,mod,nap,nvr,pae,pav,pdo,pgi,pma,psc,psx,reg,rgg,rom,rvn,scu,sle,son,ssi,tno,tra,trn,trv,tur,udn,vao,veb,ven,ver,vic,lum`
(add `lon,nom,bir,sta,chy,mda` for GB's three small pairs, one more unit, about 35 min; optional).
- `t5549-eu-dry`, check, 1 core, writes nothing, est 10 min: `{py} -I trainworld/pipeline/world_run.py join --reseam --ids <EU> --dry`.
  Expect 7 units: par-fr, ber-de, mil-it, zur-ch, vie-at, bru-be, lum-lu.
- `t5549-eu`, rebuild, cores 8, min 4, writes packs and registry, locks own, backup true, need_gb 2, after t5549-eu-dry,
  est 300 min (par-fr 66-73, ber-de 42, mil-it ~35, four small units ~45, market step and freeze ~60; 214 packs, 0.34 GB):
  `{py} -I trainworld/pipeline/world_run.py join --reseam --ids <EU> --jobs {cores}`.
- Japan, after T-5548: `{py} -I trainworld/pipeline/world_run.py join --reseam --ids <41 JP packs> --jobs {cores}`. The
  tyo-jp solve took 824 s on 11-22, so about 75 min with the market step.

## What would stop it now
- Disk: 45 GB free against the queue's 60 GB floor; no queue job starts until ~15 GB is freed (t4823-vn waits on it). t4823-th (Thailand) is running and owns data/packs. The queue considers only its top ready job, and about 60 ready
  jobs sit above the end. Place t5549-eu high if it should go soon.
- T-5547 is not in the main tree yet.
- t1193-rest (held) also lists cmx and mil. If t5549-eu goes first, drop them from it, since the Italy unit is solved here.
- Found on the way: mad and bar (Madrid, Barcelona) were rebuilt 10:23-10:27 today with no joint solve (gravity.joint
  empty); t4659-es's 11:26 retry was refused ("built"). Spain's mad-es needs a join; could fold in as `mad,bar` (check first).

Ask Anita: Re-solve Europe now for the Luxembourg and Swiss cross-border commuters (about 5 hours of the machine, then Europe solved once more when the fitting task lands), or wait and do Europe and Japan together once? I'd go now: the fitting waits behind the whole rebuild queue.
