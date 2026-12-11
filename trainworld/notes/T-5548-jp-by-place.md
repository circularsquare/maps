# T-5548: did Japan's rebuild move trips between rural and urban places? (12-11)

Her 12-11 question: "did rural areas lose trips overall, and do urban areas get more trips". Narrowed by her to Tokyo (tyo), Aomori (aom) and Niigata (nig).

**Answer.** No place lost or gained trips. The rebuild (curve B, d^-1 exp(-d/10 km) with no flat part, and no cut at prefecture lines) changes only where commuters go. How many trips a person makes is set by rates the rebuild did not touch: commuters per resident (each pack's `commute_home`, the same before and after to 0.1%), the everyday rates (errands 0.273, social 0.122, medical 0.037 a person, identical), and long trips between cities (the market rule, not part of T-5548). What moved is small: about 1% of each place's commuters work in another pack, before and after, and neither Aomori nor Niigata sends any commuters to Tokyo, Osaka or Nagoya, before or after (the joint solve pairs packs only under 150 km).

| pack | people | commuters a person (before / after) | commuters to other packs (before / after) | commuters in from other packs | commuters to tyo/osa/ngo | mean commute in the pack |
|---|---|---|---|---|---|---|
| Tokyo (tyo) | 39.8M | 0.343 / 0.343 | 133k / 145k (0.97% / 1.06%) | 134k / 151k | itself | 9.65 / 10.43 km |
| Aomori (aom) | 1.24M | 0.386 / 0.386 | 6.3k / 7.2k (1.31% / 1.51%) | 6.1k / 6.8k | 0 / 0 | 6.48 / 6.65 km |
| Niigata (nig) | 2.20M | 0.409 / 0.409 | 8.4k / 7.0k (0.93% / 0.78%) | 7.3k / 6.3k | 0 / 0 | 6.05 / 6.68 km |

- Where they go: Aomori's commuters to Iwate 1.7k -> 2.8k, to Akita 3.2k -> 3.5k. Niigata's to Nagano 2.5k -> 3.2k, to Gunma 553 -> 271, to Toyama 433 -> 204. Tokyo's to Gunma 54k -> 66k and Tochigi 39k -> 53k, to Shizuoka 20k -> 12k and Yamanashi 11k -> 7k.
- Tokyo's net gain of commuters (in minus out) is 1.5k -> 6.0k, 0.04% of its 13.7M commuters.
- Everyday outings across pack lines hardly moved (Aomori out 1.4k -> 1.5k, Niigata 1.7k both, Tokyo 58k -> 59k).
- The registry's `localTrips` fell 2-9% for every Japanese pack between 12-09 and 12-11, but it fell everywhere in the world in the same window (median 0.91 outside Japan), so that is some other change, not T-5548.

Sources: before = data/work/pre-T5548/packs (pack headers' `totals`, `gravity`, `gravity.joint`, `everyday`, and market files' `commute_*`/`everyday_*` rows), after = data/packs; registry before = git 5182b3fad (12-09 05:21). Script: scratchpad jp-place/measure.py and localtrips.py (not kept).
