# T-5887 plan: a face at a station sometimes says something in the local language

Her words, 12-08: "add local language speech bubbles occasionally to the emoji bubbles at stations". Read 12-27 on master, nothing run.

**Present state.** From zoom 14 faces rise from a platform as riders get off (`map/faces.ts`, `docs/ui-map.md` "Life at stations"). `Faces.spawn`
already looks up the station's country for the skin tones (`countryAt`). Nothing has words. Nothing else in the game knows which language is
spoken where: `nativeNames.ts` covers only the four East Asian scripts, for names.

**Rule:** about one face in 25 has a small speech bubble over it with a short phrase that fits its mood, in a language of the station's
country. A country the table doesn't list never has one.

1. New `map/facePhrases.ts`: `PHRASES` (below, language -> mood -> phrases), `SPOKEN` (country -> languages) and `phraseFor(country, mood, rand)`,
   which gives a phrase or null. A country with several languages takes one at random. The phrases are the same whatever language the player
   reads the game in, so they stay out of `messages/`; mark them `i18n-ignore` as `checks/i18n.mjs` expects.
2. `faces.ts` `Face` gets `say: string | null` and `life` (ms). `spawn` sets `say` by `SAY_CHANCE = 0.04` on a face with no rare expression, at most one
   talking face on a platform at a time. `life` is `LIFE_MS`, or 3500 for a talking one, long enough to read. `draw` uses `f.life` in place of `LIFE_MS`.
3. `faces.ts` `bubble(text)`: drawn once per phrase at the device's pixel ratio and kept in a map as the sprites are: white rounded box, thin `#74513c`
   edge and ink, small tail down, text `600 11px` in the page's font (as `tripView.ts` takes it). `draw` puts it above the face's head, same fade.
   Canvas text sets Arabic right to left by itself.

It follows the Faces switch in Settings and has no switch of its own.

**Edit time:** none. **Work per frame:** one more `drawImage` per talking face. **Derived state:** none. **Deletes:** none.

## Phrases (new player text, for her review; happy / happy / waited long / crowded)

| | | | | |
|---|---|---|---|---|
| en | we're here! | that was quick | finally | so packed |
| ja | 着いた！ | 早い！ | やっと着いた | 混んでる… |
| ko | 도착! | 벌써? | 드디어 | 사람 많다… |
| zh-Hans | 到了！ | 真快 | 终于到了 | 好挤啊 |
| zh-TW | 到了！ | 好快 | 終於到了 | 好擠喔 |
| yue | 到喇！ | 好快 | 等咗好耐 | 好逼呀 |
| es | ¡llegamos! | ¡qué rápido! | por fin | cuánta gente |
| pt | chegamos! | já? | finalmente | quanta gente |
| fr | on y est ! | déjà ? | enfin | quel monde |
| de | da sind wir! | schon da? | na endlich | so voll hier |
| it | eccoci! | di già? | finalmente | che folla |
| nl | we zijn er! | nu al? | eindelijk | wat druk |
| pl | jesteśmy! | już? | nareszcie | ale tłok |
| ru | приехали! | уже? | наконец-то | ну и толпа |
| tr | geldik! | ne çabuk | sonunda | çok kalabalık |
| ar | وصلنا! | بسرعة! | أخيرًا | زحمة |
| id | sampai! | cepat ya | akhirnya | penuh banget |
| th | ถึงแล้ว! | เร็วจัง | ถึงสักที | คนเยอะจัง |
| vi | đến rồi! | nhanh quá | mãi mới đến | đông quá |

**Countries.** en: US CA GB IE AU NZ SG. ja: JP. ko: KR. zh-Hans: CN. zh-TW: TW. yue: HK MO. es: ES MX AR CL CO PE UY EC BO PY VE CR PA GT CU DO.
pt: BR PT. fr: FR. de: DE AT. it: IT. nl: NL. pl: PL. ru: RU. tr: TR. ar: SA AE QA KW BH OM JO LB SY IQ EG LY TN DZ MA YE.
id: ID. th: TH. vi: VN.
**Left out on purpose:** Switzerland, Belgium, India and other countries where the language changes from city to city. The game knows only the country here, and Hindi in
Chennai would be wrong in a way players notice. They come when someone wants them, by state.

**Changelog:** one item, area schematic (the map): "riders at stations sometimes say something in the local language". **Docs:** two sentences in `docs/ui-map.md` "Faces".

**From the check (T-5887-check.md):** clear the kept bubbles on `tw-fontchange` and when the pixel ratio changes (as `labelLayout.ts` does), so a late font leaves no wrong
widths; `i18n-ignore` works per line, so each Latin row needs it. The countries and phrases above have its corrections in.

**Checks** (budget row: UI, text): `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs`, and one screenshot at zoom 16 of a busy
station in Tokyo with `SAY_CHANCE` set to 1 for that run only (put it back before the report). Look at it for one bubble over another and for text cut off.
No unit test.

**Stop if** a font on the page has no glyphs for a script (boxes in the picture): name the script and leave that language out.
**Order:** no running tree changes `faces.ts`.

## Production files

- `trainworld/app/src/map/facePhrases.ts` (new)
- `trainworld/app/src/map/faces.ts#Face#Faces`
- `trainworld/docs/ui-map.md`
