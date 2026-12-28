# T-5887 plan: a face at a station now and then says something in the local language

Her words, 12-08: "add local language speech bubbles occasionally to the emoji bubbles at stations". 12-27: "ok. we can make speech bubbles really rare, maybe like
1/100. maybe some are like hello for picking up phone. or like good morning / good day. or like "where is [line name]?" lol." And: "we dont have to do like every language that exists ever. if theres a
rare case that we haven't gotten around to translating for, we can just not show them." Read 12-27 on master, nothing run. T-5887-check.md's findings are in.

**Present state.** From zoom 14 faces rise from a platform as riders get off (`map/faces.ts`, `docs/ui-map.md` "Life at stations"). `Faces.spawn` already looks up the
station's country for the skin tones (`countryAt`). Nothing has words, and nothing in the game knows which language is spoken where.

**Rule:** one face in 100 has a small speech bubble with something a rider there might say, in a language of the station's country. **Where there is no phrase, there is no bubble**, never one in another language.
At the most faces the map can show (36, each 2 s) that is one bubble every 5 or 6 seconds; at most stations far fewer.

| Mood | Arriving | Phone | Greeting | Where is a line |
|---|---|---|---|---|
| happy | "we're here!", "that was quick" | yes | yes | yes |
| waited long | "finally" | yes | no | yes |
| crowded | "so packed" | no | no | yes |

One of the kinds that has a phrase just then, at random with equal chances, then one phrase of that kind.

- **Greeting:** by the local time at the station: morning 5 to 12, day 12 to 18, evening 18 to 24, none from midnight to 5.
- **Where is a line:** another running, shown line that stops at this station or one joined to it, never the one the rider just got off, by the name the game shows for it.
- **The name in the sentence** goes in unchanged: every sentence below works with no article before the name and no ending on it. Spanish, Portuguese, French, German and Italian would want "the" before a line, so there it is
  the name and then "which way?". A name in another script stays as it is ("Line 2はどこ？"), between U+2068 and U+2069, which keep its direction apart from the sentence's.
- **A name wider than 120 px** at the bubble's text size isn't asked about. Nothing is cut off.

1. New `map/facePhrases.ts`: `PHRASES` (language -> kind -> phrases), `PHONE_IN` (country -> phone word, for Spanish and Portuguese), `SPOKEN` (country -> language) and
   `phraseFor(country, mood, hour, lines, rand)`, which gives a text or null. **Every kind is optional in the type**, so a language can start with one phrase and nothing asks for a full table. The phrases are the same whatever language the player
   reads the game in, so they stay out of `messages/`; each Latin row needs its own `i18n-ignore` (`checks/i18n.mjs` reads it per line).
2. `faces.ts` `Face` gets `say: string | null`. `spawn` sets it with `SAY_CHANCE = 0.01` on a face with no rare expression. Its new last argument `near()` gives the local hour and the line names, and is called for a talking face only; `spawn` sets
   the bubble's font and drops the names over 120 px before it calls `phraseFor`. A talking face lives 3500 ms, long enough to read; `draw` and its filter use that in place of `LIFE_MS`.
3. `stationLife.ts#arrive` passes `near`. The hour: `clock.now() + shiftAt(lng, lat)`, wrapped as `periods.ts#periodAt` does, since it can be negative. The lines: `linesAtMap` over `membersOf(complexes.peek(), s.id)`, each once,
   `status === "running"`, not in `hidden.lines`, without the arriving line and blank names.
4. `faces.ts#draw`, after all the faces, so none covers a bubble: white rounded box, thin `#74513c` edge and ink, small tail down, text `600 11px` in the page's font (as `tripView.ts` takes
   it), over the face's head, same fade. Arabic is drawn with `ctx.direction = "rtl"`, so its marks land on the right side. **Drawn straight onto the canvas each frame, no picture kept**, so names can't pile up and a late font needs no clearing.

It follows the Faces switch in Settings and has no switch of its own.

**Edit time:** none. **Derived state:** none. **Deletes:** none.

**Changelog:** one item, area schematic (the map): "riders at stations sometimes say something in the local language". **Docs:** three sentences in `docs/ui-map.md` "Faces".

**Checks** (budget row: UI, text): `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs`, and one screenshot at zoom 16 of a busy station with two lines in Tokyo, with
`SAY_CHANCE` at 1 for that run only (put it back before the report). In the same run, draw all the phrases once on a blank canvas, with "Line 2" as the line, and look for boxes in place of letters. No unit test.

**A script with no letters in the page's fonts** (boxes in the picture): leave that language out and say so.
**Order:** no running tree has committed changes to `faces.ts` or `stationLife.ts`.

## Phrases (Anita has seen them, 12-27: "phrases seem fine to me, i dont have any knowledge of languages")

An empty place is a phrase I wasn't sure of, so nobody says it.

**Answering the phone**

| Language | Phrase | Romanised | Meaning |
|---|---|---|---|
| English | hello? | | |
| Japanese | もしもし？ | moshi moshi? | hello? (phone only) |
| Korean | 여보세요? | yeoboseyo? | hello? (phone only) |
| Mandarin (China, Taiwan) | 喂？ | wei? | hello? (phone only) |
| Cantonese | 喂？ | wai? | hello? (phone only) |
| Spanish: Spain | ¿diga? | | speak? |
| Spanish: Mexico | ¿bueno? | | good? (how Mexico picks up) |
| Spanish: Argentina, Uruguay | ¿hola? | | hello? |
| Spanish: Colombia, Peru, Chile, Venezuela, Ecuador | ¿aló? | | hello? (phone only) |
| Portuguese: Brazil | alô? | | hello? (phone only) |
| Portuguese: Portugal | estou? | | I'm here? |
| French | allô ? | | hello? (phone only) |
| German, Dutch | hallo? | | hello? |
| Italian | pronto? | | ready? (how Italy picks up) |
| Polish | halo? | | hello? (phone only) |
| Russian | алло? | allo? | hello? (phone only) |
| Turkish | alo? | | hello? (phone only) |
| Arabic | ألو؟ | alo? | hello? (phone only) |
| Indonesian | halo? | | hello? |
| Thai | ฮัลโหล? | hanlo? | hello? (phone only) |
| Vietnamese | a lô? | | hello? (phone only) |

**Greetings**

| Language | Morning | Day | Evening | Romanised | Meaning |
|---|---|---|---|---|---|
| English | good morning | good day | good evening | | |
| Japanese | おはよう | こんにちは | こんばんは | ohayo / konnichiwa / konbanwa | good morning / good day / good evening |
| Korean | 안녕하세요 | 안녕하세요 | 안녕하세요 | annyeonghaseyo | hello |
| Mandarin (China) | 早上好 | 你好 | 晚上好 | zaoshang hao / ni hao / wanshang hao | good morning / hello / good evening |
| Mandarin (Taiwan) | 早安 | 你好 | 你好 | zao an / ni hao | good morning / hello |
| Cantonese | 早晨 | 你好 | 你好 | jousan / nei hou | good morning / hello |
| Spanish | buenos días | buenas tardes | buenas noches | | good morning / good afternoon / good evening |
| Portuguese | bom dia | boa tarde | boa noite | | good morning / good afternoon / good evening |
| French | bonjour | bonjour | bonsoir | | good day / good evening |
| German | guten Morgen | guten Tag | guten Abend | | good morning / good day / good evening |
| Italian | buongiorno | salve | buonasera | | good morning / hello / good evening |
| Dutch | goedemorgen | goedemiddag | goedenavond | | good morning / good afternoon / good evening |
| Polish | dzień dobry | dzień dobry | dobry wieczór | | good day / good evening |
| Russian | доброе утро | добрый день | добрый вечер | dobroye utro / dobryy den / dobryy vecher | good morning / good day / good evening |
| Turkish | günaydın | iyi günler | iyi akşamlar | | good morning / good day / good evening |
| Arabic | صباح الخير | مرحبا | مساء الخير | sabah al-khayr / marhaba / masa al-khayr | good morning / hello / good evening |
| Indonesian | selamat pagi | halo | selamat malam | | good morning / hello / good evening |
| Thai | สวัสดี | สวัสดี | สวัสดี | sawatdi | hello |
| Vietnamese | | xin chào | | | hello |

**Where is a line**

| Language | Phrase | Romanised | Meaning |
|---|---|---|---|
| English | where is {line}? | | |
| Japanese | {line}はどこ？ | {line} wa doko? | where is Line 2? |
| Korean | {line} 어디예요? | {line} eodiyeyo? | where is Line 2? |
| Mandarin (China) | {line}在哪儿？ | {line} zai nar? | where is Line 2? |
| Mandarin (Taiwan) | {line}在哪裡？ | {line} zai nali? | where is Line 2? |
| Cantonese | {line}喺邊？ | {line} hai bin? | where is Line 2? |
| Spanish | {line}, ¿por dónde? | | Line 2, which way? |
| Portuguese | {line}, é por onde? | | Line 2, which way is it? |
| French | {line}, c'est par où ? | | Line 2, which way is it? |
| German | {line}, wo lang? | | Line 2, which way? |
| Italian | {line}, da che parte? | | Line 2, which way? |
| Dutch | waar is {line}? | | where is Line 2? |
| Polish | gdzie jest {line}? | | where is Line 2? |
| Russian | где {line}? | gde {line}? | where is Line 2? |
| Turkish | {line} nerede? | | where is Line 2? |
| Indonesian | {line} di mana? | | where is Line 2? |
| Thai | {line} อยู่ไหน? | {line} yu nai? | where is Line 2? |
| Vietnamese | {line} ở đâu? | | where is Line 2? |

**Arriving**

| Language | we're here! | that was quick | finally | so packed | Romanised, and where the meaning differs |
|---|---|---|---|---|---|
| English | we're here! | that was quick | finally | so packed | |
| Japanese | 着いた！ | 早い！ | やっと着いた | 混んでる… | tsuita / hayai / yatto tsuita / konderu |
| Korean | 도착! | 벌써? | 드디어 | 사람 많다… | dochak / beolsseo ("already?") / deudieo / saram manta ("so many people") |
| Mandarin (China) | 到了！ | 真快 | 终于到了 | 好挤啊 | dao le / zhen kuai / zhongyu dao le / hao ji a |
| Mandarin (Taiwan) | 到了！ | 好快 | 終於到了 | 好擠喔 | dao le / hao kuai / zhongyu dao le / hao ji o |
| Cantonese | 到喇！ | 好快 | 等咗好耐 | 好逼呀 | dou la / hou faai / dang zo hou noi ("waited so long") / hou bik aa |
| Spanish | ¡llegamos! | ¡qué rápido! | por fin | cuánta gente | "so many people" |
| Portuguese | chegamos! | já? | finalmente | quanta gente | "already?", "so many people" |
| French | on y est ! | déjà ? | enfin | quel monde | "already?", "what a crowd" |
| German | da sind wir! | schon da? | na endlich | so voll hier | "here already?" |
| Italian | eccoci! | di già? | finalmente | che folla | "already?", "what a crowd" |
| Dutch | we zijn er! | nu al? | eindelijk | wat druk | "already?" |
| Polish | jesteśmy! | już? | nareszcie | ale tłok | "already?", "what a crush" |
| Russian | приехали! | уже? | наконец-то | ну и толпа | priyekhali / uzhe ("already?") / nakonets-to / nu i tolpa ("what a crowd") |
| Turkish | geldik! | ne çabuk | sonunda | çok kalabalık | |
| Arabic | وصلنا! | | أخيرًا | زحمة | wasalna / akhiran / zahma |
| Indonesian | sampai! | cepat ya | akhirnya | penuh banget | |
| Thai | ถึงแล้ว! | เร็วจัง | | คนเยอะจัง | thueng laeo / reo chang / khon yoe chang ("so many people") |
| Vietnamese | đến rồi! | nhanh quá | | đông quá | |

**Countries**, one language each. en: US CA GB IE AU NZ SG. ja: JP. ko: KR. zh-Hans: CN. zh-TW: TW. yue: HK MO. es: ES MX AR CL CO PE UY EC BO PY VE CR PA GT CU DO.
pt: BR PT. fr: FR. de: DE AT. it: IT. nl: NL. pl: PL. ru: RU. tr: TR. ar: SA AE QA KW BH OM JO LB SY IQ EG LY TN DZ MA YE. id: ID. th: TH. vi: VN.
**Left out on purpose:** Switzerland, Belgium, India and other countries where the language changes from city to city. The game knows only the country here, and Hindi in Chennai would be
wrong in a way players notice.

## Production files

- `trainworld/app/src/map/facePhrases.ts` (new)
- `trainworld/app/src/map/faces.ts#Face#Faces`
- `trainworld/app/src/map/stationLife.ts#startStationLife`
- `trainworld/docs/ui-map.md`
