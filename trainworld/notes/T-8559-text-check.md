Checked against [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md), [llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md), and [effective-time-2.png](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/effective-time-2.png). Nothing here reads strongly as AI prose (no AI vocabulary, dashes, softeners, negative parallelism, or significance tails); the issues are unclear units and a few style-rule breaks.

1. **String:** `fare 12`, `parking 12`, `parking at home 9`, `home 9`, `ownership 7`, `car 10`, `fuel 87` (and `fare 243`, `fare 282`, `car 19` in the image)
   - **What is wrong:** Unclear unit (2). Bare numbers next to money words in yellow `Money` bars read as dollars (`$12`, `$87`) rather than effective minutes, even with the table heading.
   - **Replacement:** Add `min` on the bar numbers where space allows (e.g. `fare 12 min`, `fuel 87 min`), or add `(min)` to `Money` / the table heading if narrow bars cannot fit `min`.

2. **String:** `ownership 7` vs `car 10` (and `car 19` in the image); similarly `finding a space 7` / `space 7` and `parking at home 9` / `home 9`
   - **What is wrong:** Breaks one word per thing ([llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L341-L343) W4). Two different nouns (`ownership` and `car`) name the same car-ownership cost, so a player may think they are different costs. (`home 9` is also opaque on its own.)
   - **Replacement:** Use one label for car ownership across rows, e.g. `car 7` / `car 10` (or `ownership` wherever it fits).

3. **String:** `Finding a space takes longer than the drive`, `Parking is expensive here`, `Parking is free here, and the station is a long walk away`, `More time at the airports than in the air`
   - **What is wrong:** Breaks end punctuation by kind ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L19-L20), [llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L400-L402) P3): the first three are full sentences without periods while the fourth is a fragment, and other full sentences in the panel take periods. The third also uses a `, and <clause>` two-part join ([llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L492-L494) check 7).
   - **Replacement:** `Finding a space takes longer than the drive.` / `Parking is expensive here.` / `Parking is free here. The station is a long walk away.` / `Airports take longer than the flight.`

4. **String:** `Driving between cities counts as 1 min.`
   - **What is wrong:** Unclear unit (2). Leaves out "per minute", so on its own it reads as if the whole drive counts as 1 minute rather than 1 effective minute per real minute.
   - **Replacement:** `A minute of driving between cities counts as 1 min.`

5. **String:** `A dollar of fare counts as:` (followed by `US 4.4 min; Canada 5.6 min; Japan 7.0 min; China 11 min; India 25 min`)
   - **What is wrong:** Unclear unit (2). With `Canada` right under `US`, a player cannot tell whether `Canada 5.6 min` is per US dollar or per Canadian dollar (or which dollar applies to Japan, China, and India).
   - **Replacement:** `A US dollar of fare counts as:`

6. **String:** `share` (strip under the plot) and `transit effective time compared with car or plane` (curve axis title)
   - **What is wrong:** Inconsistent casing ([llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L403-L406) P4): lowercase while other labels and titles use sentence case (`Share of trips`, `Share by transit`). (Note also that in the screenshot, `A dollar counts for 40% as much here, and two people share the car` is missing the final period shown in your text.)
   - **Replacement:** `Share` and `Transit effective time compared with car or plane`

7. **String:** `Modes` (button)
   - **What is wrong:** Breaks buttons-name-the-action ([llm-isms.md](file:///C:/Users/anita/projects/maps/trainworld/research/llm-isms.md#L388-L390) T5; [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L110)): a bare noun rather than a verb + object.
   - **Replacement:** `See modes` (or `Show modes`)

**Fine as is:** Title (`Effective time`), intro, table heading (`Effective minutes of four trips`), column heads and values (`Time`, `Effective time`, `Share of trips`, `13 min`, `20 min`, `48%`), bar key (`Walking`, `Waiting`, `On the way`, `Hassle`, `Money`), time bar labels (`walk 20`, `wait 3`, `ride 4`, `drive 4`, `airports 135`), trip titles and distances, mode names, plot heading/key/halves/axes/gray note (with its period), `A minute counts as:` items, country values (`US 4.4 min` etc.), and curve heading/key/dots/ticks.
