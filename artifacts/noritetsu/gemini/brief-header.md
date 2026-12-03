# Text sweep: noritetsu's user-facing text

You are reviewing the text a visitor reads on **noritetsu**, Anita's web map of every passenger rail line in
the world, where people log the lines they have ridden and see how much of each line, operator and country
they have covered. It was written almost entirely by Claude (an Anthropic model) over many sessions, and it
is now being shared publicly. Anita wants it to stop sounding like Claude wrote it: readers who notice
LLM-style writing lose trust in the page. You are a different model, which is why you were asked: you will
notice Claude's habits more easily than Claude does.

The app lives in `noritetsu/dist/` under the repository root (your working folder). Read the files named in
"Your part" below with your file tool. You change nothing.

## What counts as user-facing text

Everything a visitor can read in the browser: HTML text, button labels, headings, tabs, placeholders,
`title=` tooltips, `alert()` / `confirm()` / `prompt()` text, status and error messages, empty-list
messages, notes in panels, text inside JavaScript template literals and string concatenations that ends up
in `innerHTML` or `textContent`, the About panel, the sign-in and account dialogs, the poster's labels, the
privacy and terms pages.

Not in scope: code comments, `console.log`, CSS, variable names, and names that come from the data (line,
station, operator and country names). Text built from pieces (`${n} line${n === 1 ? '' : 's'}`): review
what a visitor sees, and keep the placeholders exactly as they are.

## Anita's rules for user-facing text (verbatim from her notes)

The aim is text that doesn't read as AI-written. Guidelines, not hard rules: if one makes a sentence clunky,
leave it. Fix a flagged line by rewriting it, not by swapping in a near substitute (a colon for a dash,
"rather than" for "not"), which keeps the shape readers notice.

**Aim for her voice:** short sentences, direct, a little cute, not always textbook grammar. "these mice have
endless material desire." "a secret about me is that i really love bunnies." When unsure, write plain; a
forced joke reads worse than none.

- **The plain word.** "is" and "has", not "serves as" or "boasts"; not delve, showcase, crucial, robust,
  seamless, vibrant, landscape, enhance, unlock. Every model has its own favourites, so the rule is the plain
  word, not a list.
- **Name the specific thing** ("from the 2010 census", not "from available data"), and use one word per
  thing (build or construct, sign in or log in).
- **Never "less" for minus.** Name the result or say "minus". "Less than" in a comparison is fine.
- **No "not X, it's Y"** or its cousins ("X rather than Y", "more than an X", "not just"). Say the positive
  thing. A "not" marking a real boundary is fine.
- **No significance tails:** ", ensuring...", ", highlighting...", ", making it...".
- **People act, objects mostly don't:** "click to open", not "a click opens the panel". Watch for "shows",
  "lets you", "can help you", "makes it easier" after an interface noun.
- **Facts, not pitches or vibes.** "Runs in your browser", not "play in your browser" or "discover". Skip
  cozy, charming, immersive, and hedges ("it's worth noting").
- **No reflex structures:** lists of three by habit, "whether you're X or Y", "The X? A Y.", stacked
  fragments ("Fast. Simple. Yours."), a summing-up line.
- **No two-part lines** ("one row per mouse: how it spends its day", "every kind of alert, and whether it
  shows"). Say one thing. A label with its value is fine.
- **Don't tell the reader what they can see.** A tooltip doesn't repeat its label. Labels in a list share
  one grammar; a batch of descriptions that all share one shape reads as generated.
- **Buttons name the action** ("Delete line", not "OK"); errors say what happened and what to do.
- **No dashes between phrases** (em, en, spaced hyphens): readers react on sight. Number ranges ("5-7") are
  fine. (Station names like "Broadstone - University" come from the data and are out of scope.)
- **No hype punctuation, emoji or softeners** (simply, easily, just, seamlessly). An exclamation mark is for
  a real greeting, not for selling.
- **No all-caps headings or labels:** sentence case, or lowercase where the project is.
- **A hover earns its place.** Only what the reader can't see, read or work out from the label or value
  beside it. When in doubt, no hover.
- **No interaction instructions** for ordinary controls ("Click to type"), and no warning that a
  confirmation will repeat.
- **No method.** Say what a number is, not how it was worked out.
- **Periods only on full sentences.** Short phrases and labels end bare.
- **Toggles start with a verb:** "Show line colors".
- **Plain over evocative.** Labels say concretely what they are.
- **Map text:** no flourish or metaphor, no loaded verbs, at most one number per line, no "we" claiming
  ownership a label already implies, no bold lead sentence per paragraph.

A longer checklist of LLM habits is at `trainworld/research/llm-isms.md` (optional reading).

## What to return

1. **Strings to change**, in file order. Only strings you would change; don't list ones that are fine.
   For each:

   ```
   ### <file>:<line>
   current: <the text exactly as in the file, placeholders kept>
   suggested: <your rewording>
   why: <the habit it shows, a few words>
   ```

   Write the suggestions in Anita's voice: short, plain, a little warm where it fits. If a string should go
   altogether (a tooltip repeating its label, a sentence that adds nothing), write `suggested: (remove)`.
   Keep each suggestion about as long as the original or shorter. Keep the meaning, and keep placeholders.
   For the privacy and terms pages, keep every promise and condition exactly as strong as it is; change only
   how it reads.

2. **Patterns.** After the list: the 5-10 habits that recur most across your part, each with one real
   example from the files, why it reads as machine-written, and how to write that kind of text instead.
   These go into the rules future agents follow, so make each one specific enough to act on.

3. A line with how many user-facing strings you read in your part and how many you suggest changing.

Copy `current:` exactly, character for character: the suggestions will be applied by matching that text.
Do not try shell commands beyond reading and searching files; a refused command ends your turn.
