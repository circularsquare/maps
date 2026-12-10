# religiondots — notes for agents

**If you were spun up to add a country and nobody is watching this session turn by turn, read
`AGENT_BRIEF.md`.** It is the standing brief: which calls are yours (almost all of them), the
short list that is Anita's, and when to stop — `python tools/claim.py park <cc> --id <sid>`
leaves a handoff so the next session resumes instead of restarting.

**If you were spun up to add national estimates (spec §15), read `estimates_todo.md` instead.** It
is the queue and the brief for that work: one item per agent, figures into `estimates_hand.py`.

`spec.md` is the load-bearing record and later sections reverse earlier ones; read the one
that applies before changing behaviour it describes. `COMMANDS.txt` has the new-country
checklist and every command in build order.

## Before writing any user-facing text

Each country's entry is its own file, `countries/<cc>.py`. `countries.py` is the loader: it keeps
the field docstring, the `ORDER` list a new country's code is appended to, and the checks.

**Read the field docstring at the top of `countries.py`.** It documents `how`, `fill`,
`grain`, `gap` and `note_public`, and carries Anita's rules on voice. The short version, all
of it hers:

- **No em dashes** in `how`, `fill`, `grain` or `gap`. Comma, semicolon or bracket instead.
  Asserted at the foot of `countries.py`, so a slip fails the import.
- **No markup in those four fields either.** The viewer escapes them, so a `<b>` or a
  backtick reaches the reader as itself.
- **In a `note_public`, bold only a figure inside a sentence.** A `**bold sentence.**` that
  starts one is rendered as a paragraph break and loses its bold (spec §7d) — that is how a
  long note is meant to be structured. Reaching for bold to make a point loud produces the
  listicle voice, which is the specific thing that reads as machine-written.
- **Say the specific thing.** "from the 2010 census", not "from an earlier source". A
  phrasing general enough to fit every country describes none of them.
- The existing notes predate these rules and are full of em dashes. They are **Anita's to
  clean up** — don't convert one as a side effect of editing near it, and don't add new ones.

- **When unsure whether a sentence of a `note_public` earns its place, cut it** (Anita, 2026-09-14: the
  notes are long and rarely read). Don't put note wording to her unless it is a factual error; she plans
  one pass over all the notes herself.

`python tools/check_md.py` after editing any `note_public`: it applies the viewer's own
markdown regexes to every note and fails on a marker that would reach the reader as text.

## Two things that bite

- **`tiles.py --refresh-meta`** pushes edited display fields into `counts.json` in about a
  second. Editing a name, source, note or view box does **not** need a retile.
- **Other sessions edit this tree at the same time.** Check a data file's mtime and size
  before blaming the code, and prefer a script that matches on text over one that matches on
  line position.
- **Several sessions add countries at once.** Right before `buffers.py` or `tiles.py`, re-derive the
  country list with the generator in COMMANDS.txt (`--countries` REPLACES the manifest and the
  archive) and check no other `tiles.py` is running (two at once truncated the archive, 2026-09-08);
  `python coverage.py` after. The two `tiles.py` lines in COMMANDS.txt are alternatives: check
  `counts.json` `dot_values` after a tile build. Check `sources.md` section letters right before
  writing one. A renamed taxonomy node shows only as `buffers.py`'s `WARNING: n node(s) not in
  religions.json`: re-scatter that country (deterministic on SEED). A new import-time assert in
  `countries.py` breaks every session: check it over the whole dict with `ast.parse` first and fix
  every failing entry. Another session may commit your half-built files (`git ls-files
  --error-unmatch <path>` settles it); never rewrite history.

## Checking colours

- **A colour edit is checked by measurement, not a screenshot** (Anita: "you dont need to visually
  verify if you just tweaked a color"). Run `tools/check_overview.py` and `tools/check_palette.py`,
  which read the colours from `index.html`, and report what they measured. Screenshot only when the
  question is whether anything draws at all.
- **`check_overview.py` prints two headers**: lowercase `across families: every pair over 20 dots is
  at least dE 25 apart` for a clean view, uppercase `ACROSS FAMILIES, under dE 25 -- these are
  failures` for a failing one. Match the uppercase one. Split failures into per-country and
  all-countries-view-only: that view pairs families never drawn together, which spec §6.3 accepts.
- **`check_palette.py` uses CIE76**, which reads about double what the eye sees at high saturation
  (esoteric/newthought "dE 19.9" is dE2000 7.0) and nearly agrees at the greys. Keep it for decisions,
  since §6.3 was measured with it, but don't compare pairs across hue regions. Neither tool sees a
  colour that reads as a blend of its two neighbours (Druze between Islam and Judaism in Israel);
  that gets caught by eye.
