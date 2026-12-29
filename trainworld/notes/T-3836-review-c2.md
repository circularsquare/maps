Simplicity check: the bilingual stripping model in [real_names.py](file:///C:/Users/anita/projects/maps/.tw-trees/t3836c/trainworld/pipeline/real_names.py#L51-L72) is simple and self-contained (no extra stage or fix-up pass); the remaining issues are two boundary/bracket edge cases in its guards.

### (1) Are the two first-review faults mended in general?

1. **Unbalanced brackets — not in general** ([real_names.py](file:///C:/Users/anita/projects/maps/.tw-trees/t3836c/trainworld/pipeline/real_names.py#L27), [real_names.py](file:///C:/Users/anita/projects/maps/.tw-trees/t3836c/trainworld/pipeline/real_names.py#L67)):
   - `BRACKETS = re.compile(r"\([^)]*\)|（[^）]*）|\[[^]]*\]")` uses `[^)]*` / `[^）]*` / `[^]]*`, which consumes a second opening bracket inside an unclosed pair. For `name = "青衣 ((東) Tsing Yi)"`, `name:en = "Tsing Yi"`, slicing before `Tsing Yi` gives `part = "Tsing Yi)"` (folds to `"tsingyi"`) and `local = "青衣 ((東)"`; `BRACKETS.sub("", local)` erases `((東)` completely, so line 67 passes and returns `"青衣 ((東)"`.
   - Other Unicode brackets (`【】`, `「」`, `『』`, `《》`, `{}`) are stripped from `part` by `realauto.fold`, are not stripped from `local` (line 66), are not checked on line 67, and are allowed by `unicodedata.category(c).startswith("P")` on line 69. For `name = "青衣 【Tsing Yi】"`, `name:en = "Tsing Yi"`, `translation()` returns `"青衣 【"`.

2. **Cut inside a word — mostly mended for letters, not for hyphenated/underscored digit suffixes/prefixes** ([real_names.py](file:///C:/Users/anita/projects/maps/.tw-trees/t3836c/trainworld/pipeline/real_names.py#L60-L61)):
   - `if name[i - 1].isalnum() and name[i].isalnum(): continue` blocks cuts between adjacent alphanumeric characters (e.g. `Tsing Yi2`, `2Tsing Yi`), and line 69–70 rejects any leftover Latin letters in `local`.
   - However, `-` and `_` are not `isalnum()`, and digits are allowed in `local` (line 69). For `name = "Tsing Yi-2 青衣"` (or `"Tsing_Yi_2 青衣"`) with `name:en = "Tsing Yi"`, it cuts before `-2` (or `_2`), strips the `-`, and returns `"2 青衣"`. Likewise `"青衣 2-Tsing Yi"` returns `"青衣 2"`.

### (2) Empty, punctuation/digits-only, or wrong/mixed language?

- **In the new bilingual branch** ([real_names.py](file:///C:/Users/anita/projects/maps/.tw-trees/t3836c/trainworld/pipeline/real_names.py#L51-L72)):
  - **Empty or punctuation/digits-only:** No — line 67 requires `in_script(local, lang)` (at least one character in `SCRIPT[lang]`).
  - **Wrong/mixed language:** No (within `SCRIPT[lang]`'s granularity, which shares `HAN` for `zh-Hans` and `zh-TW`) — lines 69–70 require every character of `local` to be whitespace, digit, punctuation, or in `SCRIPT[lang]`.
- **Pre-existing paths outside the diff (for awareness, not counted as diff regressions):**
  - `tags.get("name:" + lang)` ([real_names.py](file:///C:/Users/anita/projects/maps/.tw-trees/t3836c/trainworld/pipeline/real_names.py#L43-L45)) is returned without any script, digit, or punctuation check.
  - `route_names()` ([real_names.py](file:///C:/Users/anita/projects/maps/.tw-trees/t3836c/trainworld/pipeline/real_names.py#L167-L169)) can still reduce a `": "`-prefixed translation (e.g. `"12: 本線"`) to digits-only `"12"`.
  - `line_names()` ([real_names.py](file:///C:/Users/anita/projects/maps/.tw-trees/t3836c/trainworld/pipeline/real_names.py#L201-L209)) can produce a mixed-language line name if a non-code `label` or one of `ends` has no translation while another part does.

### (3) Hong Kong and Taipei reviewed outputs

- Checked all stations and lines in [hon.names.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t3836c/reviewed/hon.names.json) and [tai.names.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t3836c/reviewed/tai.names.json).
- No wrong-looking names, unbalanced brackets, or mixed languages found (only line codes `TCL`, `EAL`, `TML`, `KTL`, `TKL`, `751P` in Hong Kong and `A`, `G`, `O`, `V` in Taipei).

VERDICT: FIX 2
