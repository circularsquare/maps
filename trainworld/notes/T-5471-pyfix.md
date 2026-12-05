branch-delta.mjs crashed on .py files: flagLists had no py entry, so m[1] was undefined in count().
Added py to flagLists, a per-language FLAG_PARAM table, and an m[1] ?? '' guard.
Added a Python flag-parameter test in branch-delta.test.mjs.
