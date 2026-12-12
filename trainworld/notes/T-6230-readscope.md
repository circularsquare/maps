# T-6230: Codex read scope on Windows (npm codex 0.177.3)

Method: strings from codex.exe, codex-windows-sandbox-setup.exe, codex-command-runner.exe; docs at learn.chatgpt.com (the old developers.openai.com/codex URLs redirect there). github docs/config.md is a stub with no content. Codex was not run.

## Keys
- `default_permissions = "<name>"` plus a `[permissions.<name>.filesystem]` table (seen in binary and docs). Cannot be combined with `sandbox_mode` or `permission_profile` (binary error text), so it replaces the sandbox_mode choice.
- Entries map a path or glob to an access value: `read`, `write`, `deny` (docs; `deny` beats `write` beats `read`). Special keys per docs: `":minimal"` (what Windows needs to run), `":workspace_roots"` (sub-table of relative paths), `":root"`, `":tmpdir"`, `":slash_tmp"`. No `:project_roots`.
- `glob_scan_max_depth` (int >= 1) in the filesystem table; deny globs from a root need it (binary: "cannot be safely expanded from a filesystem root without glob_scan_max_depth").
- Binary also has `permissions.filesystem.deny_read` as a requirements.toml (admin) key, and internal `deny_read_paths` / `read_roots` in the sandbox setup. Not user config.

## Deny form (config.toml; the `-c` form is a guess, no doc shows one)
```
default_permissions = "noread"
[permissions.noread]
extends = ":workspace"
[permissions.noread.filesystem]
"C:/Users/anita/.claude" = "deny"
"C:/Users/anita/.codex" = "deny"
"C:/Users/anita/.gemini" = "deny"
"C:/Users/anita/*.txt" = "deny"
```
As `-c` (guess, TOML dotted keys, quote path keys): `-c default_permissions="noread" -c 'permissions.noread.extends=":workspace"' -c 'permissions.noread.filesystem."C:/Users/anita/.claude"="deny"'` and so on. Keep `.codex` readable if codex needs its own home (auth/state), or deny the subpath that holds auth.json only.

## Allow-only form
Start from `":minimal" = "read"` and `"C:/Users/anita/projects/maps" = "write"` (or `"read"`), with no profile `extends`. Docs example uses exactly this shape.

## Elevated mode
Binary strings: "Restricted read-only access requires the elevated Windows sandbox backend" and "deny-read overrides require the elevated Windows sandbox backend". Docs: deny-read works with elevated or MXC; unelevated does not. So `windows.sandbox="elevated"` supports it (deny-read ACEs set by the setup exe, state in deny_read_acl_state.json). Globs are expanded when each process starts, so files created later are not covered.

## Confidence
- Key names, elevated requirement: seen in binary (high).
- `read`/`write`/`deny` values, `:minimal`, example layout: docs, partly from a summarised page (medium).
- Exact `-c` quoting, whether a `*.txt` glob with a drive-letter path parses, and `extends=":workspace"` behaviour: guessed. Test with a harmless read command in the elevated sandbox before trusting it.
