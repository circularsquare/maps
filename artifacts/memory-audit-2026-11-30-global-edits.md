# Global CLAUDE.md edits, ready to apply

The permission check refused an agent edit to C:\Users\anita\.claude\CLAUDE.md, so these four are not applied.
Each is an insertion; nothing existing is removed. Once they are in, three memories can go:
feedback_todo_files_are_hers, feedback_shell_prompt_friction, feedback_requery_pid_before_stop.

1. "Final messages", after the paragraph ending "and the folders are too long to scroll for it.":

To show her an image: in a terminal, give the path; on remote control (her laptop or
phone), also send it with SendUserFile; in the VS Code panel, which renders no images,
open it with `code -r <path>`.

2. A new section just before "## Git commits and pushes":

## Her own lists

`todo.txt` and `TODO.md` files are hers, in every project: read them, but never edit
one unless she says so in that message. When work finishes an item, say so and let her
strike it. Agent lists go elsewhere (tasks, spec, notes). A project may allow a little
more (celia's "Added by agents" heading).

3. "Git commits and pushes", at the end of the exceptions paragraph (after "still wait for her word."):

The celia orchestrator commits the same way but pushes only on her word.

4a. "Keep Bash commands auto-approvable", a new last bullet:

- **No pipe on the invocation** (`python x.py | head`): redirect to a file and Read it,
  which also avoids the cp1252 console failing on non-ASCII. If the Bash check blocks a
  script outright (network I/O can trip it), the same script through PowerShell goes through.

4b. "Closing windows / killing processes", at the end:

Look the PID up and stop it in the same command, matched on its command line, and check
the name (node.exe, chrome.exe) first: a PID noted earlier may have been reused (once it
was a svchost).
