# The AWS guard takes folder names in text for AWS calls

`trainworld/tools/aws/guard.py` refused three harmless commands on 12-27, because a quoted text argument held
"tools/aws, tools/country": a `brief.py` call (its `--decisions`), the landing agent's `finish` for T-8038 (its `--left`
sentence), and a `tasks.py add` that described this fault. None made an AWS call. Each was run again with the folders
described in other words.

**What to change:** judge the command words, not the quoted arguments of our own tools.

**What must hold:** the guard protects the retired account. Every call it refuses today is still refused, `aws` behind a
pipe, in `$(...)`, in `bash -c "..."` and in PowerShell included. The tests list both kinds. If telling them apart
needs guesswork, leave the guard as it is: a false alarm costs a minute.
