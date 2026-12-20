# T-7297 plan

**Call made mid-build, 12-20 17:39 (orchestrator, answering t7297's question 1):** Yes, one parser shared by brief.py and tasks.py launch, so every writing launch refuses the same way; read-only launches (--review, --bench-only) stay untouched. Keep it small: the refusal names the outside files and says to file that part as its own task. Question: "Both incidents use absolute Windows paths in Production files. Should the refusal cover brief.py and watch only, or also direct tasks.py launch? I favor sharing one plan path parser between brief and tasks.launch_refusal so direct write launches and watch agree, leaving readonly launches and unrelated shared plans alone."

