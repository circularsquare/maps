"""Plan inputs shared by worker briefs and the board that recommends them."""
import re

KINDS = {"ui": "UI, text, CSS", "logic": "App logic", "edit": "Edit speed", "sim": "Trip figures, sim", "loading": "Loading, memory"}
GAME_RUN = re.compile(r"\b(?:game runs?|in the game|opened once|(?:smoke|play)\.mjs)\b", re.I)
NO_GAME_RUN = re.compile(r"\bno game runs?\b", re.I)


class PlanError(ValueError):
    pass


def plan_texts(files):
    """The text of each readable plan file."""
    for p in files:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                yield f.read()
        except OSError:
            continue


def budget_kind(files, plans, override=None, *, check_only=False):
    if override:
        return override
    areas = {p.split("/")[1] for p in files}
    default = "sim" if "sim" in areas else "logic" if "app" in areas else "tooling"
    # The board only needs refusals. Other defaults can't trigger the guard.
    if check_only and default != "tooling":
        return
    body = "\n".join(plan_texts(p for p in plans if not p.endswith("-check.md")))
    if match := re.search(r"^Budget:[ \t]+(\w+)[ \t]*$", body, re.M):
        kind = match[1].lower()
        if kind not in KINDS and kind != "tooling":
            raise PlanError(f"Unknown plan budget {kind!r}. Choose from {', '.join(KINDS)}, tooling.")
        return kind
    if default == "tooling":
        for line in body.splitlines():
            if GAME_RUN.search(line) and not NO_GAME_RUN.search(line):
                raise PlanError(f'Tooling forbids game runs. Plan says "{line.strip()}". '
                                'Pass --kind logic or add a Budget: logic line to the plan.')
    return default
