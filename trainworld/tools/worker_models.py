"""Model names shared by briefs, workers and audits."""

MODELS = {
    "codex": {"astra": "gpt-6.3-astra"},
    "gemini": {
        "neon": "gemini-4-neon-medium",
        "carbon": "gemini-4-carbon-medium",
        "hydrogen": "gemini-4-hydrogen-medium",
        "helium": "gemini-helium-xhigh",
    },
    "claude": {"opus": "claude-opus-5-6", "sonnet": "sonnet", "fable": "claude-fable-5-2"},
}

# Anita, 12-22: "lets do everything on medium since we do have fallbacks / reviews". A flag on the run overrides it.
CLAUDE_EFFORT = {"opus": "medium"}

# The Agent tool takes short names even where the Claude CLI needs a full id.
BUILDER_NAMES = {model: name for name, model in MODELS["claude"].items()}


def cli_model(name):
    return next((models[name] for models in MODELS.values() if name in models), name)


def worker_model(name):
    model = cli_model(name)
    return BUILDER_NAMES.get(model, model)


def claude_effort(name):
    return CLAUDE_EFFORT.get(worker_model(name), "")


def is_builder(name):
    return worker_model(name) in MODELS["claude"]


def display_name(model):
    return next((name.title() for models in MODELS.values() for name, value in models.items() if value == model), model)


def code_model(files, tests):
    production = {entry.partition("#")[0] for entry in files if not entry.startswith("trainworld/checks/")} - set(tests)
    return "neon" if production and all(p.startswith("trainworld/sim/") for p in production) else "astra"


def checker(builder_model):
    return MODELS["claude"]["opus"] if worker_model(builder_model).startswith("gemini") else MODELS["gemini"]["neon"]
