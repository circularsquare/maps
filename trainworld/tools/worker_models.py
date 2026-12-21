"""Model names shared by briefs, workers and audits."""

MODELS = {
    "codex": {"astra": "gpt-6.3-astra"},
    "gemini": {
        "neon": "gemini-4-neon-medium",
        "carbon": "gemini-4-carbon-medium",
        "hydrogen": "gemini-4-hydrogen-medium",
        "helium": "gemini-helium-xhigh",
    },
    "claude": {"opus": "opus", "sonnet": "sonnet", "fable": "claude-fable-5-2"},
}

# The Agent tool takes short names even where the Claude CLI needs a full id.
BUILDER_NAMES = {model: name for name, model in MODELS["claude"].items()}


def cli_model(name):
    return next((models[name] for models in MODELS.values() if name in models), name)


def worker_model(name):
    model = cli_model(name)
    return BUILDER_NAMES.get(model, model)


def is_builder(name):
    return worker_model(name) in MODELS["claude"]


def checker(builder_model):
    return MODELS["claude"]["opus"] if worker_model(builder_model).startswith("gemini") else MODELS["gemini"]["neon"]
