"""Select only the requested M3 training recipe."""
from importlib import import_module

RECIPES = {"--m3-v31":31, "--m3-v32":32, "--m3-v33":33, "--m3-v34":34, "--m3-v35":35}


def prepare_training(task, argv):
    args = list(argv)
    flags = [key for key in args if key.startswith("--m3-")]
    if len(flags)>1 or (flags and flags[0] not in RECIPES):
        raise SystemExit("Choose one of " + ", ".join(RECIPES))
    if not flags:
        return args, lambda cfg: None
    flag = flags[0]
    if task != "M3-Precision":
        raise SystemExit(f"{flag} requires M3-Precision")
    args.remove(flag)
    version = RECIPES[flag]

    def configure(cfg):
        from .versions.builder import build
        spec = import_module(f".versions.precision_v{version}", __package__).recipe()
        build(cfg.env,spec)
        cfg.agent.actor.distribution_cfg["init_std"] = spec.std
        cfg.agent.clip_actions = None

    def factory():
        from ..env.task import make_env
        return make_env(hybrid=True,stairs=True,blind=True,base_only=True)
    configure.env_factory = factory
    return args, configure
