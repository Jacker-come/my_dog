"""M3 version flags for the shared training CLI."""


def _configure(cfg, *, transfer, balance, v31, v30, v29, v28, v25, policy_only):
    if v31:
        from .versions.precision_v31 import configure_v31
        configure_v31(cfg.env)
        cfg.agent.actor.distribution_cfg["init_std"] = .08
        # Action terms clamp executed motor targets to deployment limits while
        # rewards/observations keep the unclipped policy intent for learning.
        cfg.agent.clip_actions = None
        return
    if transfer:
        from .training.transfer import configure_transfer
        configure_transfer(cfg.env)
    if balance:
        from .training.balance import configure_balance
        configure_balance(cfg.env)
    if v28:
        from .versions.precision_v28 import configure_v28
        if v30:
            from .versions.precision_v30 import configure_v30
            configure_v30(cfg.env)
        elif v29:
            from .versions.precision_v29 import configure_v29
            configure_v29(cfg.env)
        else:
            configure_v28(cfg.env)
        cfg.agent.actor.distribution_cfg["init_std"] = .05
    elif v25:
        from .versions.precision_v25 import configure_v25
        configure_v25(cfg.env)
        cfg.agent.actor.distribution_cfg["init_std"] = .055
    elif policy_only:
        from .training.policy_training import configure_policy_training
        configure_policy_training(cfg.env)


def prepare_training(task, argv):
    """Strip M3-only flags and return the remaining arguments plus config hook."""
    args = list(argv)
    v31 = "--m3-v31" in args
    if v31:
        if task != "M3-Precision":
            raise SystemExit("--m3-v31 requires M3-Precision")
        conflicts = {"--m3-v30", "--m3-v29", "--m3-v28", "--m3-v25",
                     "--m3-policy-only", "--m3-balance", "--m3-transfer"}
        if conflicts.intersection(args):
            raise SystemExit("--m3-v31 is a standalone M3-Precision training mode")
        args.remove("--m3-v31")
    v30 = "--m3-v30" in args
    if v30:
        if {"--m3-v28", "--m3-v29"}.intersection(args):
            raise SystemExit("Choose one M3 training version")
        args[args.index("--m3-v30")] = "--m3-v28"
    v29 = "--m3-v29" in args
    if v29:
        if "--m3-v28" in args:
            raise SystemExit("Choose one M3 training version")
        args[args.index("--m3-v29")] = "--m3-v28"
    v28 = "--m3-v28" in args
    if v28:
        if "--m3-v25" in args:
            raise SystemExit("Choose one M3 training version")
        args[args.index("--m3-v28")] = "--m3-v25"
    v25 = "--m3-v25" in args
    if v25:
        if task != "M3-Precision" or "--m3-policy-only" in args:
            raise SystemExit("--m3-v25 requires M3-Precision and includes policy-only training")
        args[args.index("--m3-v25")] = "--m3-policy-only"
    policy_only = "--m3-policy-only" in args
    if policy_only:
        if task != "M3-Precision" or {"--m3-balance", "--m3-transfer"}.intersection(args):
            raise SystemExit("--m3-policy-only is a standalone M3-Precision training mode")
        args.remove("--m3-policy-only")
    balance = "--m3-balance" in args
    if balance:
        if task != "M3-Precision" or "--m3-transfer" in args:
            raise SystemExit("--m3-balance requires M3-Precision and includes transfer")
        args.remove("--m3-balance")
    transfer = "--m3-transfer" in args
    if transfer:
        if task != "M3-Precision":
            raise SystemExit("--m3-transfer requires M3-Precision")
        args.remove("--m3-transfer")

    def configure(cfg):
        _configure(cfg, transfer=transfer, balance=balance, v31=v31, v30=v30, v29=v29,
                   v28=v28, v25=v25, policy_only=policy_only)

    return args, configure
