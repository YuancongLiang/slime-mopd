"""Opt-in timing hooks for P0 subprocesses only."""

import os

if os.getenv("P0_SERVER_TIMES") or os.getenv("P0_METRICS"):
    import p0_hooks

    p0_hooks.install()
