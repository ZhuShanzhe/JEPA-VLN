"""Install on navigation agents that can bind and submit original observations."""

REQUIRED = ("_store_relook_hint", "_hint_pool", "_bind_source_bundle",
            "_attach_exact_route_frame", "_handoff_retained_frame")


def enable(agent):
    """Return missing interfaces. Keep incompatible agents completely unchanged."""
    missing = [key for key in REQUIRED if not callable(getattr(agent, key, None))]
    if missing:
        return missing
    from repeated_review import install
    install(agent)
    return []
