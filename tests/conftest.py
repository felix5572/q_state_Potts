def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: integration tests (~minutes), require `pytest -m slow` to run",
    )


def pytest_collection_modifyitems(config, items):
    """Auto-skip @pytest.mark.slow unless `-m slow` was passed."""
    markexpr = config.getoption("-m", default="")
    if "slow" in markexpr:
        return
    import pytest
    skip_slow = pytest.mark.skip(reason="slow test (use `pytest -m slow`)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
