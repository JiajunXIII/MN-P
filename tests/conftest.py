"""Keep tests that fit data, update parameters or restore training state opt-in."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--with-fitting",
        action="store_true",
        default=False,
        help="Also run synthetic optimizer, recovery, normalization and PCA fitting tests",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--with-fitting"):
        return
    skip = pytest.mark.skip(reason="Fitting or optimizer test requires --with-fitting")
    for item in items:
        if item.get_closest_marker("fitting") is not None:
            item.add_marker(skip)
