"""Shared pytest configuration for the UncertainSCI test suite.

Every test runs with the global ``numpy.random`` and ``random`` states seeded. The seed is taken
from the ``UNCERTAINSCI_TEST_SEED`` environment variable when it is set, and is otherwise drawn
fresh for each test. When a test fails, the seed and a command that reproduces the failure are
added to the failure report.
"""

import os
import random
import secrets

import numpy as np
import pytest

SEED_ENV_VAR = "UNCERTAINSCI_TEST_SEED"
_SEED_KEY = pytest.StashKey[int]()


def _test_seed():
    """Returns the seed from SEED_ENV_VAR if set, otherwise a fresh random 32-bit seed."""
    value = os.environ.get(SEED_ENV_VAR)
    if value:
        # np.random.seed requires 0 <= seed < 2**32.
        return int(value, 0)
    return secrets.randbits(32)


@pytest.fixture(autouse=True)
def _seed_global_rngs(request):
    """Seeds the global random number generators before each test."""
    seed = _test_seed()
    request.node.stash[_SEED_KEY] = seed
    np.random.seed(seed)
    random.seed(seed)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Adds the random seed to the report of a failed test."""
    outcome = yield
    report = outcome.get_result()
    seed = item.stash.get(_SEED_KEY, None)
    if report.failed and seed is not None:
        report.sections.append(
            ("random seed", f"Reproduce with: {SEED_ENV_VAR}={seed} pytest '{item.nodeid}'")
        )
