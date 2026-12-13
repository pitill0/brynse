from contextlib import ExitStack

import pytest

from brynse.experimental_profile import ExperimentalProfile, use_experimental_profile


class Experiment:
    def __init__(self, stack):
        self.stack = stack
        self.settings = {}

    @property
    def profile(self):
        return ExperimentalProfile(settings=self.settings)

    def set(self, key, value):
        self.settings[key] = value
        self.stack.enter_context(use_experimental_profile(self.profile))

    def unset(self, key, raising=False):
        self.settings.pop(key, None)
        self.stack.enter_context(use_experimental_profile(self.profile))


@pytest.fixture
def experiment():
    with ExitStack() as stack:
        yield Experiment(stack)
