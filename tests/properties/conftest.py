from __future__ import annotations

import os

from hypothesis import settings

# The same examples on every run of the CI, with the blob to replay a failure.
settings.register_profile("ci", derandomize=True, deadline=None, print_blob=True)
settings.register_profile("dev", deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))
