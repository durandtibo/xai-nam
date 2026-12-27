from __future__ import annotations

import os

import pytest
from coola.testing.marks import requires
from coola.utils.imports import module_available

from xainam.utils.imports import (
    is_matplotlib_available,
    is_polars_available,
    is_pyarrow_available,
)

if is_matplotlib_available():
    import matplotlib as mpl

    # The tests never open a window.
    mpl.use("Agg")

pytest_plugins = ["coola.testing.fixtures"]

matplotlib_available, matplotlib_not_available = requires(is_matplotlib_available(), "matplotlib")
polars_available, polars_not_available = requires(is_polars_available(), "polars")
pandas_available, pandas_not_available = requires(module_available("pandas"), "pandas")
pyarrow_available, pyarrow_not_available = requires(is_pyarrow_available(), "pyarrow")
sklearn_available, sklearn_not_available = requires(module_available("sklearn"), "scikit-learn")

# The tests that download the real datasets, which need the network.
downloads_enabled = pytest.mark.skipif(
    not os.environ.get("XAINAM_TEST_DOWNLOADS"), reason="set XAINAM_TEST_DOWNLOADS=1 to download"
)
