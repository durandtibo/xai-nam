from __future__ import annotations

from coola.testing.marks import requires
from coola.utils.imports import is_numpy_available, is_polars_available, module_available

from xainam.utils.imports import is_matplotlib_available

if is_matplotlib_available():
    import matplotlib as mpl

    # The tests never open a window.
    mpl.use("Agg")

pytest_plugins = ["coola.testing.fixtures"]

matplotlib_available, matplotlib_not_available = requires(is_matplotlib_available(), "matplotlib")
numpy_available, numpy_not_available = requires(is_numpy_available(), "numpy")
polars_available, polars_not_available = requires(is_polars_available(), "polars")
sklearn_available, sklearn_not_available = requires(module_available("sklearn"), "scikit-learn")
xaidata_available, xaidata_not_available = requires(module_available("xaidata"), "xaidata")
