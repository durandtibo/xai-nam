from __future__ import annotations

from coola.testing.marks import requires

from xainam.utils.imports import (
    is_lightning_available,
    is_matplotlib_available,
    is_sklearn_available,
)

pytest_plugins = ["coola.testing.fixtures"]

lightning_available, lightning_not_available = requires(is_lightning_available(), "lightning")
matplotlib_available, matplotlib_not_available = requires(is_matplotlib_available(), "matplotlib")
sklearn_available, sklearn_not_available = requires(is_sklearn_available(), "scikit-learn")
