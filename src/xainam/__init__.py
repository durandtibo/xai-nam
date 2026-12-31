r"""Root package of xai-nam, a PyTorch implementation of Neural Additive
Models (NAMs).

The package is organized in the following subpackages:

- ``models``: the additive models.
- ``nn`` and ``shapes``: the layers and the subnetworks of the models.
- ``data``: the scaling of the features, the missing indicator method,
  survival data and synthetic data.
- ``tasks``: what a model predicts and the loss that trains it.
- ``penalties`` and ``metrics``: what is added to the loss and how
  the model is evaluated.
- ``interactions``: the screening and selection of pairs of features.
- ``training``: the ``fit`` loop, ensembles, pruning and the
  staged training of GAMI-Net.
- ``explain`` and ``plot``: the shape curves, feature and group
  importance, purification of the pairs, PatternGAM and the Laplace
  approximation.
- ``testing``: the checks that the loss of a module decreases.
- ``utils``: shared helpers.

Example:
    ```pycon
    >>> import xainam
    >>> xainam.__version__
    '...'

    ```
"""

from __future__ import annotations

__all__ = ["__version__"]

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # The source is used without being installed (vendored copy, ``PYTHONPATH``).
    __version__ = "0.0.0+unknown"
