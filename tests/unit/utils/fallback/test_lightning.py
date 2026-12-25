from __future__ import annotations

from types import ModuleType

import pytest
from coola.utils.imports import MissingPackageError

from xainam.utils.fallback.lightning import lightning

####################################
#     Tests for fake lightning     #
####################################


def test_lightning_is_module() -> None:
    assert isinstance(lightning, ModuleType)


@pytest.mark.parametrize("name", ["LightningModule", "Trainer", "seed_everything"])
def test_lightning_attribute_raises(name: str) -> None:
    with pytest.raises(MissingPackageError, match=r"'lightning' package is required"):
        getattr(lightning, name)()
