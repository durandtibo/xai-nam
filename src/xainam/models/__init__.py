r"""Contain the additive models."""

from __future__ import annotations

__all__ = [
    "ANOVATPNN",
    "GPNAM",
    "HONAM",
    "NAM",
    "NATT",
    "NBM",
    "NODEGAM",
    "SPAM",
    "AdditiveModel",
    "AdditiveOutput",
    "BayesNAM",
    "Block",
    "DNAMite",
    "Ensemble",
    "FeatureTerms",
    "GrandSlamin",
    "MultitaskNAM",
    "SplineNAM",
    "TimeNAM",
    "block_from_config",
    "block_to_config",
    "register_block",
]

from xainam.models.additive import AdditiveModel
from xainam.models.anova_tpnn import ANOVATPNN
from xainam.models.base import AdditiveOutput
from xainam.models.bayes_nam import BayesNAM
from xainam.models.blocks import Block, FeatureTerms
from xainam.models.dnamite import DNAMite
from xainam.models.ensemble import Ensemble
from xainam.models.gp_nam import GPNAM
from xainam.models.grand_slamin import GrandSlamin
from xainam.models.honam import HONAM
from xainam.models.nam import NAM, MultitaskNAM
from xainam.models.natt import NATT
from xainam.models.nbm import NBM
from xainam.models.node_gam import NODEGAM
from xainam.models.registry import block_from_config, block_to_config, register_block
from xainam.models.spam import SPAM
from xainam.models.spline_nam import SplineNAM
from xainam.models.time_nam import TimeNAM
