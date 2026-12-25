r"""Contain the additive models."""

from __future__ import annotations

__all__ = [
    "ANOVATPNN",
    "GPNAM",
    "HONAM",
    "NA2M",
    "NAM",
    "NATT",
    "NB2M",
    "NBM",
    "NODEGAM",
    "SPAM",
    "AdditiveModel",
    "AdditiveOutput",
    "BaseAdditiveModel",
    "BayesNAM",
    "DNAMite",
    "EviNAM",
    "FeatureTerms",
    "GrandSlamin",
    "MultitaskNAM",
    "SplineNAM",
    "TermBlock",
    "TimeNAM",
]

from xainam.models.additive import AdditiveModel
from xainam.models.anova_tpnn import ANOVATPNN
from xainam.models.base import AdditiveOutput, BaseAdditiveModel
from xainam.models.bayes_nam import BayesNAM
from xainam.models.blocks import FeatureTerms, TermBlock
from xainam.models.dnamite import DNAMite
from xainam.models.evinam import EviNAM
from xainam.models.gp_nam import GPNAM
from xainam.models.grand_slamin import GrandSlamin
from xainam.models.honam import HONAM
from xainam.models.na2m import NA2M
from xainam.models.nam import NAM, MultitaskNAM
from xainam.models.natt import NATT
from xainam.models.nbm import NB2M, NBM
from xainam.models.node_gam import NODEGAM
from xainam.models.spam import SPAM
from xainam.models.spline_nam import SplineNAM
from xainam.models.time_nam import TimeNAM
