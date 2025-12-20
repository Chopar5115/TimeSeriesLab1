"""
Пакет модулей этапов анализа временных рядов.
"""

from .stage1_preprocessing import stage1
from .stage2_features import stage2
from .stage3_forecasting import stage3
from .stage4_validation import stage4
from .stage5_models import stage5
from .stage6_diagnostics import stage6
from .stage7_evaluation import stage7
from .stage9_conclusions import stage9

__all__ = [
    "stage1",
    "stage2",
    "stage3",
    "stage4",
    "stage5",
    "stage6",
    "stage7",
    "stage9",
]

