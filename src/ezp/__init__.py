"""Period finding for irregular, multi-band light curves."""

from ezp.api import find_period, find_periods
from ezp.lightcurve import LightCurve
from ezp.nested import find_periods_nested
from ezp.presets import PRESETS
from ezp.result import Candidate, PeriodResult

__all__ = ["Candidate", "LightCurve", "PRESETS", "PeriodResult", "find_period", "find_periods", "find_periods_nested"]
__version__ = "0.0.1"
