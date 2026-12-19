"""transferclock: transfer a bulk-trained age clock to single-cell cohorts (person level, calibrated)."""
from .core import SourceClock, detected, log_cpm, person_test, pseudobulk, residualise  # noqa: F401
from .gtex import read_gtex  # noqa: F401

__version__ = "0.1.0"
