"""AI Document Probe package for PII detection, quality scoring, and domain risk checks."""

from docforge.probe.analyzer import run_full_probe
from docforge.probe.pii import probe_pii
from docforge.probe.quality import probe_quality
from docforge.probe.risk import probe_risks

__all__ = [
    "probe_pii",
    "probe_quality",
    "probe_risks",
    "run_full_probe",
]
