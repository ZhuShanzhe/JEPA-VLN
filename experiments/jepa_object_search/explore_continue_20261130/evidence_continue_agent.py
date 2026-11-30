"""Entrypoints keep the native REPORT action and use the conservative online shadow ledger."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"report_evidence_20261130"))
from conservative_agent import StationEvidenceAgent, NativeStationEvidenceAgent
from continue_agent import ContinueSearchMixin


class ContinuedSearchAgent(ContinueSearchMixin, StationEvidenceAgent):
    """Aligned local waypoint execution plus bounded, progress-dependent continuation."""


class NativeContinuedSearchAgent(ContinueSearchMixin, NativeStationEvidenceAgent):
    """Native original target and motion policy plus the same finish/coverage extension."""
