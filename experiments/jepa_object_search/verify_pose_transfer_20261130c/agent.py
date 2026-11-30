"""Optional integrated research agent; the original comparison entrypoint remains selectable."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/d) for d in ("opening_memory_20261130c","report_reverify_20261130c")]
from opening_agent import OpeningMemoryMixin
from reverify_agent import ReverifiedSearchAgent
from view_agent import VerificationViewMixin


class OpeningAndVerificationAgent(OpeningMemoryMixin,VerificationViewMixin,ReverifiedSearchAgent):
    """Pass remembered openings to exploration and verify uncertain claims before the native report."""
