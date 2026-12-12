"""ReceiptCheck: catch AI agents that claim success their own tool results contradict."""
from .check import Finding, Receipt, Report, check, check_file
from .trace import Step, Trace, load

__all__ = ["check", "check_file", "load", "Report", "Finding", "Receipt", "Trace", "Step"]
__version__ = "0.1.0"
