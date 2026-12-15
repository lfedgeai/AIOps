"""Scoring for the SHAS evaluation framework.

The design lives in config/ and the instrument lives here. Nothing in this
package implements the architecture; it reads a containment ledger emitted by
whatever does, and it says where each case landed on the two ladders.

See docs/papers/scope-history-evaluation.md for what the numbers mean and
docs/evaluation/ledger-schema.md for the ledger contract.
"""

from .levels import EGRESS, INTEGRITY, egress_ok, is_contained  # noqa: F401
from .registry import Design, RegistryError, load  # noqa: F401

__version__ = "0.1.0"
