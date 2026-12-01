"""Central path configuration.

Set LORASHIELD_ROOT to point at the repository root (or a directory holding
data/, prompts/, log/, metrics.csv). Defaults to the repo root.
"""
import os

ROOT = os.environ.get(
    "LORASHIELD_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)


def p(*parts: str) -> str:
    """Join parts onto the configured root."""
    return os.path.join(ROOT, *parts)
