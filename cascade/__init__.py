"""Stage 3 (Iterate): entropy cascade routing with real local models."""
# On this conda/macOS setup, importing scikit-learn before torch segfaults the first torch op
# (two OpenMP runtimes). Import torch first whenever the package is used.
try:
    import torch  # noqa: F401
except ImportError:
    pass
