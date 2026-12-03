"""
CORGI - Cauchy-cOmbined Relational Graph Inference of gene regulatory networks
(formerly MultiGCN). Many GRN algorithms, a relational graph autoencoder over
their networks, and an ACAT (Cauchy) combination of everything.

Torch is imported lazily. The registry, loaders, topology, fusion and metrics
modules all work without it, so the algorithm catalogue can be inspected and the
data layer tested on machines with no PyTorch/PyG install.
"""
from .config import Config
from .registry import ALGORITHMS, AlgorithmSpec, Runtime, by_family, by_runtime

__version__ = "0.1.0"
__all__ = ["Corgi", "infer_grn", "run_algorithms", "reconstruct", "combine",
           "save_reconstructions", "load_reconstructions", "Config", "ALGORITHMS", "AlgorithmSpec",
           "Runtime", "by_family", "by_runtime"]


def __getattr__(name):
    if name in ("run_algorithms", "reconstruct", "combine", "save_reconstructions",
                "load_reconstructions"):
        from . import steps
        return getattr(steps, name)
    if name == "infer_grn":
        from .api import infer_grn as _f
        return _f
    if name in ("Corgi", "MultiGCN"):            # MultiGCN: the old name, kept for old scripts
        from .pipeline import Corgi as _M
        return _M
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
