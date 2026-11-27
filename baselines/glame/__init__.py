"""GLAME baseline (DGL loaded lazily — see ``_lazy_import``)."""

from .glame_hparams import GLAMEHyperParams

_LAZY_EXPORTS = {
    "apply_glame_to_model": (".glame_main", "apply_glame_to_model"),
    "GNN": (".gnn", "GNN"),
    "build_graph_from_triples": (".build_graph", "build_graph_from_triples"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(module_path, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["GLAMEHyperParams", "apply_glame_to_model", "GNN", "build_graph_from_triples"]
