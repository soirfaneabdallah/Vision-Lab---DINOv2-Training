"""Public API historique du package outils, chargée à la demande.

Le chargement différé évite d'importer TensorFlow et les dépendances de notebooks
lorsqu'un script n'utilise que les nouveaux utilitaires PyTorch/YOLO.
"""

__all__ = [
    "Load_data",
    "compare_models",
    "evaluation",
    "plot_result",
    "concat_datasets",
    "select_data",
    "JEPAMaskingConfig",
    "JEPAMaskGenerator",
    "IJEPADataGenerator",
]


def __getattr__(name):
    if name == "Load_data":
        from .data_loader import Load_data
        return Load_data
    if name in {"compare_models", "evaluation", "plot_result", "concat_datasets", "select_data"}:
        from importlib import import_module
        evaluation_module = import_module(".evaluation", __name__)
        return getattr(evaluation_module, name)
    if name in {"JEPAMaskingConfig", "JEPAMaskGenerator", "IJEPADataGenerator"}:
        from importlib import import_module
        ijepa_module = import_module(".ijepa", __name__)
        return getattr(ijepa_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
