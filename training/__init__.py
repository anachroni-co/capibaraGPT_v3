"""Training exports are lazy so HPC bootstrap does not initialize ML runtimes."""
from importlib import import_module

_GROUPS = {
    "unified_consensus": ("UNIFIED_AVAILABLE", "UnifiedConsensusStrategy", "ConsensusConfig"),
    "enhanced_hf_consensus_strategy": ("HF_CONSENSUS_AVAILABLE", "EnhancedHFConsensusStrategy", "ServerlessExpertConfig"),
    "meta_consensus_system": ("META_CONSENSUS_AVAILABLE", "MetaConsensusSystem", "MetaConsensusConfig", "create_meta_consensus_system"),
}
__all__ = [name for group in _GROUPS.values() for name in group]


def __getattr__(name):
    for module, group in _GROUPS.items():
        if name not in group:
            continue
        try:
            loaded = import_module("." + module, __name__)
        except ImportError:
            values = {key: None for key in group[1:]}
            values[group[0]] = False
        else:
            values = {key: getattr(loaded, key) for key in group[1:]}
            values[group[0]] = True
        globals().update(values)
        return values[name]
    raise AttributeError(name)
