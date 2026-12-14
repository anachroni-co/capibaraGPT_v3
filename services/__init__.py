"""Optional services are imported only when explicitly requested."""
from importlib import import_module

__version__ = "3.3.0"
_TTS = ("CapibaraTextToSpeech", "CapibaraTTSService")
_AUTOMATION = ("CapibaraN8nAutomationService", "WorkflowBuilder", "AgentExecutor",
               "E2bSandboxManager", "create_automation_service")
__all__ = list(_TTS)


def __getattr__(name):
    if name in _TTS:
        value = getattr(import_module(".tts", __name__), name)
    elif name == "N8N_AUTOMATION_AVAILABLE" or name in _AUTOMATION:
        try:
            module = import_module(".automation", __name__)
            values = {key: getattr(module, key) for key in _AUTOMATION}
        except Exception:
            if name == "N8N_AUTOMATION_AVAILABLE":
                return False
            raise AttributeError(name) from None
        globals().update(values)
        globals()["N8N_AUTOMATION_AVAILABLE"] = True
        __all__.extend(key for key in (*_AUTOMATION, "N8N_AUTOMATION_AVAILABLE") if key not in __all__)
        return globals()[name]
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
