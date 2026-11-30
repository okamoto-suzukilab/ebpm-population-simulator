"""Capture evidence actually consumed by the legacy chatbot without product edits."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from openai.resources.chat.completions import Completions
from openai.resources.embeddings import Embeddings

HANDLER_IMPORTS = (
    ("pca_structured_chat", "build_pca_capability_handlers"),
    ("impact_structured_chat", "build_impact_capability_handlers"),
    ("twodmap_structured_chat", "build_twodmap_capability_handlers"),
    ("simulation_structured_chat", "build_simulation_capability_handlers"),
    ("overview_structured_chat", "build_overview_capability_handlers"),
    ("summary_structured_chat", "build_summary_capability_handlers"),
    ("answer.pipeline", "build_simulation_capability_handlers"),
    ("planner.summary_capabilities", "build_overview_capability_handlers"),
    ("planner.summary_capabilities", "build_impact_capability_handlers"),
    ("planner.summary_capabilities", "build_twodmap_capability_handlers"),
    ("planner.summary_capabilities", "build_simulation_capability_handlers"),
)


class EvidenceCapture:
    def __init__(self) -> None:
        self.names: list[str] = []
        self.contexts: list[str] = []

    def wrap_handlers(self, builder):
        def wrapped(*args, **kwargs):
            handlers = builder(*args, **kwargs)
            if not isinstance(handlers, Mapping):
                raise TypeError("capability builder must return a mapping")
            result = {}
            for name, handler in handlers.items():
                def record(arguments, *, _name=name, _handler=handler):
                    output = _handler(arguments)
                    self.names.append(_name)
                    self.contexts.append(json.dumps(output, ensure_ascii=False, default=str))
                    return output
                result[name] = record
            return result
        return wrapped

    def wrap_search(self, search):
        def wrapped(*args, **kwargs):
            hits = search(*args, **kwargs)
            for hit in hits:
                source = str(hit.get("source", ""))
                self.names.append(source)
                self.contexts.append(str(hit.get("text", "")))
            return hits
        return wrapped


@contextmanager
def capture_legacy_evidence():
    capture = EvidenceCapture()
    with ExitStack() as stack:
        for module_name, attribute in HANDLER_IMPORTS:
            module = importlib.import_module(f"app.services.chatbot.{module_name}")
            builder = getattr(module, attribute)
            stack.enter_context(patch.object(module, attribute, capture.wrap_handlers(builder)))
        chat = importlib.import_module("app.services.chatbot.chat")
        stack.enter_context(patch.object(chat, "_search", capture.wrap_search(chat._search)))
        yield capture


@contextmanager
def capture_agent_evidence():
    """Capture only successful agent tool outputs in the serial evaluation runner."""
    from app.services.chatbot.agent.tools import ToolDispatcher

    capture = EvidenceCapture()
    original = ToolDispatcher.dispatch

    def recorded(self, name, arguments):
        result = original(self, name, arguments)
        if "data" in result:
            if name == "search_manual":
                for hit in result["data"]:
                    capture.names.append(str(hit.get("source", "")))
                    capture.contexts.append(str(hit.get("text", "")))
            else:
                capture.names.append(name)
                capture.contexts.append(json.dumps(result["data"], ensure_ascii=False, default=str))
        return result

    with patch.object(ToolDispatcher, "dispatch", recorded):
        yield capture


@contextmanager
def capture_openai_usage(model_override: str | None = None):
    """Record product API usage while the single-threaded legacy answer runs."""
    records: list[dict] = []
    original_chat = Completions.create
    original_embedding = Embeddings.create

    def chat_create(self, *args, **kwargs):
        if model_override and kwargs.get("model") in {"gpt-4o-mini", "gpt-4.1-mini"}:
            kwargs = {**kwargs, "model": model_override}
        response = original_chat(self, *args, **kwargs)
        usage = getattr(response, "usage", None)
        records.append({
            "model": kwargs.get("model"), "kind": "chat",
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
        })
        return response

    def embedding_create(self, *args, **kwargs):
        response = original_embedding(self, *args, **kwargs)
        usage = getattr(response, "usage", None)
        records.append({
            "model": kwargs.get("model"), "kind": "embedding",
            "input_tokens": getattr(usage, "total_tokens", None), "output_tokens": 0,
        })
        return response

    with patch.object(Completions, "create", chat_create), patch.object(
        Embeddings, "create", embedding_create
    ):
        yield records
