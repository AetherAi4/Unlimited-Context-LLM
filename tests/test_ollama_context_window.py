# aether-context (Unlimited Context)
# Copyright (c) 2026 Aether AI
# SPDX-License-Identifier: Apache-2.0
"""The Ollama wrapper budgets for the window Ollama actually runs, and pins it via num_ctx.

Regression: a model advertising a huge maximum (``model_info.*context_length`` = 1,048,576)
made the engine budget for 1M tokens while Ollama ran its small default window, so the engine
never spilled and Ollama silently truncated the prompt. Also covers the ``think`` field.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from aether_context.local_llm import DEFAULT_CONTEXT_WINDOW, OllamaLLM

_HUGE = 1_048_576


class _RecordingHandler(BaseHTTPRequestHandler):
    show_body: dict = {}
    chat_bodies: list = []

    def log_message(self, *_args: object) -> None:
        pass

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def _send(self, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        req = self._read_json()
        if self.path == "/api/show":
            self._send(type(self).show_body)
        elif self.path == "/api/chat":
            type(self).chat_bodies.append(req)
            self._send({"message": {"role": "assistant", "content": "ok"}, "done": True})
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture
def ollama_stub():
    """Yield (host, handler_cls); tests set ``show_body`` and read ``chat_bodies``."""
    handler = type("H", (_RecordingHandler,), {"show_body": {}, "chat_bodies": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", handler
    finally:
        server.shutdown()
        server.server_close()


def _sent(handler) -> dict:
    assert handler.chat_bodies, "no /api/chat request was made"
    return handler.chat_bodies[-1]


# -- metadata parsing --------------------------------------------------------------------
def test_advertised_maximum_is_capped_not_trusted():
    body = {"model_info": {"qwen4exp.context_length": _HUGE}}
    assert OllamaLLM._extract_context_length(body) == DEFAULT_CONTEXT_WINDOW


def test_small_advertised_window_is_kept():
    body = {"model_info": {"llama.context_length": 4096}}
    assert OllamaLLM._extract_context_length(body) == 4096


def test_modelfile_num_ctx_wins_over_advertised_maximum():
    body = {"model_info": {"qwen4exp.context_length": _HUGE}, "parameters": "num_ctx 32768\ntop_k 20"}
    assert OllamaLLM._extract_context_length(body) == 32768


# -- what actually goes over the wire ---------------------------------------------------
def test_probed_window_is_sent_as_num_ctx(ollama_stub):
    host, handler = ollama_stub
    handler.show_body = {"model_info": {"qwen4exp.context_length": _HUGE}}
    m = OllamaLLM("big", host=host)
    list(m.generate("hi"))
    assert m.context_window == DEFAULT_CONTEXT_WINDOW
    assert _sent(handler)["options"]["num_ctx"] == m.context_window


def test_explicit_window_is_sent_as_num_ctx(ollama_stub):
    host, handler = ollama_stub
    handler.show_body = {"model_info": {"qwen4exp.context_length": _HUGE}}
    m = OllamaLLM("big", host=host, context_window=32768)
    list(m.generate("hi"))
    assert m.context_window == 32768
    assert _sent(handler)["options"]["num_ctx"] == 32768


def test_model_options_num_ctx_sets_the_window(ollama_stub):
    host, handler = ollama_stub
    m = OllamaLLM("big", host=host, model_options={"num_ctx": 16384, "temperature": 0.2})
    list(m.generate("hi"))
    assert m.context_window == 16384
    opts = _sent(handler)["options"]
    assert opts["num_ctx"] == 16384 and opts["temperature"] == 0.2


def test_think_is_omitted_by_default(ollama_stub):
    host, handler = ollama_stub
    list(OllamaLLM("m", host=host, context_window=8192).generate("hi"))
    assert "think" not in _sent(handler)


def test_think_kwarg_is_a_top_level_field(ollama_stub):
    host, handler = ollama_stub
    list(OllamaLLM("m", host=host, context_window=8192, think="low").generate("hi"))
    sent = _sent(handler)
    assert sent["think"] == "low"
    assert "think" not in sent["options"]


def test_think_in_model_options_is_lifted_out_of_options(ollama_stub):
    host, handler = ollama_stub
    list(OllamaLLM("m", host=host, context_window=8192, model_options={"think": False}).generate("hi"))
    sent = _sent(handler)
    assert sent["think"] is False
    assert "think" not in sent["options"]
