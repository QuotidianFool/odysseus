"""A scheduled LLM task whose model request fails must not be recorded as a success."""
import asyncio
import json
from types import SimpleNamespace

import src.task_scheduler as ts
from src.task_scheduler import TaskScheduler, _sse_error_message

LLAMA_400 = (
    "event: error\ndata: "
    + json.dumps({"error": "request (80023 tokens) exceeds the available context size (65536 tokens)", "status": 400})
    + "\n\n"
)


def test_sse_error_message_reads_status_and_text():
    assert _sse_error_message(LLAMA_400).startswith("HTTP 400: request (80023 tokens) exceeds")
    nested = "event: error\ndata: " + json.dumps({"error": {"message": "timed out"}}) + "\n\n"
    assert _sse_error_message(nested) == "timed out"


def _run_with_stream(monkeypatch, chunks):
    async def fake_stream(*args, **kwargs):
        for chunk in chunks:
            yield chunk

    async def no_wait(*args, **kwargs):
        return None

    async def grace_must_not_run(*args, **kwargs):
        raise AssertionError("grace summary called after a failed model request")

    class _DB:
        def close(self):
            pass

    monkeypatch.setattr(ts, "_require_task_owner", lambda owner: None)
    monkeypatch.setattr("src.agent_loop.stream_agent_loop", fake_stream)
    monkeypatch.setattr("core.database.SessionLocal", lambda: _DB())
    monkeypatch.setattr("src.endpoint_resolver.resolve_owner_registered_endpoint", lambda *a, **k: object())
    monkeypatch.setattr("src.endpoint_resolver.resolve_endpoint_runtime", lambda *a, **k: ("http://m/v1", ""))
    monkeypatch.setattr("src.interactive_gate.wait_for_interactive_quiet", no_wait)
    monkeypatch.setattr("src.task_endpoint.resolve_task_candidates", lambda **k: [None])
    monkeypatch.setattr("src.task_endpoint.task_llm_call_async", grace_must_not_run)
    monkeypatch.setattr(
        "src.agent_runtime.authority.restore_task_authority",
        lambda *a, **k: SimpleNamespace(workspace=""),
    )

    scheduler = TaskScheduler(session_manager=None)
    scheduler._last_llm_error = None
    task = SimpleNamespace(owner="gldy", prompt="watch pages", name="Watch", max_steps=5,
                           request_authority_json=None, task_type="llm", action=None)

    result = asyncio.run(scheduler._run_agent_loop("http://m/v1/chat/completions", "m", task, "s1"))
    return scheduler, result


def _data(obj):
    return "data: " + json.dumps(obj) + "\n\n"


def test_model_error_is_reported_not_summarised(monkeypatch):
    scheduler, result = _run_with_stream(monkeypatch, [LLAMA_400])
    assert result.startswith("Model request failed: HTTP 400")
    assert scheduler._last_llm_error.startswith("HTTP 400")


def test_model_error_with_a_failure_answer_is_still_an_error(monkeypatch):
    scheduler, result = _run_with_stream(monkeypatch, [
        LLAMA_400,
        _data({"type": "final_response", "content": "The task is incomplete: Model request failed."}),
        _data({"type": "completion_decision", "data": {"status": "blocked"}}),
    ])
    assert "Model request failed" in result
    assert scheduler._last_llm_error.startswith("HTTP 400")


def test_model_error_after_verified_work_stays_a_success(monkeypatch):
    scheduler, result = _run_with_stream(monkeypatch, [
        LLAMA_400,
        _data({"type": "final_response", "content": "Done. Created and verified `changes.md`."}),
        _data({"type": "completion_decision", "data": {"status": "verified"}}),
    ])
    assert result.startswith("Done.")
    assert not scheduler._last_llm_error
