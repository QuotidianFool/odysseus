"""System-message consolidation keeps the prompt start stable across agent rounds."""
from src.llm_core import _consolidate_system_messages as consolidate


def test_leading_system_messages_merge_into_one():
    out = consolidate([
        {"role": "system", "content": "A"},
        {"role": "system", "content": "B"},
        {"role": "user", "content": "hi"},
    ])
    assert out == [{"role": "system", "content": "A\n\nB"}, {"role": "user", "content": "hi"}]


def test_note_after_tool_result_is_appended_to_that_result():
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "Wrote 14 bytes"},
        {"role": "system", "content": "Now read it back."},
    ]
    out = consolidate(msgs)
    assert out[0] == {"role": "system", "content": "S"}
    assert out[-1]["role"] == "tool"
    assert out[-1]["content"] == "Wrote 14 bytes\n\n[Odysseus note] Now read it back."
    assert msgs[3]["content"] == "Wrote 14 bytes"  # input not mutated


def test_prompt_start_is_identical_between_rounds():
    round_n = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
    ]
    round_next = round_n + [{"role": "system", "content": "note"}]
    a, b = consolidate(round_n), consolidate(round_next)
    assert a[:3] == b[:3]


def test_note_after_user_or_assistant_still_goes_to_the_top():
    out = consolidate([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q"},
        {"role": "system", "content": "late"},
    ])
    assert out == [{"role": "system", "content": "S\n\nlate"}, {"role": "user", "content": "q"}]
