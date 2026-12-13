from tweakingface_engine.ops import finetune as ft


def test_detect_and_convert():
    assert ft.detect_format({"instruction": "a", "output": "b"}) == "alpaca"
    assert ft.detect_format({"messages": []}) == "chat"
    assert ft.detect_format({"prompt": "p", "chosen": "c", "rejected": "r"}) == "preference"
    assert ft.detect_format({"text": "t"}) == "text"
    fmt, rows = ft.convert_records([{"instruction": "Say hi", "input": "x", "output": "hi"}], "auto")
    assert fmt == "alpaca"
    assert rows[0]["messages"] == [{"role": "user", "content": "Say hi\n\nx"}, {"role": "assistant", "content": "hi"}]
    fmt, rows = ft.convert_records([{"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]}], "chat")
    assert [m["role"] for m in rows[0]["messages"]] == ["user", "assistant"]
    fmt, rows = ft.convert_records([{"prompt": "p", "chosen": "c", "rejected": "r"}], "preference")
    assert rows[0] == {"prompt": "p", "chosen": "c", "rejected": "r"}
