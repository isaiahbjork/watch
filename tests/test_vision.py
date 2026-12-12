import json
import logging
from types import SimpleNamespace as NS

import numpy as np

from watch import vision
from watch.vision import ClaudeJudge


class FakeClient:
    def __init__(self, worth=True):
        self.calls = []
        self.worth = worth
        self.messages = NS(create=self.create)

    def create(self, **kw):
        self.calls.append(kw)
        out = {"worth_sending": self.worth, "description": "cat crossing the lawn near the path", "label": "cat"}
        return NS(stop_reason="end_turn", content=[NS(type="text", text=json.dumps(out))],
                  usage=NS(input_tokens=1000, output_tokens=40))


IMG = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)


def test_judge_off_by_default():
    assert ClaudeJudge().judge(IMG, [10, 10, 50, 50], "cat") is None


def test_judge_calls_model_and_caches():
    c = FakeClient()
    j = ClaudeJudge(enabled=True, min_interval_s=0, client=c)
    r = j.judge(IMG, [100, 100, 200, 220], "cat", (5.2, 2.1), now=1000.0)
    assert r["worth_sending"] and r["source"] == "claude" and "cat" in r["description"]
    kw = c.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert sum(1 for b in kw["messages"][0]["content"] if b["type"] == "image") == 2
    # same label, same 1 m cell, 60 s later: cached, no call
    r2 = j.judge(IMG, [100, 100, 200, 220], "cat", (5.4, 2.0), now=1060.0)
    assert r2["source"] == "cache" and len(c.calls) == 1


def test_judge_rate_limit():
    c = FakeClient()
    j = ClaudeJudge(enabled=True, min_interval_s=30, client=c)
    assert j.judge(IMG, [0, 0, 50, 50], "cat", (1, 1), now=0.0) is not None
    assert j.judge(IMG, [900, 500, 990, 600], "dog", (8, 8), now=10.0) is None  # too soon, different thing
    assert j.stats["rate_limited"] == 1
    j2 = ClaudeJudge(enabled=True, min_interval_s=0, max_per_hour=2, client=FakeClient())
    res = [j2.judge(IMG, [0, 0, 50, 50], lab, (k * 5, 0), now=float(k)) for k, lab in enumerate(["a", "b", "c"])]
    assert res[0] and res[1] and res[2] is None


def test_key_never_logged(tmp_path, monkeypatch, caplog):
    key = "sk-ant-test-NOTAREALKEY-1234567890"
    kf = tmp_path / "k"
    kf.write_text(key)
    monkeypatch.setenv("WATCH_ANTHROPIC_KEY_FILE", str(kf))
    assert vision.read_key() == key

    class Boom:
        messages = NS(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("upstream said no")))

    j = ClaudeJudge(enabled=True, min_interval_s=0, client=Boom())
    with caplog.at_level(logging.DEBUG):
        assert j.judge(IMG, [0, 0, 50, 50], "cat") is None
    assert key not in caplog.text and key not in json.dumps(j.status())
    assert j.status()["key"] is True and j.stats["errors"] == 1
