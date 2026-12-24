"""اختبارات الشات بوت بسيرفر وهمي مكان Ollama، فمش محتاجة الموديل اللغوي يكون متنزل."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import chatbot as cb
from pipeline import EXAMPLE, run


@pytest.fixture(scope="module")
def result():
    return run(EXAMPLE)


@pytest.fixture
def llm(monkeypatch):
    """سيرفر بيرد باللي في lines، وبيسجل اللي اتبعت له."""
    class Fake(BaseHTTPRequestHandler):
        lines, code, seen = [], 200, []

        def do_POST(self):
            Fake.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(Fake.code)
            self.end_headers()
            for line in Fake.lines:
                self.wfile.write(json.dumps(line).encode() + b"\n")

        def log_message(self, *a):
            pass

    def say(*parts):
        Fake.lines = [{"message": {"content": p}, "done": False} for p in parts] + [{"message": {"content": ""}, "done": True}]
    Fake.say, Fake.seen = staticmethod(say), []
    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(cb, "URL", f"http://127.0.0.1:{server.server_port}")
    yield Fake
    server.shutdown()
    server.server_close()


def last(stream):
    return list(stream)[-1]


def test_facts_match_the_report(result):
    facts = cb.plain(result)
    assert "اروي 216 متر مكعب" in facts and "10 ساعات و45 دقيقة" in facts and "أقل من حد العطش" in facts
    assert "273.9 كجم" in facts and "5.5 شيكارة" in facts and "قلوية" in facts


@pytest.mark.parametrize("change", [{"crop": "rice"}, {"crop": "wheat", "soil_water_pct": 95}, {"region": "x"}, {"N": -5}, {"crop": "x"}])
def test_facts_with_missing_parts(change):
    r = run({**EXAMPLE, **change})
    assert cb.plain(r) and r["report"] in cb.context(r)
    if "soil_water_pct" in change:
        assert "مش أقل من حد العطش" in cb.plain(r) and "مش محتاج تروي" in cb.plain(r)


def test_streams_and_sends_the_report(llm, result):
    llm.say("اروي ", "216 متر")
    assert list(cb.reply(result, "أعمل إيه؟")) == ["اروي ", "اروي 216 متر", "اروي 216 متر" + cb.MORE]
    sent = llm.seen[0]
    assert result["report"] in sent["messages"][0]["content"] and sent["messages"][-1] == {"role": "user", "content": "أعمل إيه؟"}
    assert sent["model"] == cb.MODEL and sent["think"] is False


def test_history_is_short_clean_and_starts_with_user(llm, result):
    llm.say("تمام")
    old = [{"role": "assistant", "content": [{"type": "text", "text": f"شرح{cb.NOTE}تنبيه 999"}]}]
    old += [{"role": r, "content": [{"type": "text", "text": f"{r}{i}{cb.NOTE}تنبيه"}]} for i in range(9) for r in ("user", "assistant")]
    list(cb.reply(result, "س", old))
    sent = llm.seen[0]["messages"]
    assert len(sent) == cb.KEEP_MESSAGES + 2 and sent[1]["role"] == "user" and sent[-2]["content"] == "assistant8"


def test_invented_number_gets_a_warning(llm, result):
    llm.say("اروي 500 متر")
    assert "مش في التقرير: 500" in last(cb.reply(result, "كام؟"))
    llm.say("اروي ٢١٦ متر، والسماد 274 كجم.\n4. نقطة")
    assert cb.NOTE not in last(cb.reply(result, "كام؟"))


def test_numbers():
    assert cb.numbers("1,234.5 و٢١٦ و2025-07-15 و7,9") == [1234.5, 216, 2025, 7, 15, 7.9]
    assert cb.unknown_numbers("5 ساعات و 10.8", "10.8") == [5]


def test_first_message_ends_with_a_question(llm, result):
    llm.say("اروي 216 متر")
    assert cb.ASK in last(cb.explain(result))
    assert list(cb.explain(None)) == []


@pytest.mark.parametrize("question, fixed", [("لو عندي 3 فدان؟", True), ("لو عندي ٥ أفدنة؟", True), ("لو فدانين؟", True),
                                             ("السماد لـ 1 فدان كام؟", False), ("الفدان محتاج كام؟", False)])
def test_other_area_never_reaches_the_model(llm, result, question, fixed):
    llm.say("تمام")
    text = last(cb.reply(result, question))
    assert bool(llm.seen) != fixed and ("لـ 1 فدان بس" in text) == fixed


def test_rice_says_water_is_not_calculated():
    assert "مش بيدعم حساب ري الأرز" in cb.plain(run({**EXAMPLE, "crop": "rice"}))


def test_warm_up_is_silent(monkeypatch):
    monkeypatch.setattr(cb, "URL", "http://127.0.0.1:9")
    cb.warm_up()


def test_ollama_closed(monkeypatch, result):
    monkeypatch.setattr(cb, "URL", "http://127.0.0.1:9")
    text = last(cb.explain(result))
    assert "افتح برنامج Ollama" in text and "216" in text and cb.ASK in text


def test_model_missing_or_broken(llm, result):
    llm.code = 404
    assert f"ollama pull {cb.MODEL}" in last(cb.reply(result, "س"))
    llm.code, llm.lines = 200, [{"message": {"content": "نص"}}, {"error": "out of memory"}]
    text = last(cb.reply(result, "س"))
    assert text.startswith("نص") and "out of memory" in text and "216" in text
    llm.lines = [{"message": {"content": "نص"}}]
    assert "اتقطع" in last(cb.reply(result, "س"))
    llm.say("  ")
    assert "ما ردش" in last(cb.reply(result, "س"))


def test_no_report_yet():
    assert "اعمل خطة" in last(cb.reply(None, "س"))


def test_page_functions(llm, result):
    import app
    llm.say("تمام")
    steps = list(app.send("  سؤال ", [], result))
    assert steps[0][0] == "" and steps[-1][1] == [{"role": "user", "content": "سؤال"}, {"role": "assistant", "content": "تمام" + cb.MORE}]
    assert list(app.send(" ", [1], result)) == [("", [1])]
    assert app.show_farm(None, [result]) == ("", None) and app.show_farm(0, [result])[1] is result
