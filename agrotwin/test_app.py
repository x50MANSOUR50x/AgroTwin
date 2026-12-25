"""اختبارات سطر حالة الطقس في الواجهة."""
import pytest

import app

LIVE = {"last_day": "2026-12-24", "today": "2026-12-25", "failed": {}}
OFFLINE = {"last_day": None, "today": "2026-12-25", "failed": {"a": "مفيش اتصال بالإنترنت"}}


@pytest.mark.parametrize("status, date, sign, word", [
    (LIVE, "2026-12-25", "✅", "النهارده"), (LIVE, "2025-07-15", "✏️", "تاريخ يدوي"), (LIVE, "2026-12-24", "✏️", "تاريخ يدوي"),
    (LIVE, "2026-12-26", "⚠️", "2026-12-25"), (LIVE, "2025-07-1", "✏️", "كامل"), (LIVE, "", "✏️", "كامل"),
    (OFFLINE, "2025-07-15", "✏️", "تاريخ يدوي"), (OFFLINE, "2026-12-25", "⚠️", "إنترنت"), (OFFLINE, "2026-01-01", "✏️", "تاريخ يدوي")])
def test_weather_line_follows_the_date(status, date, sign, word):
    text = app.weather_text(status, date)
    assert text.startswith(sign) and word in text
    assert ("طقس النهارده»" in text) == (status is LIVE and sign == "✏️" and word == "تاريخ يدوي")


@pytest.mark.parametrize("status, date", [(LIVE, "2026-12-25"), (OFFLINE, "2025-07-15")])
def test_update_moves_to_today_only_when_ready(monkeypatch, status, date):
    monkeypatch.setattr(app.models.get("weather"), "refresh", lambda: status)
    assert app.update_weather("2025-07-15")[1] == date
