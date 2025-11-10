import json
from app.weather_tool import get_weather


def test_weather_key_missing(monkeypatch):
    monkeypatch.setenv("OPENWEATHERMAP_API_KEY", "")
    from importlib import reload
    import app.config as config
    reload(config)
    import app.weather_tool as wt
    out = wt.get_weather("Paris")
    data = json.loads(out)
    assert "error" in data

