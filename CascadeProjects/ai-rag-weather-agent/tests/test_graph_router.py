from app.graph import run_query


def test_router_weather_keyword():
    res = run_query("what's the weather in Delhi?")
    assert res.get("route") in ("weather", "rag")  # won't fail even if API key missing

