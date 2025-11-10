from typing import Dict, Any
import json
import re
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableLambda
from .weather_tool import get_weather, extract_city, extract_city_llm, answer_weather_with_llm
from .rag import answer_with_rag

# State schema: {"query": str, "route": str, "result": Any}

def router(state: Dict[str, Any]) -> str:
    q = state["query"].lower()
    q_clean = re.sub(r"[^a-z\s]", " ", q)
    tokens = [t for t in q_clean.split() if t]
    token_set = set(tokens)

    # Weather detection via word boundaries / tokens
    weather_terms = {"weather", "temperature", "forecast", "humidity", "wind"}
    if token_set & weather_terms:
        return "weather"

    # Greet only if the message is a short pure greeting
    is_how_are_you = "how are you" in q
    greet_single = token_set <= {"hi"} or token_set <= {"hello"} or token_set <= {"hey"}
    short_len = len(tokens) <= 4
    if (is_how_are_you or greet_single) and short_len:
        return "greet"

    return "rag"


def weather_node(state: Dict[str, Any]) -> Dict[str, Any]:
    # Prefer LLM-based extraction; fallback to regex
    history = state.get("history") or []
    city = extract_city_llm(state["query"], history=history) or extract_city(state["query"]) or ""
    data = get_weather(city)
    try:
        parsed = json.loads(data)
    except Exception:
        parsed = {"raw": data}
    meta = {"tool": "get_weather", "city": city}
    # If we have structured weather (no error), compose a natural answer
    if isinstance(parsed, dict) and "error" not in parsed:
        answer = answer_weather_with_llm(state["query"], parsed)
        result = {"answer": answer, "weather": parsed}
    else:
        result = parsed
    return {**state, "route": "weather", "result": result, "meta": meta}


def rag_node(state: Dict[str, Any]) -> Dict[str, Any]:
    history = state.get("history") or []
    ans = answer_with_rag(state["query"], history=history)
    meta = {"tool": "rag_retrieve", "city": None}
    return {**state, "route": "rag", "result": ans, "meta": meta}


def greet_node(state: Dict[str, Any]) -> Dict[str, Any]:
    q = state["query"].lower()
    if "how are you" in q:
        ans = "I'm good, thanks for asking! How can I help you with weather or your PDFs?"
    else:
        ans = "Hello! Ask me about the weather or your PDFs."
    meta = {"tool": "greet", "city": None}
    return {**state, "route": "greet", "result": {"answer": ans}, "meta": meta}


def build_graph():
    g = StateGraph(dict)
    g.add_node("weather", weather_node)
    g.add_node("rag", rag_node)
    g.add_node("greet", greet_node)
    g.add_edge(START, "router")
    # Router as a conditional edge
    def route_edge(state: Dict[str, Any]):
        r = router(state)
        return r
    g.add_node("router", lambda s: s)
    g.add_conditional_edges("router", route_edge, {"weather": "weather", "rag": "rag", "greet": "greet"})
    g.add_edge("weather", END)
    g.add_edge("rag", END)
    g.add_edge("greet", END)
    return g.compile()

GRAPH = build_graph()


def run_query(query: str, history: list | None = None) -> Dict[str, Any]:
    return GRAPH.invoke({"query": query, "history": history or []})
