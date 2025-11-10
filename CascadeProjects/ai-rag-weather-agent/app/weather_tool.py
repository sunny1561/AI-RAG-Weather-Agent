import json
import re
import requests
from typing import Dict
import os
from .config import OPENWEATHERMAP_API_KEY
from .genai_wrappers import generate_text

WEATHER_API_URL = "http://api.openweathermap.org/data/2.5/weather"


def extract_city(query: str) -> str:
    q = query.strip()
    # Common patterns
    patterns = [
        r"weather\s+in\s+([A-Za-z\-\s]+)$",
        r"in\s+([A-Za-z\-\s]+)\s*(?:today|now|weather)?$",
        r"^([A-Za-z\-\s]+)\s+weather$",
        r"weather\s+([A-Za-z\-\s]+)$",
    ]
    for pat in patterns:
        m = re.search(pat, q, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    # fallback: remove common words and punctuation
    cleaned = re.sub(r"(?i)what's|what is|what|tell me|please|the|current|today|now|weather|temperature|temp|in|of|\?|,|\.", "", q)
    return cleaned.strip()


def extract_city_llm(query: str, history: list | None = None) -> str:
    hist_text = ""
    if history:
        # Use last up to 5 turns for context
        trimmed = history[-5:]
        lines = []
        for role, msg in trimmed:
            if role in ("user", "assistant"):
                lines.append(f"{role.capitalize()}: {msg}")
        hist_text = "\n".join(lines)
    prompt = f"""
You extract city names from user questions about weather. Use conversation context to resolve pronouns or references.
Return ONLY the city name if present. If no city is specified, return EXACTLY: NONE

Conversation context (may be empty):
{hist_text}

User query:
{query}
"""
    
    out = generate_text(prompt)
    city = (out or "").strip().strip(". ")
    # sometimes models wrap in quotes or add extra words
    city = city.strip('"\'')
    if city.upper() == "NONE" or not city:
        return ""
    # Keep only letters, spaces and hyphens
    city = re.sub(r"[^A-Za-z\-\s]", "", city).strip()
    print(city)
    return city


def answer_weather_with_llm(user_query: str, weather: Dict) -> str:
    prompt = f"""
You are a helpful assistant. Use the provided weather JSON to answer the user's question naturally and succinctly.
If the city looks wrong or the JSON has an error, say so briefly.

User query:
{user_query}

Weather JSON:
{json.dumps(weather, ensure_ascii=False)}
"""
    return generate_text(prompt)


def get_weather(city: str) -> str:
    api_key = os.getenv("OPENWEATHERMAP_API_KEY", OPENWEATHERMAP_API_KEY)
    if not api_key:
        return json.dumps({"error": "Weather API key not set."})
    params = {"q": city, "appid": api_key, "units": "metric"}
    try:
        r = requests.get(WEATHER_API_URL, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        out = {
            "city": data.get("name", city),
            "temperature": f"{data['main']['temp']}°C",
            "feels_like": f"{data['main']['feels_like']}°C",
            "description": data["weather"][0]["description"],
            "humidity": f"{data['main']['humidity']}%",
            "wind_speed": f"{data['wind']['speed']} m/s",
        }
        return json.dumps(out)
    except requests.exceptions.HTTPError as http_err:
        if r.status_code == 404:
            return json.dumps({"error": f"City not found: {city}"})
        return json.dumps({"error": f"HTTP error: {http_err}"})
    except Exception as e:
        return json.dumps({"error": f"An unexpected error occurred: {e}"})
