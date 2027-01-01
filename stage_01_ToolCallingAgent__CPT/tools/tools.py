import httpx
import xml.etree.ElementTree as ET


TOOL_SCHEMAS = [
    {
        "name": "get_weather",
        "description": "Get current weather for a location using coordinates (Open-Meteo, no API key).",
        "parameters": {
            "type": "object",
            "properties": {
                "latitude": {"type": "number", "description": "Latitude of location"},
                "longitude": {"type": "number", "description": "Longitude of location"},
            },
            "required": ["latitude", "longitude"],
        },
    },
    {
        "name": "geocode_location",
        "description": "Convert a place name into latitude/longitude using OpenStreetMap Nominatim.",
        "parameters": {
            "type": "object",
            "properties": {"location_name": {"type": "string", "description": "City or place name"}},
            "required": ["location_name"],
        },
    },
    {
        "name": "wikipedia_summary",
        "description": "Get a short summary of a topic from Wikipedia.",
        "parameters": {
            "type": "object",
            "properties": {"topic": {"type": "string", "description": "Topic to look up"}},
            "required": ["topic"],
        },
    },
    {
        "name": "arxiv_search",
        "description": "Search arXiv for research papers matching a query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results", "default": 3},
            },
            "required": ["query"],
        },
    },
]


def _get(url, params=None, headers=None, timeout=10.0):
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, params=params, headers=headers or {"User-Agent": "ReflectLM/0.1"})
        resp.raise_for_status()
        return resp


def get_weather(latitude: float, longitude: float) -> dict:
    try:
        resp = _get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": latitude, "longitude": longitude, "current_weather": True},
        )
        data = resp.json().get("current_weather", {})
        return {
            "temperature_c": data.get("temperature"),
            "windspeed_kmh": data.get("windspeed"),
            "weathercode": data.get("weathercode"),
            "time": data.get("time"),
        }
    except Exception as e:
        return {"error": str(e)}


def geocode_location(location_name: str) -> dict:
    try:
        resp = _get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": location_name, "format": "json", "limit": 1},
        )
        results = resp.json()
        if not results:
            return {"error": f"No location found for '{location_name}'"}
        r = results[0]
        return {"latitude": float(r["lat"]), "longitude": float(r["lon"]), "display_name": r["display_name"]}
    except Exception as e:
        return {"error": str(e)}


def wikipedia_summary(topic: str) -> dict:
    try:
        resp = _get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic}")
        data = resp.json()
        return {"title": data.get("title"), "extract": data.get("extract")}
    except Exception as e:
        return {"error": str(e)}


def arxiv_search(query: str, max_results: int = 3) -> dict:
    try:
        resp = _get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{query}", "start": 0, "max_results": max_results},
        )
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = []
        for entry in root.findall("atom:entry", ns):
            entries.append({
                "title": entry.find("atom:title", ns).text.strip(),
                "summary": entry.find("atom:summary", ns).text.strip()[:300],
                "link": entry.find("atom:id", ns).text.strip(),
            })
        return {"results": entries}
    except Exception as e:
        return {"error": str(e)}


TOOL_REGISTRY = {
    "get_weather": get_weather,
    "geocode_location": geocode_location,
    "wikipedia_summary": wikipedia_summary,
    "arxiv_search": arxiv_search,
}


def execute_tool(name: str, arguments: dict) -> dict:
    if name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool '{name}'. Available tools: {list(TOOL_REGISTRY.keys())}"}
    try:
        return TOOL_REGISTRY[name](**arguments)
    except TypeError as e:
        return {"error": f"Bad arguments for '{name}': {e}"}
    except Exception as e:
        return {"error": f"Tool '{name}' execution failed: {e}"}


if __name__ == "__main__":
    print("Quick smoke test:")
    print("arxiv_search:", arxiv_search("machine unlearning", max_results=2))
    print("geocode_location:", geocode_location("Paris"))