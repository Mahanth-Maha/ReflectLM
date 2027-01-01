#!/usr/bin/env python
import ast
import math
import operator
import httpx
import xml.etree.ElementTree as ET


# ---------------------------------------------------------------------------
# Tool schemas (JSON-schema style, injected into the system prompt)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "web_search",
        "description": "Search the web for current information, news, or general facts using DuckDuckGo (free, no API key). Returns a short abstract plus related topics/links.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search query"}},
            "required": ["query"],
        },
    },
    {
        "name": "wikipedia_summary",
        "description": "Get a short summary of a topic/entity from Wikipedia.",
        "parameters": {
            "type": "object",
            "properties": {"topic": {"type": "string", "description": "Topic to look up"}},
            "required": ["topic"],
        },
    },
    {
        "name": "wikidata_search",
        "description": "Search Wikidata for structured facts about an entity (IDs, descriptions, aliases).",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Entity name to search"}},
            "required": ["query"],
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
        "name": "get_time",
        "description": "Get the current date/time and UTC offset for a given IANA timezone (e.g. 'Asia/Kolkata').",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string", "description": "IANA timezone name, e.g. 'Asia/Kolkata'"}},
            "required": ["timezone"],
        },
    },
    {
        "name": "exchange_rate",
        "description": "Convert an amount from one currency to another using free live exchange rates.",
        "parameters": {
            "type": "object",
            "properties": {
                "base": {"type": "string", "description": "3-letter base currency code, e.g. 'USD'"},
                "target": {"type": "string", "description": "3-letter target currency code, e.g. 'INR'"},
                "amount": {"type": "number", "description": "Amount to convert", "default": 1},
            },
            "required": ["base", "target"],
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
    {
        "name": "openalex_search",
        "description": "Search OpenAlex (250M+ academic works) for papers matching a query, with citation counts.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "crossref_search",
        "description": "Search Crossref for publication metadata and DOIs matching a query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "semantic_scholar_search",
        "description": "Search Semantic Scholar for papers matching a query, with abstracts and citation counts.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "pubmed_search",
        "description": "Search PubMed for biomedical/medical literature matching a query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "osm_nearby",
        "description": "Find nearby places of interest (e.g. cafes, hospitals, ATMs) around given coordinates using OpenStreetMap Overpass.",
        "parameters": {
            "type": "object",
            "properties": {
                "amenity": {"type": "string", "description": "OSM amenity tag, e.g. 'cafe', 'hospital', 'atm', 'restaurant'"},
                "latitude": {"type": "number", "description": "Latitude of center point"},
                "longitude": {"type": "number", "description": "Longitude of center point"},
                "radius_m": {"type": "integer", "description": "Search radius in meters", "default": 2000},
            },
            "required": ["amenity", "latitude", "longitude"],
        },
    },
    {
        "name": "calculator",
        "description": "Evaluate a mathematical expression safely (arithmetic, powers, trig, sqrt, etc). Use for any exact calculation.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "Math expression, e.g. '(3.5*12) + sqrt(49)'"}},
            "required": ["expression"],
        },
    },
    {
        "name": "python_executor",
        "description": "Execute a short, self-contained Python snippet in a sandboxed environment for data processing, string manipulation, or logic that calculator can't handle. Must assign the final answer to a variable named 'result'. No file/network/import access.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python code; must set a variable named 'result'"}},
            "required": ["code"],
        },
    },
]


# ---------------------------------------------------------------------------
# HTTP helper
# ---------------------------------------------------------------------------

def _get(url, params=None, headers=None, timeout=10.0):
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, params=params, headers=headers or {"User-Agent": "ReflectLM/0.2"})
        resp.raise_for_status()
        return resp


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def web_search(query: str) -> dict:
    try:
        resp = _get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_redirect": 1, "no_html": 1, "skip_disambig": 1},
        )
        data = resp.json()
        related = [
            {"text": t.get("Text"), "url": t.get("FirstURL")}
            for t in data.get("RelatedTopics", [])
            if isinstance(t, dict) and t.get("Text")
        ][:5]
        return {
            "abstract": data.get("AbstractText") or None,
            "abstract_url": data.get("AbstractURL") or None,
            "heading": data.get("Heading") or None,
            "related_topics": related,
        }
    except Exception as e:
        return {"error": str(e)}


def wikipedia_summary(topic: str) -> dict:
    try:
        resp = _get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic}")
        data = resp.json()
        return {"title": data.get("title"), "extract": data.get("extract")}
    except Exception as e:
        return {"error": str(e)}


def wikidata_search(query: str) -> dict:
    try:
        resp = _get(
            "https://www.wikidata.org/w/api.php",
            params={"action": "wbsearchentities", "search": query, "language": "en", "format": "json", "limit": 5},
        )
        data = resp.json()
        results = [
            {"id": r.get("id"), "label": r.get("label"), "description": r.get("description")}
            for r in data.get("search", [])
        ]
        return {"results": results}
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


def get_time(timezone: str) -> dict:
    try:
        resp = _get(f"https://worldtimeapi.org/api/timezone/{timezone}")
        data = resp.json()
        return {
            "datetime": data.get("datetime"),
            "timezone": data.get("timezone"),
            "utc_offset": data.get("utc_offset"),
            "day_of_week": data.get("day_of_week"),
        }
    except Exception as e:
        return {"error": str(e)}


def exchange_rate(base: str, target: str, amount: float = 1) -> dict:
    try:
        resp = _get(f"https://open.er-api.com/v6/latest/{base.upper()}")
        data = resp.json()
        if data.get("result") != "success":
            return {"error": f"Failed to fetch rates for base '{base}'"}
        rates = data.get("rates", {})
        target = target.upper()
        if target not in rates:
            return {"error": f"Target currency '{target}' not found"}
        rate = rates[target]
        return {"base": base.upper(), "target": target, "rate": rate, "amount": amount, "converted": round(amount * rate, 4)}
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


def openalex_search(query: str, max_results: int = 5) -> dict:
    try:
        resp = _get(
            "https://api.openalex.org/works",
            params={"search": query, "per_page": max_results},
        )
        data = resp.json()
        results = []
        for w in data.get("results", []):
            results.append({
                "title": w.get("title"),
                "year": w.get("publication_year"),
                "cited_by_count": w.get("cited_by_count"),
                "doi": w.get("doi"),
                "oa_url": (w.get("open_access") or {}).get("oa_url"),
            })
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}


def crossref_search(query: str, max_results: int = 5) -> dict:
    try:
        resp = _get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": max_results},
        )
        data = resp.json()
        items = data.get("message", {}).get("items", [])
        results = []
        for it in items:
            title = it.get("title", [None])[0]
            results.append({
                "title": title,
                "doi": it.get("DOI"),
                "year": (it.get("published-print") or it.get("published-online") or {}).get("date-parts", [[None]])[0][0],
                "publisher": it.get("publisher"),
            })
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}


def semantic_scholar_search(query: str, max_results: int = 5) -> dict:
    try:
        resp = _get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": query, "limit": max_results, "fields": "title,year,abstract,citationCount,url"},
        )
        data = resp.json()
        results = []
        for p in data.get("data", []):
            results.append({
                "title": p.get("title"),
                "year": p.get("year"),
                "citation_count": p.get("citationCount"),
                "url": p.get("url"),
                "abstract": (p.get("abstract") or "")[:300] or None,
            })
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}


def pubmed_search(query: str, max_results: int = 5) -> dict:
    try:
        search_resp = _get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pubmed", "term": query, "retmax": max_results, "retmode": "json"},
        )
        ids = search_resp.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return {"results": []}
        summary_resp = _get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"},
        )
        result_data = summary_resp.json().get("result", {})
        results = []
        for pid in ids:
            item = result_data.get(pid, {})
            if not item:
                continue
            results.append({
                "pmid": pid,
                "title": item.get("title"),
                "pubdate": item.get("pubdate"),
                "source": item.get("source"),
            })
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}


def osm_nearby(amenity: str, latitude: float, longitude: float, radius_m: int = 2000) -> dict:
    try:
        overpass_query = f"""
        [out:json][timeout:15];
        node["amenity"="{amenity}"](around:{radius_m},{latitude},{longitude});
        out center 10;
        """
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            resp = client.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": overpass_query},
                headers={"User-Agent": "ReflectLM/0.2"},
            )
            resp.raise_for_status()
            data = resp.json()
        results = []
        for el in data.get("elements", [])[:10]:
            tags = el.get("tags", {})
            results.append({
                "name": tags.get("name", "Unnamed"),
                "latitude": el.get("lat"),
                "longitude": el.get("lon"),
            })
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Safe calculator — AST-based, no eval() of arbitrary code
# ---------------------------------------------------------------------------

_ALLOWED_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_ALLOWED_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "exp": math.exp, "abs": abs,
    "round": round, "floor": math.floor, "ceil": math.ceil, "pow": pow,
}
_ALLOWED_NAMES = {"pi": math.pi, "e": math.e}


def _safe_eval_node(node):
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_safe_eval_node(node.left), _safe_eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_safe_eval_node(node.operand))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            args = [_safe_eval_node(a) for a in node.args]
            return _ALLOWED_FUNCS[node.func.id](*args)
        raise ValueError("Function not allowed")
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        raise ValueError(f"Name '{node.id}' not allowed")
    raise ValueError(f"Disallowed expression: {ast.dump(node)}")


def calculator(expression: str) -> dict:
    try:
        tree = ast.parse(expression, mode="eval")
        value = _safe_eval_node(tree)
        return {"expression": expression, "result": value}
    except Exception as e:
        return {"error": f"Could not evaluate '{expression}': {e}"}


# ---------------------------------------------------------------------------
# Sandboxed Python executor — restricted builtins, no I/O/imports/network
# ---------------------------------------------------------------------------

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "range": range, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip, "reversed": reversed,
    "math": math,
}


def python_executor(code: str, timeout_s: float = 5.0) -> dict:
    forbidden = ["import ", "__", "open(", "exec(", "eval(", "os.", "sys.", "subprocess", "socket", "requests", "httpx"]
    lowered = code.lower()
    for token in forbidden:
        if token in lowered:
            return {"error": f"Disallowed token in code: '{token}'"}
    try:
        local_ns = {}
        exec(compile(code, "<python_executor>", "exec"), {"__builtins__": _SAFE_BUILTINS}, local_ns)
        if "result" not in local_ns:
            return {"error": "Code did not set a variable named 'result'."}
        result = local_ns["result"]
        try:
            json.dumps(result)
        except Exception:
            result = str(result)
        return {"result": result}
    except Exception as e:
        return {"error": f"Execution failed: {e}"}


import json  # noqa: E402  (used by python_executor above)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOL_REGISTRY = {
    "web_search": web_search,
    "wikipedia_summary": wikipedia_summary,
    "wikidata_search": wikidata_search,
    "geocode_location": geocode_location,
    "get_weather": get_weather,
    "get_time": get_time,
    "exchange_rate": exchange_rate,
    "arxiv_search": arxiv_search,
    "openalex_search": openalex_search,
    "crossref_search": crossref_search,
    "semantic_scholar_search": semantic_scholar_search,
    "pubmed_search": pubmed_search,
    "osm_nearby": osm_nearby,
    "calculator": calculator,
    "python_executor": python_executor,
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
    print("calculator:", calculator("sqrt(49) + 3*2"))
    print("python_executor:", python_executor("result = sum(range(10))"))
    print("exchange_rate:", exchange_rate("USD", "INR", 100))
    print("get_time:", get_time("Asia/Kolkata"))
