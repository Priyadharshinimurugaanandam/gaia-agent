import os
import re
import requests
import pandas as pd
import wikipedia
from markdownify import markdownify
from duckduckgo_search import DDGS
from smolagents import tool


@tool
def web_search(query: str) -> str:
    """
    Searches the web using DuckDuckGo and returns top results.
    Use this for any factual question that needs current information.

    Args:
        query: The search query string.
    """
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=5):
            results.append(f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}\n")
    return "\n---\n".join(results) if results else "No results found."


@tool
def visit_webpage(url: str) -> str:
    """
    Fetches the full content of a webpage and returns it as clean text.
    Use this when you need to read a full article or page beyond the search snippet.

    Args:
        url: The full URL of the webpage to visit.
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        text = markdownify(response.text)
        # Clean up excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text[:5000]
    except Exception as e:
        return f"Error fetching page: {e}"


@tool
def wikipedia_search(query: str) -> str:
    """
    Searches Wikipedia and returns a summary of the most relevant article.
    Best for historical facts, people, places, events, and general knowledge.

    Args:
        query: The topic to search on Wikipedia.
    """
    try:
        wikipedia.set_lang("en")
        page = wikipedia.page(query, auto_suggest=True)
        # Return first 3000 chars of content
        return f"Title: {page.title}\nURL: {page.url}\n\n{page.content[:3000]}"
    except wikipedia.DisambiguationError as e:
        # Try first suggestion
        try:
            page = wikipedia.page(e.options[0])
            return f"Title: {page.title}\nURL: {page.url}\n\n{page.content[:3000]}"
        except Exception:
            return f"Disambiguation error. Options: {e.options[:5]}"
    except Exception as e:
        return f"Wikipedia search error: {e}"


@tool
def download_task_file(task_id: str, save_dir: str = "/tmp") -> str:
    """
    Downloads a file attached to a GAIA task question from the evaluation API.
    Use this when a question mentions an attached file or refers to external data.

    Args:
        task_id: The task ID of the GAIA question.
        save_dir: Local directory to save the file (default: /tmp).
    """
    try:
        api_url = "https://agents-course-unit4-scoring.hf.space"
        url = f"{api_url}/files/{task_id}"
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        # Try to get filename from headers
        content_disp = response.headers.get("content-disposition", "")
        fname_match = re.search(r'filename="?([^";\n]+)"?', content_disp)
        filename = fname_match.group(1) if fname_match else f"{task_id}_file"

        filepath = os.path.join(save_dir, filename)
        with open(filepath, "wb") as f:
            f.write(response.content)

        return f"File saved to: {filepath}\nFilename: {filename}\nSize: {len(response.content)} bytes"
    except Exception as e:
        return f"Error downloading file: {e}"


@tool
def read_file(filepath: str) -> str:
    """
    Reads and returns the content of a local file.
    Supports .txt, .csv, .pdf, .json, .md files.

    Args:
        filepath: The absolute path to the file to read.
    """
    try:
        ext = os.path.splitext(filepath)[1].lower()

        if ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(filepath)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            return text[:5000]

        elif ext == ".csv":
            df = pd.read_csv(filepath)
            return f"Shape: {df.shape}\nColumns: {list(df.columns)}\n\n{df.to_string(max_rows=50)}"

        elif ext == ".json":
            import json
            with open(filepath, "r") as f:
                data = json.load(f)
            return str(data)[:5000]

        else:
            # txt, md, and anything else — read as plain text
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()[:5000]

    except Exception as e:
        return f"Error reading file: {e}"


@tool
def calculate(expression: str) -> str:
    """
    Safely evaluates a mathematical expression and returns the result.
    Use this for arithmetic, percentages, unit conversions, and simple math.

    Args:
        expression: A valid Python math expression e.g. '(3 + 5) * 2' or '100 * 0.15'.
    """
    try:
        # Only allow safe characters
        allowed = re.compile(r'^[\d\s\+\-\*\/\.\(\)\%\*\*]+$')
        if not allowed.match(expression):
            return "Error: expression contains unsafe characters."
        result = eval(expression, {"__builtins__": {}})
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"