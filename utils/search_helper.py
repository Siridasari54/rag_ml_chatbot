import urllib.request
import urllib.parse
import re
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

def duckduckgo_search(query: str, max_results: int = 4) -> List[Dict[str, Any]]:
    """
    Performs a zero-dependency web search on DuckDuckGo HTML interface.
    Returns a list of dictionaries with keys: 'title', 'link', and 'snippet'.
    """
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
    req = urllib.request.Request(
        url,
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
    )
    
    try:
        with urllib.request.urlopen(req, timeout=8) as response:
            html = response.read().decode('utf-8', errors='ignore')
    except Exception as e:
        logger.error(f"Web search failed for query '{query}': {e}")
        return []

    results = []
    # DuckDuckGo HTML results are typically structured in divs with class "result"
    # We split the html by result divs to extract individual search results
    blocks = html.split('<div class="result')
    if len(blocks) <= 1:
        logger.warning("No search results found or layout changed.")
        return []

    for block in blocks[1:max_results + 1]:
        # Extract href/link
        href_match = re.search(r'href="([^"]+)"', block)
        # Extract title
        title_match = re.search(r'class="result__a"[^>]*>(.*?)</a>', block, re.DOTALL)
        # Extract snippet / description
        snippet_match = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.DOTALL)
        if not snippet_match:
            snippet_match = re.search(r'class="result__snippet"[^>]*>(.*?)</p>', block, re.DOTALL)

        if title_match and href_match:
            title = re.sub(r'<[^<]+?>', '', title_match.group(1)).strip()
            link = href_match.group(1)
            
            # Resolve duckduckgo redirect link if present
            # Redirects typically look like: //duckduckgo.com/l/?uddg=http%3A%2F%2Fexample.com
            if "uddg=" in link:
                try:
                    link = urllib.parse.unquote(link.split("uddg=")[1].split("&")[0])
                except Exception:
                    pass
            elif link.startswith("//"):
                link = "https:" + link
            elif link.startswith("/"):
                link = "https://duckduckgo.com" + link

            snippet = ""
            if snippet_match:
                snippet = re.sub(r'<[^<]+?>', '', snippet_match.group(1)).strip()
                # Clean up multiple whitespaces and HTML entities
                snippet = html_unescape(snippet)
            
            title = html_unescape(title)

            results.append({
                "title": title,
                "link": link,
                "snippet": snippet
            })

    return results

def html_unescape(text: str) -> str:
    """Helper to unescape common HTML entities."""
    replacements = {
        "&amp;": "&",
        "&lt;": "<",
        "&gt;": ">",
        "&quot;": '"',
        "&#x27;": "'",
        "&#39;": "'",
        "&nbsp;": " ",
    }
    for entity, char in replacements.items():
        text = text.replace(entity, char)
    return text
