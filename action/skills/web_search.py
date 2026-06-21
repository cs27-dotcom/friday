import logging
import requests
import os
from typing import Dict, Any
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Action.WebSearch")

class TavilySearch:
    """
    2030 Hyper-Fast Web Research Engine:
    Powered by Tavily API.
    """
    def __init__(self):
        self.api_key = os.getenv("TAVILY_API_KEY")
        self.base_url = "https://api.tavily.com/search"

    def search(self, query: str, search_depth: str = "advanced") -> str:
        """Performs a deep AI-optimized web search."""
        if not self.api_key:
            return "Error: Tavily API Key missing. Please set TAVILY_API_KEY."
        
        try:
            payload = {
                "api_key": self.api_key,
                "query": query,
                "search_depth": search_depth,
                "include_answer": True,
                "max_results": 5
            }
            resp = requests.post(self.base_url, json=payload, timeout=30)
            data = resp.json()
            
            # Extract AI-friendly answer
            answer = data.get("answer")
            if answer:
                return f"Research Result: {answer}"
            
            # Fallback to result list
            results = data.get("results", [])
            if results:
                summary = "\n".join([f"- {r['title']}: {r['url']}" for r in results])
                return f"Top Research Results:\n{summary}"
                
            return "No relevant information found on the web."
            
        except Exception as e:
            logger.error(f"Tavily Search Failure: {e}")
            return f"Web Search Error: {e}"

# Tool integration for Action Bridge
@tool
def research_the_web(topic: str) -> str:
    """
    Uses the specialized Tavily AI engine to perform deep research on any topic. 
    It returns a summarized answer with sources.
    """
    search_engine = TavilySearch()
    return search_engine.search(topic)
