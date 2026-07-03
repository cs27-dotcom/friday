"""
Skills Catalog — discoverable tool skills with categories, descriptions, and search.
Inspired by OpenJarvis skills ecosystem (agentskills.io standard).
FRIDAY has 202+ built-in tools organized by domain.
"""
import json
import logging
import os
from datetime import datetime

from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Skills")

_CATALOG_CACHE = None


def _build_catalog() -> dict:
    """Build skills catalog from tool registry domains."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is not None:
        return _CATALOG_CACHE

    try:
        from action.registry.action_bridge import get_native_tools, get_tool_domains
    except Exception:
        return {"error": "Tool registry unavailable"}

    domains = get_tool_domains()
    all_tools = get_native_tools()

    catalog = {
        "total_tools": len(all_tools),
        "total_domains": len(domains),
        "domains": {},
        "last_updated": datetime.now().isoformat(),
    }

    for domain_name, tool_count in sorted(domains.items()):
        domain_tools = get_native_tools(domain=domain_name)
        entries = []
        for t in domain_tools:
            name = getattr(t, "name", None) or getattr(t, "__name__", str(t))
            desc = (getattr(t, "description", None) or getattr(t, "__doc__", "") or "").strip()
            entries.append({
                "name": name,
                "description": desc[:150] + "..." if len(desc) > 150 else desc,
            })
        catalog["domains"][domain_name] = {
            "count": tool_count,
            "tools": entries[:20],  # Show top 20 per domain
        }

    _CATALOG_CACHE = catalog
    return catalog


@tool
def list_skills(domain: str = "", search: str = "") -> str:
    """
    List all available FRIDAY skills/tools organized by domain.
    Use this to discover what FRIDAY can do.
    
    domain: Optional domain filter (e.g. "desktop", "web", "coding", "research", "all")
    search: Optional keyword to search tool descriptions
    
    Returns: Formatted list of available skills with descriptions.
    
    Example: list_skills(domain='research'), list_skills(search='browser')
    """
    catalog = _build_catalog()
    if "error" in catalog:
        return catalog["error"]

    lines = [f"FRIDAY Skills Catalog — {catalog['total_tools']} tools in {catalog['total_domains']} domains", ""]

    for domain_name, domain_info in sorted(catalog["domains"].items()):
        if domain and domain != "all" and domain != domain_name:
            continue
        if not domain_info["tools"]:
            continue
        filtered = domain_info["tools"]
        if search:
            search_lower = search.lower()
            filtered = [t for t in filtered if search_lower in t["name"].lower() or search_lower in t["description"].lower()]
            if not filtered:
                continue
        lines.append(f"📁 {domain_name} ({len(filtered)}/{domain_info['count']} skills):")
        for t in filtered:
            lines.append(f"  • {t['name']} — {t['description'][:100]}")
        lines.append("")

    if not lines:
        return f"No skills found matching '{search}' in domain '{domain}'."

    return "\n".join(lines)


@tool
def skill_info(skill_name: str = "") -> str:
    """
    Get detailed information about a specific FRIDAY skill/tool.
    
    skill_name: Exact name of the skill to look up
    
    Returns: Full description, category, and usage details.
    
    Example: skill_info('deep_research'), skill_info('web_navigate')
    """
    if not skill_name:
        return "Error: skill_name is required."

    try:
        from action.registry.action_bridge import get_native_tools
        tools = get_native_tools()
    except Exception as e:
        return f"Error: {e}"

    for t in tools:
        name = getattr(t, "name", None) or getattr(t, "__name__", str(t))
        if name == skill_name:
            desc = getattr(t, "description", None) or getattr(t, "__doc__", "") or ""
            args = str(getattr(t, "args", {}))
            return (
                f"Skill: {name}\n"
                f"Description: {desc}\n"
                f"Arguments: {args}\n"
            )

    return f"Skill '{skill_name}' not found. Use list_skills() to see all available skills."


skills_catalog_tools = [list_skills, skill_info]
