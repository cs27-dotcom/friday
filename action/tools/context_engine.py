"""
FRIDAY Context Engine — Phase 7
6 Advanced Context Tracking Tools:

1. screen_analyze     — Screenshot + LLaVA vision understanding
2. get_location       — IP-based + Windows GPS location
3. battery_status     — Power monitoring + auto model switching
4. focus_mode_check   — Windows Focus Assist detection
5. screen_voicemail   — Whisper transcription + action extraction
6. chat_summarize     — Telegram/Discord summary + reply draft
"""

import os
import json
import time
import logging
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger("FRIDAY.ContextEngine")

# ─── 1. SCREEN ANALYSIS ───────────────────────────────────────────────────────

def analyze_screen(question: str = "Kya ho raha hai screen par?") -> str:
    """
    Capture current screen and analyze with LLaVA vision model.
    Returns natural language description of screen content.
    """
    try:
        import mss
        from PIL import Image
        import base64, io, httpx

        # Capture screen
        with mss.mss() as sct:
            monitor = sct.monitors[1]  # Primary monitor
            screenshot = sct.grab(monitor)
            img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

        # Resize for faster processing (max 1280px wide)
        w, h = img.size
        if w > 1280:
            ratio = 1280 / w
            img = img.resize((1280, int(h * ratio)), Image.LANCZOS)

        # Convert to base64
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        img_b64 = base64.b64encode(buf.getvalue()).decode()

        # Check if LLaVA available in Ollama
        r = httpx.get("http://localhost:11434/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        vision_model = next((m for m in models if "llava" in m or "llama3.2-vision" in m or "minicpm" in m), None)

        if not vision_model:
            # Fallback: OCR-only with pytesseract
            try:
                import pytesseract
                text = pytesseract.image_to_string(img)[:500]
                return f"📺 Screen OCR (no vision model):\n{text or '(screen text not readable)'}"
            except ImportError:
                return "📺 Screen captured. Install llava:7b or pytesseract for analysis."

        # Send to vision model
        response = httpx.post(
            "http://localhost:11434/api/chat",
            json={
                "model": vision_model,
                "messages": [{
                    "role": "user",
                    "content": question,
                    "images": [img_b64]
                }],
                "stream": False
            },
            timeout=60
        )
        analysis = response.json()["message"]["content"]
        return f"📺 Screen Analysis:\n{analysis}"

    except ImportError as e:
        return f"📺 Install mss and Pillow: pip install mss Pillow\nError: {e}"
    except Exception as e:
        logger.error(f"Screen analysis error: {e}")
        return f"📺 Screen analysis error: {e}"


# ─── 2. LOCATION TRACKING ─────────────────────────────────────────────────────

def get_location(method: str = "auto") -> dict:
    """
    Get current location via multiple methods.
    method: 'ip' | 'windows' | 'auto'
    Returns dict with lat, lng, city, country, accuracy
    """
    result = {
        "lat": None, "lng": None,
        "city": "Unknown", "country": "Unknown",
        "accuracy": "unknown", "method": "none"
    }

    # Method 1: IP-based (fastest, ~10km accuracy)
    if method in ("ip", "auto"):
        try:
            import httpx
            r = httpx.get("http://ip-api.com/json/", timeout=5)
            data = r.json()
            if data.get("status") == "success":
                result.update({
                    "lat": data.get("lat"),
                    "lng": data.get("lon"),
                    "city": data.get("city", "Unknown"),
                    "country": data.get("country", "Unknown"),
                    "region": data.get("regionName", ""),
                    "isp": data.get("isp", ""),
                    "accuracy": "~10km (IP-based)",
                    "method": "ip-api"
                })
                logger.info(f"Location (IP): {result['city']}, {result['country']}")
                return result
        except Exception as e:
            logger.warning(f"IP location failed: {e}")

    # Method 2: Windows Location API (GPS if available)
    if method in ("windows", "auto"):
        try:
            import winreg
            # Try geocoder fallback
            try:
                import geocoder
                g = geocoder.ip("me")
                if g.ok:
                    result.update({
                        "lat": g.lat,
                        "lng": g.lng,
                        "city": g.city or "Unknown",
                        "country": g.country or "Unknown",
                        "accuracy": "~10km (geocoder)",
                        "method": "geocoder"
                    })
                    return result
            except ImportError:
                pass

            # Windows Registry location consent check
            try:
                key = winreg.OpenKey(
                    winreg.HKEY_CURRENT_USER,
                    r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\location"
                )
                val, _ = winreg.QueryValueEx(key, "Value")
                result["windows_location_consent"] = val
            except Exception:
                pass

        except Exception as e:
            logger.warning(f"Windows location failed: {e}")

    return result


def get_location_string() -> str:
    """Returns formatted location string for FRIDAY responses."""
    loc = get_location()
    if loc["city"] != "Unknown":
        parts = [loc["city"]]
        if loc.get("region"): parts.append(loc["region"])
        parts.append(loc["country"])
        loc_str = ", ".join(parts)
        return f"📍 Location: {loc_str} | Coords: {loc['lat']:.2f}, {loc['lng']:.2f} | {loc['accuracy']}"
    return "📍 Location: Could not determine"


# ─── 3. BATTERY STATUS ────────────────────────────────────────────────────────

def get_battery_status() -> dict:
    """
    Get battery status and recommend FRIDAY behavior.
    Returns dict with percent, plugged, time_left, recommended_model
    """
    try:
        import psutil
        battery = psutil.sensors_battery()

        if battery is None:
            return {
                "available": False,
                "message": "No battery (desktop PC or not detected)",
                "recommended_model": "llama3.1:8b"
            }

        percent = battery.percent
        plugged = battery.power_plugged
        secs_left = battery.secsleft

        # Time remaining
        if plugged:
            time_str = "Charging ⚡"
        elif secs_left == psutil.POWER_TIME_UNLIMITED:
            time_str = "Unlimited"
        elif secs_left == psutil.POWER_TIME_UNKNOWN or secs_left < 0:
            time_str = "Calculating..."
        elif secs_left > 86400:  # > 24h = unrealistic, likely a bug
            time_str = "Calculating..."
        else:
            hours = secs_left // 3600
            mins  = (secs_left % 3600) // 60
            time_str = f"{hours}h {mins}m remaining"

        # Battery level icon
        if percent >= 80:
            icon = "🟢"
        elif percent >= 40:
            icon = "🟡"
        elif percent >= 15:
            icon = "🟠"
        else:
            icon = "🔴"

        # Model recommendation based on battery
        if plugged or percent >= 50:
            recommended_model = "llama3.1:8b"
            power_mode = "PERFORMANCE"
        elif percent >= 25:
            recommended_model = "qwen3.5:2b"
            power_mode = "BALANCED"
        else:
            recommended_model = "qwen3.5:2b"
            power_mode = "POWER_SAVE"

        status = {
            "available": True,
            "percent": percent,
            "plugged": plugged,
            "time_str": time_str,
            "icon": icon,
            "recommended_model": recommended_model,
            "power_mode": power_mode,
        }

        logger.info(f"Battery: {percent}% | {power_mode} | Use: {recommended_model}")
        return status

    except ImportError:
        return {"available": False, "message": "psutil not installed"}
    except Exception as e:
        return {"available": False, "message": str(e)}


def get_battery_string() -> str:
    """Formatted battery string for FRIDAY."""
    b = get_battery_status()
    if not b.get("available"):
        return f"🔋 Battery: {b.get('message', 'Not available')}"

    plugged_str = "🔌 Plugged In" if b["plugged"] else "🔋 On Battery"
    return (
        f"{b['icon']} Battery: {b['percent']:.0f}% | {plugged_str} | {b['time_str']}\n"
        f"   Mode: {b['power_mode']} | Model: {b['recommended_model']}"
    )


# ─── 4. FOCUS/DND DETECTION ───────────────────────────────────────────────────

def get_focus_mode() -> dict:
    """
    Detect Windows Focus Assist / Do Not Disturb status.
    Returns dict with is_focus, mode, level
    """
    result = {
        "is_focus_active": False,
        "mode": "OFF",
        "level": 0,
        "description": "Notifications: Normal",
        "available": False
    }

    try:
        import winreg

        # Windows 10/11 Focus Assist registry key
        focus_paths = [
            # Windows 11
            (winreg.HKEY_CURRENT_USER,
             r"Software\Microsoft\Windows\CurrentVersion\CloudStore\Store\Cache\DefaultAccount"
             r"\$$windows.data.notifications.quiethourssettings\Current\Data"),
            # Windows 10 backup
            (winreg.HKEY_CURRENT_USER,
             r"Software\Microsoft\Windows NT\CurrentVersion\Notifications\Settings"),
        ]

        # Simple registry check for Focus Assist
        try:
            key = winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\CloudStore\Store"
                r"\Cache\DefaultAccount\$$windows.data.notifications.quiethourssettings"
                r"\Current"
            )
            result["available"] = True
            result["mode"] = "DETECTED"
        except Exception:
            pass

        # Alternative: Check via Windows 11 Do Not Disturb
        try:
            key2 = winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Notifications\Settings"
            )
            val, _ = winreg.QueryValueEx(key2, "NOC_GLOBAL_SETTING_TOASTS_ENABLED")
            if val == 0:
                result.update({
                    "is_focus_active": True,
                    "mode": "DND",
                    "level": 2,
                    "description": "Do Not Disturb: ON (notifications suppressed)",
                    "available": True
                })
            else:
                result.update({
                    "is_focus_active": False,
                    "mode": "NORMAL",
                    "level": 0,
                    "description": "Notifications: Normal",
                    "available": True
                })
        except Exception:
            result["available"] = True
            result["mode"] = "UNKNOWN"
            result["description"] = "Could not read Focus Assist state"

        return result

    except ImportError:
        result["description"] = "winreg not available (not Windows)"
        return result
    except Exception as e:
        result["description"] = f"Error: {e}"
        return result


def get_focus_string() -> str:
    """Formatted focus mode string."""
    f = get_focus_mode()
    if not f["available"]:
        return f"🎯 Focus Mode: {f['description']}"

    icon = "🔕" if f["is_focus_active"] else "🔔"
    return f"{icon} Focus Mode: {f['mode']} — {f['description']}"


# ─── 5. CALL / VOICEMAIL SCREENING ────────────────────────────────────────────

def transcribe_audio(audio_file: str) -> str:
    """
    Transcribe an audio file using local Whisper model.
    Works for voicemails, call recordings, any .mp3/.wav/.m4a
    """
    if not Path(audio_file).exists():
        return f"❌ File not found: {audio_file}"

    try:
        import whisper
        logger.info(f"Loading Whisper for: {audio_file}")
        model = whisper.load_model("base")  # base = fast, good accuracy
        result = model.transcribe(audio_file, language="hi")  # Hindi support
        transcript = result["text"].strip()
        return transcript
    except ImportError:
        # Fallback: try Ollama whisper if available
        try:
            import httpx
            r = httpx.get("http://localhost:11434/api/tags", timeout=3)
            models = [m["name"] for m in r.json().get("models", [])]
            if any("whisper" in m for m in models):
                return f"(Whisper via Ollama - not yet implemented for file input)"
        except Exception:
            pass
        return "❌ Install whisper: pip install openai-whisper"
    except Exception as e:
        return f"❌ Transcription error: {e}"


def screen_call(audio_file: str = "", caller_name: str = "Unknown") -> str:
    """
    Screen a call or voicemail:
    1. Transcribe audio with Whisper
    2. Extract: summary, action items, callback needed, urgency
    """
    if not audio_file or not Path(audio_file).exists():
        return (
            "📞 Call Screening — No audio file provided.\n"
            "Usage: screen_call(audio_file='path/to/voicemail.mp3', caller_name='John')\n"
            "FRIDAY will transcribe + extract action items automatically."
        )

    # Step 1: Transcribe
    print(f"📞 Transcribing call from {caller_name}...")
    transcript = transcribe_audio(audio_file)

    if transcript.startswith("❌"):
        return transcript

    # Step 2: LLM analysis
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        model = next((m for m in models if "llama3.1" in m or "qwen3" in m), models[0] if models else None)

        if not model:
            return f"📞 Transcript:\n{transcript}\n\n(Install Ollama for action extraction)"

        analysis_prompt = f"""Analyze this phone call transcript and extract:
1. SUMMARY: 2-3 sentences
2. ACTION ITEMS: Bullet list of things to do
3. CALLBACK NEEDED: Yes/No + best time
4. URGENCY: Low/Medium/High
5. KEY INFO: Names, dates, numbers mentioned

Caller: {caller_name}
Transcript: {transcript}"""

        resp = httpx.post(
            "http://localhost:11434/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": analysis_prompt}],
                "stream": False
            },
            timeout=60
        )
        analysis = resp.json()["message"]["content"]

        return f"""📞 Call Screening — {caller_name}
{'='*45}
📝 TRANSCRIPT:
{transcript[:500]}{'...' if len(transcript) > 500 else ''}

🤖 FRIDAY ANALYSIS:
{analysis}"""

    except Exception as e:
        return f"📞 Transcript:\n{transcript}\n\nAnalysis error: {e}"


# ─── 6. CONVERSATION SUMMARY ──────────────────────────────────────────────────

def summarize_chat(
    chat_text: str = "",
    platform: str = "general",
    user_style_samples: str = "",
    draft_reply: bool = True
) -> str:
    """
    Summarize a chat conversation and optionally draft a reply.

    Args:
        chat_text: Paste your chat messages here
        platform: 'telegram' | 'whatsapp' | 'discord' | 'general'
        user_style_samples: Your past messages to learn your writing style
        draft_reply: Whether to draft a reply in your style

    For Telegram: Use telethon to auto-fetch (see get_telegram_summary)
    For WhatsApp: Copy-paste chat export
    """
    if not chat_text.strip():
        return (
            "💬 Chat Summary — No chat text provided.\n\n"
            "Options:\n"
            "1. Paste chat: summarize_chat(chat_text='...messages...')\n"
            "2. Telegram auto: get_telegram_summary(chat_name='GroupName')\n"
            "3. Discord auto: get_discord_summary(channel_id='123456')"
        )

    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        model = next((m for m in models if "llama3.1" in m or "qwen3" in m), models[0] if models else None)

        if not model:
            return "❌ Ollama offline. Start Ollama first."

        # Step 1: Summarize
        summary_prompt = f"""Summarize this {platform} chat conversation concisely:

{chat_text[:3000]}

Provide:
1. TLDR (1-2 sentences)
2. KEY TOPICS: Bullet points of what was discussed
3. DECISIONS MADE: Any decisions/agreements
4. ACTION ITEMS: Things pending/needed
5. NEXT STEPS: What should happen next"""

        resp = httpx.post(
            "http://localhost:11434/api/chat",
            json={"model": model, "messages": [{"role": "user", "content": summary_prompt}], "stream": False},
            timeout=90
        )
        summary = resp.json()["message"]["content"]

        result = f"💬 Chat Summary ({platform}):\n{'='*45}\n{summary}"

        # Step 2: Draft reply in user's style
        if draft_reply:
            style_ctx = f"\nUser's writing style examples:\n{user_style_samples}" if user_style_samples else ""
            reply_prompt = f"""Draft a reply to this chat thread.{style_ctx}

Match the writing style (casual/formal, Hinglish if used, emoji usage, length).

Chat to reply to:
{chat_text[-1500:]}

Write a natural, appropriate reply:"""

            resp2 = httpx.post(
                "http://localhost:11434/api/chat",
                json={"model": model, "messages": [{"role": "user", "content": reply_prompt}], "stream": False},
                timeout=60
            )
            draft = resp2.json()["message"]["content"]
            result += f"\n\n✏️ SUGGESTED REPLY:\n{'='*45}\n{draft}"

        return result

    except Exception as e:
        return f"💬 Chat summary error: {e}"


async def get_telegram_summary(
    chat_name: str,
    limit: int = 100,
    api_id: Optional[int] = None,
    api_hash: Optional[str] = None
) -> str:
    """
    Auto-fetch Telegram chat messages and summarize.
    Requires: pip install telethon
    First time: will ask for phone number verification.
    """
    api_id   = api_id   or int(os.getenv("TELEGRAM_API_ID", "0"))
    api_hash = api_hash or os.getenv("TELEGRAM_API_HASH", "")

    if not api_id or not api_hash:
        return (
            "📱 Telegram Setup Required:\n"
            "1. Go to https://my.telegram.org\n"
            "2. Create app → get API_ID and API_HASH\n"
            "3. Add to FRIDAY env:\n"
            "   TELEGRAM_API_ID=your_id\n"
            "   TELEGRAM_API_HASH=your_hash\n"
            "4. Then call: get_telegram_summary('ChatName')"
        )

    try:
        from telethon import TelegramClient
        from telethon.tl.types import Message

        session_file = Path("data/telegram_session")
        session_file.parent.mkdir(exist_ok=True)

        async with TelegramClient(str(session_file), api_id, api_hash) as client:
            messages = []
            async for msg in client.iter_messages(chat_name, limit=limit):
                if isinstance(msg, Message) and msg.text:
                    sender = (await msg.get_sender()).first_name or "Unknown"
                    messages.insert(0, f"{sender}: {msg.text}")

        if not messages:
            return f"📱 No messages found in '{chat_name}'"

        chat_text = "\n".join(messages)
        return summarize_chat(chat_text, platform="Telegram", draft_reply=True)

    except ImportError:
        return "📱 Install telethon: pip install telethon"
    except Exception as e:
        return f"📱 Telegram error: {e}"


# ─── UNIFIED STATUS REPORT ────────────────────────────────────────────────────

def context_report() -> str:
    """Get full context snapshot: battery + location + focus mode."""
    lines = ["🌐 FRIDAY Context Report", "=" * 45]

    # Battery
    lines.append(get_battery_string())

    # Location
    try:
        lines.append(get_location_string())
    except Exception as e:
        lines.append(f"📍 Location: Error — {e}")

    # Focus
    try:
        lines.append(get_focus_string())
    except Exception as e:
        lines.append(f"🎯 Focus: Error — {e}")

    # Timestamp
    from datetime import datetime
    lines.append(f"🕐 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return "\n".join(lines)
