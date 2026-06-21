import logging
from langchain_core.tools import tool

from action.phone.phone_adb import adb_bridge

logger = logging.getLogger("FRIDAY.PhoneTools")


def _ensure_device() -> str | None:
    """Returns None if OK, error string if failed."""
    if adb_bridge._device_serial and adb_bridge.is_connected:
        return None
    result = adb_bridge.connect()
    if result == "NO_DEVICE":
        return "No Android phone connected. Plug in USB and enable USB Debugging.\n  Steps: Settings → About Phone → Tap 'Build Number' 7x → Settings → Developer Options → USB Debugging ON"
    if result.startswith("DEVICE_NOT_FOUND"):
        return f"Device '{adb_bridge._device_serial}' not found. Connect the phone first."
    return None


@tool
def phone_connect(serial: str = "") -> str:
    """
    Connect to an Android phone via ADB.
    
    serial: (Optional) Device serial number. If empty, auto-picks first connected device.
    
    First run 'adb devices' to see connected devices.
    Phone must have USB Debugging enabled (Settings → Developer Options).
    
    Example: phone_connect() or phone_connect('RZ8N20C6R0Z')
    """
    result = adb_bridge.connect(serial) if serial else adb_bridge.connect()
    if result == "NO_DEVICE":
        return "❌ No Android phone detected.\n\n  Please:\n  1. Connect phone via USB\n  2. Enable Developer Options: Settings → About Phone → Tap 'Build Number' 7x\n  3. Enable USB Debugging: Settings → Developer Options → USB Debugging ON\n  4. Accept the 'Allow USB debugging?' prompt on your phone\n  5. Run 'phone_connect()' again"
    return f"✅ {result}"


@tool
def phone_status() -> str:
    """
    Show connected Android phone status.
    Returns: device model, Android version, battery level, network type.
    Also shows whether ADB is connected and ready.
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"

    info = adb_bridge.get_device_info()
    return (
        f"📱 Phone Status:\n"
        f"  Model: {info.get('model', 'unknown')}\n"
        f"  Manufacturer: {info.get('manufacturer', 'unknown')}\n"
        f"  Android: {info.get('android_version', 'unknown')} (SDK {info.get('sdk', '?')})\n"
        f"  Battery: {info.get('battery', 'unknown')}\n"
        f"  Network: {info.get('network', 'unknown')}"
    )


@tool
def phone_send_sms(phone: str, message: str) -> str:
    """
    Send an SMS message to a phone number via the connected Android device.
    
    phone: Recipient phone number (with country code, e.g. '+9198xxxxxxxx')
    message: Text to send
    
    Example: phone_send_sms('+9198xxxxxxxx', 'Call me when you get this')
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    result = adb_bridge.send_sms(phone, message)
    if result.startswith("SMS sent"):
        return f"✅ {result}"
    return f"❌ {result}"


@tool
def phone_read_sms(filter_text: str = "", limit: int = 10) -> str:
    """
    Read SMS inbox from the connected Android phone.
    
    filter_text: (Optional) Show only messages containing this text
    limit: Max messages to return (default: 10)
    
    Example: phone_read_sms() or phone_read_sms('OTP') or phone_read_sms('bank', 5)
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    messages = adb_bridge.read_sms(filter_text, limit)
    if not messages:
        return "📭 No SMS messages found."
    lines = [f"📨 Inbox ({len(messages)} messages):"]
    for i, msg in enumerate(messages, 1):
        from_addr = msg.get("address", "unknown")
        body = msg.get("body", "")[:120]
        lines.append(f"\n  [{i}] From: {from_addr}")
        lines.append(f"       {body}")
    return "\n".join(lines)


@tool
def phone_make_call(phone: str) -> str:
    """
    Make a phone call via the connected Android device.
    Opens the phone dialer and initiates the call.
    
    phone: Phone number to call (e.g. '+9198xxxxxxxx')
    
    Example: phone_make_call('+9198xxxxxxxx')
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    result = adb_bridge.make_call(phone)
    return f"📞 {result}"


@tool
def phone_call_log(limit: int = 20) -> str:
    """
    Read recent call history from the connected Android phone.
    
    limit: Max entries to return (default: 20)
    
    Returns: call type (INCOMING/OUTGOING/MISSED), number, duration, date
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    calls = adb_bridge.get_call_log(limit)
    if not calls:
        return "📞 No call log entries found."
    lines = [f"📞 Recent Calls ({len(calls)}):"]
    for i, call in enumerate(calls, 1):
        num = call.get("number", "unknown")
        ctype = call.get("type", "?")
        dur = call.get("duration", "0")
        lines.append(f"  [{i}] {ctype}  {num}  ({dur}s)")
    return "\n".join(lines)


@tool
def phone_contacts(query: str = "") -> str:
    """
    Read contacts from the connected Android phone.
    
    query: (Optional) Search filter — show only contacts matching this name or number
    
    Example: phone_contacts() or phone_contacts('Amit')
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    contacts = adb_bridge.get_contacts(query)
    if not contacts:
        return "📇 No contacts found."
    lines = [f"📇 Contacts ({len(contacts)}):"]
    for c in contacts:
        name = c.get("display_name", "(no name)")
        num = c.get("number", "")
        lines.append(f"  {name}: {num}")
    return "\n".join(lines)


@tool
def phone_launch_app(package: str, activity: str = "") -> str:
    """
    Launch an app on the connected Android phone.
    
    package: Android package name (e.g. 'com.whatsapp', 'com.google.android.apps.maps')
    activity: (Optional) Specific activity to launch. If empty, launches main activity.
    
    Example: phone_launch_app('com.whatsapp') or phone_launch_app('com.google.android.apps.maps')
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    return adb_bridge.launch_app(package, activity)


@tool
def phone_installed_apps(filter_str: str = "") -> str:
    """
    List user-installed apps on the connected Android phone.
    
    filter_str: (Optional) Show only apps with this in the package name
    
    Example: phone_installed_apps() or phone_installed_apps('whatsapp')
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    apps = adb_bridge.get_installed_apps(filter_str)
    if not apps:
        return "No apps found."
    lines = [f"📱 Apps ({len(apps)}):"]
    for a in apps:
        lines.append(f"  {a['package']}")
    return "\n".join(lines)


@tool
def phone_open_url(url: str) -> str:
    """
    Open a URL in the default browser on the connected Android phone.
    
    url: Full URL to open (e.g. 'https://google.com')
    
    Example: phone_open_url('https://google.com')
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    return adb_bridge.open_url(url)


@tool
def phone_screenshot(save_path: str = "phone_screen.png") -> str:
    """
    Take a screenshot of the connected Android phone screen.
    The image is saved to your PC.
    
    save_path: Where to save the screenshot (default: 'phone_screen.png')
    
    Example: phone_screenshot() or phone_screenshot('data/phone_screen.png')
    """
    err = _ensure_device()
    if err:
        return f"❌ {err}"
    path = adb_bridge.screenshot(save_path)
    if path == "NO_DEVICE":
        return "❌ No phone connected."
    if path == "SCREENSHOT_FAILED":
        return "❌ Screenshot failed."
    return f"📸 Screenshot saved to {path}"


phone_tools = [
    phone_connect,
    phone_status,
    phone_send_sms,
    phone_read_sms,
    phone_make_call,
    phone_call_log,
    phone_contacts,
    phone_launch_app,
    phone_installed_apps,
    phone_open_url,
    phone_screenshot,
]
