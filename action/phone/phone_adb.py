import logging
import subprocess
import time
import os
from typing import Optional

logger = logging.getLogger("FRIDAY.PhoneADB")

ADB_PATH = os.environ.get("ADB_PATH", "adb")


class ADBBridge:
    """ADB-based phone control — SMS, calls, contacts, app launch, intents."""

    def __init__(self):
        self._device_serial: Optional[str] = None

    # ── Device Management ──────────────────────────────────────────────────

    def devices(self) -> list[dict]:
        """List connected devices."""
        out = self._raw("devices -l")
        lines = [l.strip() for l in out.splitlines() if l.strip() and not l.startswith("List")]
        result = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 2 and parts[1] != "unauthorized":
                serial = parts[0]
                model = ""
                for p in parts:
                    if p.startswith("model:"):
                        model = p.replace("model:", "")
                result.append({"serial": serial, "model": model, "status": parts[1]})
        return result

    def connect(self, serial: Optional[str] = None) -> str:
        """Set active device. If no serial, picks first available."""
        devs = self.devices()
        if not devs:
            return "NO_DEVICE"
        if serial:
            for d in devs:
                if d["serial"] == serial:
                    self._device_serial = serial
                    return f"Connected to {serial}"
            return f"DEVICE_NOT_FOUND:{serial}"
        self._device_serial = devs[0]["serial"]
        return f"Connected to {devs[0]['serial']} ({devs[0]['model']})"

    @property
    def is_connected(self) -> bool:
        if not self._device_serial:
            return False
        for d in self.devices():
            if d["serial"] == self._device_serial:
                return True
        return False

    # ── SMS ────────────────────────────────────────────────────────────────

    def send_sms(self, phone: str, message: str) -> str:
        """Send SMS via ADB intent."""
        if not self.is_connected:
            return "NO_DEVICE"
        encoded = message.replace(" ", "%s").replace("'", "\\'")
        cmd = (
            f'shell am start -a android.intent.action.SENDTO '
            f'-d sms:{phone} --es sms_body "{encoded}" '
            f'--ez exit_on_sent true'
        )
        self._raw(cmd)
        time.sleep(0.5)
        cmd2 = f'shell input keyevent 22 && input keyevent 22 && input keyevent 66'
        self._raw(cmd2)
        return f"SMS sent to {phone}"

    def send_sms_direct(self, phone: str, message: str) -> str:
        """Send SMS directly via service call (works on most Android 10+)."""
        if not self.is_connected:
            return "NO_DEVICE"
        encoded_msg = message.replace(" ", "\\ ").replace("'", "\\'")
        cmd = (
            f'shell service call isms 7 i32 0 s16 "com.android.mms.service" '
            f's16 "{phone}" s16 "null" s16 "{encoded_msg}" s16 "null" s16 "null"'
        )
        out = self._raw(cmd)
        return f"SMS sent to {phone}" if "Error" not in out else f"SMS failed: {out}"

    def read_sms(self, filter_text: str = "", limit: int = 10) -> list[dict]:
        """Read SMS inbox via content provider."""
        if not self.is_connected:
            return []
        cmd = f'shell content query --uri content://sms/inbox --projection address,body,date --sort "date DESC" --limit {limit}'
        out = self._raw(cmd)
        messages = []
        current = {}
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("Row"):
                if current and ("body" in current or "address" in current):
                    if not filter_text or filter_text.lower() in current.get("body", "").lower():
                        messages.append(current)
                current = {}
            elif "=" in line:
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip()
                if val.startswith("Row:"):
                    continue
                if val in ("null",):
                    continue
                current[key] = val
        if current and ("body" in current or "address" in current):
            if not filter_text or filter_text.lower() in current.get("body", "").lower():
                messages.append(current)
        return messages

    # ── Calls ──────────────────────────────────────────────────────────────

    def make_call(self, phone: str) -> str:
        """Make a phone call via ADB intent."""
        if not self.is_connected:
            return "NO_DEVICE"
        cmd = f'shell am start -a android.intent.action.CALL -d tel:{phone}'
        self._raw(cmd)
        return f"Calling {phone}..."

    def get_call_log(self, limit: int = 20) -> list[dict]:
        """Read call log via content provider."""
        if not self.is_connected:
            return []
        cmd = f'shell content query --uri content://call_log/calls --projection number,type,duration,date --sort "date DESC" --limit {limit}'
        out = self._raw(cmd)
        calls = []
        current = {}
        type_map = {"1": "INCOMING", "2": "OUTGOING", "3": "MISSED"}
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("Row"):
                if current:
                    calls.append(current)
                current = {}
            elif "=" in line:
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip()
                if val in ("null",) or val.startswith("Row:"):
                    continue
                if key == "type":
                    val = type_map.get(val, val)
                current[key] = val
        if current:
            calls.append(current)
        return calls

    # ── Contacts ──────────────────────────────────────────────────────────

    def get_contacts(self, query: str = "") -> list[dict]:
        """Read contacts via content provider."""
        if not self.is_connected:
            return []
        cmd = 'shell content query --uri content://contacts/phones --projection display_name,number'
        out = self._raw(cmd)
        contacts = []
        current = {}
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("Row"):
                if current.get("display_name") or current.get("number"):
                    if not query or query.lower() in current.get("display_name", "").lower() or query.lower() in current.get("number", "").lower():
                        contacts.append(current)
                current = {}
            elif "=" in line:
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip()
                if val in ("null",) or val.startswith("Row:"):
                    continue
                current[key] = val
        if current.get("display_name") or current.get("number"):
            if not query or query.lower() in current.get("display_name", "").lower() or query.lower() in current.get("number", "").lower():
                contacts.append(current)
        return contacts

    # ── App Control ───────────────────────────────────────────────────────

    def launch_app(self, package: str, activity: str = "") -> str:
        """Launch an Android app by package name."""
        if not self.is_connected:
            return "NO_DEVICE"
        if activity:
            cmd = f'shell am start -n {package}/{activity}'
        else:
            cmd = f'shell monkey -p {package} -c android.intent.category.LAUNCHER 1'
        out = self._raw(cmd)
        if "Error" in out:
            return f"App launch failed: {out}"
        return f"Launched {package}"

    def get_installed_apps(self, filter_str: str = "") -> list[dict]:
        """List installed packages."""
        if not self.is_connected:
            return []
        cmd = 'shell pm list packages -3'
        out = self._raw(cmd)
        apps = []
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("package:"):
                pkg = line.replace("package:", "")
                if not filter_str or filter_str.lower() in pkg.lower():
                    apps.append({"package": pkg})
        return apps

    def open_url(self, url: str) -> str:
        """Open a URL in the default browser."""
        if not self.is_connected:
            return "NO_DEVICE"
        cmd = f'shell am start -a android.intent.action.VIEW -d "{url}"'
        self._raw(cmd)
        return f"Opened URL: {url}"

    def open_settings(self, panel: str = "") -> str:
        """Open Android Settings, optionally to a specific panel."""
        if not self.is_connected:
            return "NO_DEVICE"
        if panel:
            cmd = f'shell am start -a android.settings.{panel.upper()}_SETTINGS'
        else:
            cmd = 'shell am start -a android.settings.SETTINGS'
        self._raw(cmd)
        return f"Opened Settings"

    # ── Device Info ──────────────────────────────────────────────────────

    def get_device_info(self) -> dict:
        """Get device information."""
        if not self.is_connected:
            return {"error": "NO_DEVICE"}
        info = {}
        props = [
            ("model", "ro.product.model"),
            ("manufacturer", "ro.product.manufacturer"),
            ("android_version", "ro.build.version.release"),
            ("sdk", "ro.build.version.sdk"),
            ("battery", ""),
            ("network", ""),
        ]
        for key, prop in props:
            if prop:
                val = self._raw(f"shell getprop {prop}").strip()
                info[key] = val if val else "unknown"
        try:
            bat = self._raw("shell dumpsys battery | findstr /i level").strip()
            info["battery"] = bat.split(":")[-1].strip() + "%" if ":" in bat else "unknown"
        except Exception:
            info["battery"] = "unknown"
        # Network
        try:
            net = self._raw("shell dumpsys telephony registry | findstr /i \"mDataNetworkType mPhoneType\"").strip()
            info["network"] = net[:60] if net else "unknown"
        except Exception:
            info["network"] = "unknown"
        return info

    def screenshot(self, save_path: str = "phone_screen.png") -> str:
        """Capture phone screen via ADB."""
        if not self.is_connected:
            return "NO_DEVICE"
        self._raw(f"shell screencap -p /sdcard/friday_screen.png")
        self._raw(f"pull /sdcard/friday_screen.png {save_path}")
        if os.path.exists(save_path):
            return save_path
        return "SCREENSHOT_FAILED"

    # ── Raw ADB ──────────────────────────────────────────────────────────

    def _raw(self, args: str) -> str:
        cmd = f"{ADB_PATH} -s {self._device_serial} {args}" if self._device_serial else f"{ADB_PATH} {args}"
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=15, shell=True
            )
            return result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            return "TIMEOUT"
        except FileNotFoundError:
            return "ADB_NOT_FOUND"
        except Exception as e:
            return f"ADB_ERROR:{e}"


adb_bridge = ADBBridge()

__all__ = ["adb_bridge", "ADBBridge"]
