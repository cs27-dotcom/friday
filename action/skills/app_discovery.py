import logging
import os
import shutil
import subprocess
import winreg
from functools import lru_cache
from typing import Iterable, Optional

logger = logging.getLogger("FRIDAY.Action.Discovery")

APP_ALIASES = {
    "chrome": ["chrome", "google chrome", "chrome kholo", "chrome open"],
    "whatsapp": ["whatsapp", "whatsapp desktop", "whatsapp kholo"],
    "calculator": ["calculator", "calc", "calculator kholo"],
    "notepad": ["notepad", "notepad kholo"],
    "discord": ["discord", "discord kholo"],
    "notion": ["notion", "notion kholo"],
    "code": ["vs code", "vscode", "visual studio code", "code", "vs code kholo"],
    "excel": ["excel", "ms excel", "microsoft excel"],
    "word": ["word", "ms word", "microsoft word"],
    "powerpoint": ["powerpoint", "ppt", "microsoft powerpoint"],
    "spotify": ["spotify", "spotify kholo"],
    "photos": ["photos", "microsoft photos"],
    "explorer": ["file explorer", "explorer", "folders"],
}

EXECUTABLE_HINTS = {
    "chrome": ["chrome.exe"],
    "whatsapp": ["WhatsApp.exe", "app.exe"],
    "calculator": ["calculator.exe", "win32calc.exe"],
    "notepad": ["notepad.exe"],
    "discord": ["Discord.exe", "Update.exe"],
    "notion": ["Notion.exe"],
    "code": ["Code.exe", "code.exe"],
    "excel": ["EXCEL.EXE"],
    "word": ["WINWORD.EXE"],
    "powerpoint": ["POWERPNT.EXE"],
    "spotify": ["Spotify.exe"],
    "photos": ["Photos.exe"],
    "explorer": ["explorer.exe"],
}

STORE_AUMIDS = {
    "calculator": "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App",
    "photos": "Microsoft.Windows.Photos_8wekyb3d8bbwe!App",
    "notepad": "Microsoft.WindowsNotepad_8wekyb3d8bbwe!App",
    "mail": "microsoft.windowscommunicationsapps_8wekyb3d8bbwe!microsoft.windowslive.mail",
    "camera": "Microsoft.WindowsCamera_8wekyb3d8bbwe!App",
    "paint": "Microsoft.Paint_8wekyb3d8bbwe!App",
}

FOLDER_ALIASES = {
    "desktop": ["desktop"],
    "documents": ["documents", "docs", "document"],
    "downloads": ["downloads", "download"],
    "pictures": ["pictures", "photos folder", "images"],
    "music": ["music", "songs"],
    "videos": ["videos", "movies"],
    "home": ["home", "profile", "user profile"],
    "temp": ["temp", "temporary"],
    "localappdata": ["localappdata", "local appdata"],
    "roamingappdata": ["roaming", "appdata", "roaming appdata"],
    "programfiles": ["program files"],
    "programfilesx86": ["program files x86", "program files (x86)"],
    "startmenu": ["start menu"],
    "startup": ["startup"],
    "publicdesktop": ["public desktop"],
    "publicdocuments": ["public documents"],
}


def normalize_app_name(app_name: str) -> str:
    if not app_name:
        return ""

    text = app_name.lower().strip()
    for token in ["kholo", "open", "launch", "start", "run", "chalao", "please", "karo"]:
        text = text.replace(token, " ")
    text = " ".join(text.split())

    for canonical, aliases in APP_ALIASES.items():
        if text == canonical or any(alias in text for alias in aliases):
            return canonical

    return text


def candidate_executables(app_name: str) -> list[str]:
    canonical = normalize_app_name(app_name)
    hints = EXECUTABLE_HINTS.get(canonical, [canonical])
    result: list[str] = []

    for item in hints:
        exe = item if item.lower().endswith(".exe") else f"{item}.exe"
        if exe not in result:
            result.append(exe)

    return result


def _safe_registry_value(root, subkey: str, value_name: str = "") -> Optional[str]:
    try:
        with winreg.OpenKey(root, subkey) as key:
            value, _ = winreg.QueryValueEx(key, value_name)
            if isinstance(value, str) and value.strip():
                return value.strip().strip('"')
    except FileNotFoundError:
        return None
    except OSError:
        return None
    return None


def _registry_candidates(exe_name: str) -> Iterable[str]:
    keys = [
        rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}",
        rf"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}",
    ]

    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for key in keys:
            default_path = _safe_registry_value(root, key, "")
            if default_path:
                yield default_path

            path_dir = _safe_registry_value(root, key, "Path")
            if path_dir:
                yield os.path.join(path_dir, exe_name)


def _common_search_roots() -> list[str]:
    roots = [
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("LocalAppData", ""),
        os.path.join(os.environ.get("LocalAppData", ""), "Programs"),
        os.path.join(os.environ.get("AppData", ""), "Local", "Programs"),
        os.path.join(os.environ.get("UserProfile", ""), "AppData", "Local", "Microsoft", "WindowsApps"),
        r"C:\ProgramData\chocolatey\bin",
    ]
    return [r for r in roots if r and os.path.exists(r)]


def _walk_for_executable(exe_name: str, max_depth: int = 3) -> Optional[str]:
    exe_lower = exe_name.lower()

    for base_dir in _common_search_roots():
        base_depth = base_dir.rstrip(os.sep).count(os.sep)
        try:
            for root_dir, dirs, files in os.walk(base_dir):
                current_depth = root_dir.rstrip(os.sep).count(os.sep) - base_depth
                if current_depth > max_depth:
                    dirs[:] = []
                    continue

                lower_files = {f.lower(): f for f in files}
                if exe_lower in lower_files:
                    return os.path.join(root_dir, lower_files[exe_lower])
        except Exception:
            continue

    return None


def _which_hit(exe_name: str) -> Optional[str]:
    direct = shutil.which(exe_name)
    if direct and os.path.exists(direct):
        return direct

    try:
        result = subprocess.check_output(
            ["where", exe_name],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
        for line in result.splitlines():
            line = line.strip().strip('"')
            if line and os.path.exists(line):
                return line
    except Exception:
        pass

    return None


@lru_cache(maxsize=256)
def get_app_path(app_name: str) -> Optional[str]:
    canonical = normalize_app_name(app_name)
    if not canonical:
        return None

    for exe_name in candidate_executables(canonical):
        for candidate in _registry_candidates(exe_name):
            if candidate and os.path.exists(candidate):
                logger.info("Found path for %s via registry: %s", canonical, candidate)
                return candidate

        hit = _which_hit(exe_name)
        if hit:
            logger.info("Found path for %s via PATH/where: %s", canonical, hit)
            return hit

        walked = _walk_for_executable(exe_name)
        if walked and os.path.exists(walked):
            logger.info("Found path for %s via filesystem walk: %s", canonical, walked)
            return walked

    logger.info("No executable path found for %s", canonical)
    return None


def is_store_app(app_name: str) -> Optional[str]:
    canonical = normalize_app_name(app_name)
    return STORE_AUMIDS.get(canonical)


def resolve_known_folder_path(name: str) -> Optional[str]:
    if not name:
        return None

    if os.path.isdir(name):
        return os.path.abspath(name)

    text = name.strip().lower()

    mapping = {
        "desktop": os.path.join(os.path.expanduser("~"), "Desktop"),
        "documents": os.path.join(os.path.expanduser("~"), "Documents"),
        "downloads": os.path.join(os.path.expanduser("~"), "Downloads"),
        "pictures": os.path.join(os.path.expanduser("~"), "Pictures"),
        "music": os.path.join(os.path.expanduser("~"), "Music"),
        "videos": os.path.join(os.path.expanduser("~"), "Videos"),
        "home": os.path.expanduser("~"),
        "temp": os.environ.get("TEMP", ""),
        "localappdata": os.environ.get("LocalAppData", ""),
        "roamingappdata": os.environ.get("AppData", ""),
        "programfiles": os.environ.get("ProgramFiles", ""),
        "programfilesx86": os.environ.get("ProgramFiles(x86)", ""),
        "startmenu": os.path.join(os.environ.get("AppData", ""), r"Microsoft\Windows\Start Menu"),
        "startup": os.path.join(os.environ.get("AppData", ""), r"Microsoft\Windows\Start Menu\Programs\Startup"),
        "publicdesktop": os.path.join(os.environ.get("Public", r"C:\Users\Public"), "Desktop"),
        "publicdocuments": os.path.join(os.environ.get("Public", r"C:\Users\Public"), "Documents"),
    }

    for canonical, aliases in FOLDER_ALIASES.items():
        if text == canonical or any(alias == text for alias in aliases):
            path = mapping.get(canonical)
            if path and os.path.exists(path):
                return os.path.abspath(path)

    return None


def discovery_report(app_name: str) -> dict:
    canonical = normalize_app_name(app_name)
    return {
        "input": app_name,
        "canonical": canonical,
        "path": get_app_path(canonical),
        "store_aumid": is_store_app(canonical),
        "candidates": candidate_executables(canonical),
    }