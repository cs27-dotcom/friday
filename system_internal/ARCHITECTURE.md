# FRIDAY Architecture — Production Multi-Layer Automation Agent

## Anchored Summary

### Done
- **Desktop automation**: UIA-first (uiautomation) — sub-ms COM queries, no HTTP overhead.
- **Web automation**: Playwright-first — auto-wait, state classification, session persistence, recovery ladder.
- **WhatsApp bridge**: piwapp native Web API — WebSocket, persistent QR session, persona routing, background listener.
- **Phone control (planned)**: ADB + scrcpy — assist-first, no autonomous background control.
- **LLM orchestration**: LangGraph state machine — single brain (`cognition/llm_engine.py`), dumb executors.
- **Vision**: Tesseract OCR + Ollama LLaVA — local only, last resort fallback.
- **Verify engine**: Observe → Act → Verify → Recover — built into every action.
- **Causal & long-term memory**: ChromaDB + SQLite — fully local, no cloud dependency.
- **Docker sandbox** (`action/sandbox/docker_sandbox.py`): Ephemeral Docker containers as primary code execution sandbox. Non-root user (1000:1000), CPU/RAM/PIDs limits, network off by default, external timeout watchdog (kills on timeout). Supports Python (`python:3.12-slim`) and Node.js (`node:22-slim`). pip install support with optional network. Base64-safe code injection. Full unrestricted execution — os, sys, subprocess, socket, any import allowed.
- **RestrictedPython blocklist loosened**: `os`, `subprocess`, `socket`, `threading`, `ctypes`, `ftplib`, `smtplib`, `urllib`, `requests`, `http` removed from `BLOCKED_MODULES`. `open` removed from `BLOCKED_CALLS`. `_ALLOWED_IMPORTS` expanded with `os`, `base64`, `binascii`, `hashlib`, `textwrap`. `safe_builtins` includes `open`, `bytes`, `bytearray`.
- **`execute_safe_code` updated**: Docker sandbox tried first, RestrictedPython fallback if Docker unavailable. New params: `pip_packages` (comma-separated), `timeout` (default 30), `network` (default False). System prompt updated to reflect unrestricted execution.
- **6/6 Docker sandbox tests passed**: os, json, file write, base64, pip install (requests), Node.js execution.

### Critical Context
- **Sandbox allowed imports** (Docker path — primary): No restrictions. Full Python, any import, any call.
- **Sandbox allowed imports** (RestrictedPython fallback only): `math`, `statistics`, `json`, `re`, `datetime`, `time`, `itertools`, `functools`, `collections`, `random`, `string`, `decimal`, `fractions`, `cmath`, `numbers`, `operator`, `bisect`, `heapq`, `array`, `enum`, `dataclasses`, `os`, `base64`, `binascii`, `hashlib`, `textwrap`. Blocked: `eval`, `exec`, `compile`, `importlib`, `multiprocessing`, `signal`, `pickle`, `marshal`. This only applies when Docker is unavailable.
- **Every action verifies**: No silent failures — recovery ladder always ends at human checkpoint.
- **Per-session isolation**: Independent browser contexts, no cross-workflow contamination.
- **One brain**: Only `cognition/llm_engine.py` + `nexus/bus/bridge.py` make decisions. Modules are dumb executors.

### Next Steps
- [ ] **Phone control** — implement `action/phone/` with ADB bridge + scrcpy mirroring + visual verify
- [ ] **WebView Bridge** — reuse Playwright engine for WebView-based mobile apps
- [ ] **Expand test coverage** — sandbox, phone, recovery ladder edge cases
- [ ] **Add managed tool database** — index + cache for LATM-generated tools
- [ ] **Multi-session orchestration** — parallel workflows across desktop + web + phone

## Directory Structure (Actual)

```
friday/
├── action/                    # Execution layer — all tools & engines
│   ├── desktop/               # UIA-first Windows desktop automation
│   │   └── uia_engine.py      # UIATreeReader, DesktopActionService
│   ├── web/                   # Playwright-first web automation
│   │   ├── web_engine.py      # WebAgent: session, locator, verify, recovery
│   │   ├── web_flow.py        # WebFlowEngine: multi-step typed workflows
│   │   └── web_tools.py       # 25 LangChain @tool wrappers
│   ├── adapters/              # App-specific adapters (Chrome, etc.)
│   │   ├── base_adapter.py    # AppAdapter registry
│   │   └── chrome_adapter.py  # Chrome/Edge known controls + workflows
│   ├── registry/              # Tool registration & routing
│   │   ├── action_bridge.py   # 106+ tool registration
│   │   ├── skill_router.py    # Skill confidence routing
│   │   └── mcp_bridge.py      # MCP server integration
│   ├── tools/                 # Legacy & lifestyle tools
│   │   ├── lifestyle_engine.py
│   │   ├── parallel_engine.py
│   │   ├── safe_sandbox.py
│   │   ├── context_engine.py
│   │   ├── swarm_tools.py
│   │   └── archive_engine.py
│   ├── skills/                # Specialized skill engines
│   │   ├── app_engine.py
│   │   ├── vision_engine.py
│   │   ├── iot_engine.py
│   │   └── web_search.py
│   ├── verify_engine.py       # Observe → Act → Verify → Recover loop
│   └── vision_fallback.py     # OCR (tesseract) + LLaVA + screenshot
│
├── nexus/                     # Integration bus
│   ├── bus/
│   │   └── bridge.py          # LangGraph bridge, system prompt, tool dispatch
│   ├── whatsapp_edge/         # Native WhatsApp Web API (piwapp)
│   │   └── whatsapp_bridge.py # QR pair, send/recv, persona routing, queue
│   └── watchdog/
│       └── validator.py       # Health check & dependency audit
│
├── cognition/                 # LLM layer
│   └── models/
│       └── llm_engine.py      # Brain: multi-provider LLM dispatch
│
├── memory/                    # Persistence
│   ├── causal/                # Episodic memory (ChromaDB)
│   ├── long_term/             # Vector engine (ChromaDB)
│   └── sql_memory.py          # Structured memory (SQLite)
│
├── perception/                # Input sensing
│   └── feedback/
│       └── voice_engine.py    # STT (SpeechRecognition) + TTS
│
└── system_internal/           # Config, docs, prompts, tests
    ├── ARCHITECTURE.md
    ├── config/
    ├── prompts/
    └── tests/
```

---

## Layered Architecture

```
                    ┌─────────────────────────────────┐
                    │        User Input (CLI/Voice)     │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │      nexus/bus/bridge.py          │
                    │   LangGraph orchestrator +        │
                    │   system prompt + tool dispatch   │
                    └──────┬────────┬────────┬─────────┘
                           │        │        │
              ┌────────────▼──┐ ┌──▼────┐ ┌─▼──────────┐
              │  cognition/   │ │action/│ │  memory/   │
              │  LLM Engine   │ │Tools  │ │ Persistence │
              └───────────────┘ └──┬────┘ └────────────┘
                                   │
                    ┌──────────────┼──────────────────┐
                    │              │                   │
              ┌─────▼─────┐ ┌─────▼─────┐ ┌─────────▼──┐
              │  Desktop   │ │    Web    │ │   Phone    │
              │  (UIA)     │ │(Playwright)│ │  (ADB +    │
              │            │ │           │ │  scrcpy)   │
              └────────────┘ └───────────┘ └────────────┘
```

---

## Core Design Principles

### 1. UI Automation: DOM/UIA First, Vision Last
| Layer | Technology | When |
|---|---|---|
| Desktop | Microsoft UI Automation (uiautomation) | 99% of Windows controls |
| Web | Playwright (testid > role+name > label > text > css) | All web pages |
| Phone | ADB shell + scrcpy mirroring | Android control |
| Vision | OCR (tesseract) + LLaVA (Ollama) | Only when UIA/DOM/ADB fails |

### 2. Auto-Verify Built Into Every Action
Every `click()`, `fill()`, `navigate()` automatically runs `_auto_verify()`:
- Checks `expected_url_contains`, `expected_text`
- Classifies page state: success / error / OTP / auth / CAPTCHA / modal
- Surfaces state in result string — LLM always knows what happened

### 3. Recovery Ladder (Never Silent Fail)
```
Attempt 0: Primary action with normal timeout
Attempt 1: Re-query DOM with longer timeout
Attempt 2: Refresh page + retry
Attempt 3: Human checkpoint (BLOCKED status)
```

### 4. Session Persistence
- Playwright: `storage_state` (cookies + localStorage) saved per `session_id`
- Desktop: No session state (OS handles this)
- Phone: App state save/restore via ADB + screenshot verification

### 5. Human Checkpoints
For OTP/2FA/CAPTCHA/confirmations:
- FRIDAY pre-fills fields then pauses (BLOCKED)
- User completes manually
- FRIDAY resumes via `resume_from_checkpoint` / retry

### 6. Per-Session Isolation
Each `session_id` gets independent browser context with separate cookies/storage. Prevents cross-workflow contamination.

---

## Tool Inventory (106+ Total)

### Desktop (8 tools)
`desktop_scan`, `desktop_click`, `desktop_type_text`, `desktop_get_text`, `desktop_focus`, `desktop_launch`, `desktop_list_elements`, `desktop_verify`

### Web (25 tools)
`web_navigate`, `web_click`, `web_fill`, `web_get_text`, `web_extract_structured`, `web_scroll`, `web_press_key`, `web_select`, `web_wait`, `web_handle_dialog`, `web_new_tab`, `web_switch_tab`, `web_screenshot`, `web_verify`, `web_run_flow`, `web_classify_state`, `web_save_session`, `web_list_sessions`, `web_step_history`, `web_wait`

### WhatsApp (8 tools)
`whatsapp_pair`, `whatsapp_native_send`, `whatsapp_native_group_send`, `whatsapp_listen_background`, `whatsapp_check_messages`, `whatsapp_mark_read`, `whatsapp_set_persona`, `whatsapp_edge_status`

### Vision (2 tools)
`scan_screen_content`, `system_vision`

### Verify (4 tools)
`verify_desktop`, `verify_web`, `safe_desktop_click`, `execute_with_verify`

### Legacy (20+ tools)
System commands, email, calendar, coding, file ops, context, battery, recommendations, privacy audit, translate, fleet dispatch, etc.

---

## Phone Control Layer

### Architecture

```
                    ┌──────────────────────────┐
                    │   action/phone/ (planned)  │
                    │                           │
                    │  ┌─────────────────────┐  │
                    │  │  phone_adb.py        │  │
                    │  │  ADB shell:          │  │
                    │  │  SMS, calls,         │  │
                    │  │  contacts, app       │  │
                    │  │  launch, intents     │  │
                    │  └──────────┬──────────┘  │
                    │             │              │
                    │  ┌──────────▼──────────┐  │
                    │  │  phone_scrcpy.py     │  │
                    │  │  Mirror + screenshot │  │
                    │  │  + visual verify      │  │
                    │  └──────────┬──────────┘  │
                    │             │              │
                    │  ┌──────────▼──────────┐  │
                    │  │  phone_verify.py     │  │
                    │  │  OCR → expected      │  │
                    │  │  state match         │  │
                    │  └─────────────────────┘  │
                    └──────────────────────────┘
```

### Layers

| Layer | Method | Capabilities |
|---|---|---|
| 0. Zero-setup | Windows Phone Link (YourPhone) UIA | SMS send/read (brittle, but no config) |
| 1. ADB Bridge | `adb shell` commands | SMS send/read, call log, contacts, app launch, intents, screenshots |
| 2. Mirroring | scrcpy (over ADB) | Screen mirror, tap simulation, visual automation |
| 3. WebView Bridge | Chrome DevTools Protocol | Reuse Playwright engine for WebView-based apps |
| 4. Verification | OCR + LLaVA | Visual confirmation after every ADB action |

### Control Modes

| Mode | Default | Behavior |
|---|---|---|
| **Assist** (default) | ✅ | FRIDAY explains what to tap/type, highlights on scrcpy overlay. User performs action. |
| **Semi-Auto** (opt-in) | ❌ | FRIDAY runs short deterministic scripts (e.g. "open WhatsApp → pinned chat → prefill"). User confirms per run. |
| **God Mode** | ❌❌ | Strictly forbidden. No autonomous background app control. |

### Safety Policy

- ADB is a **support tool** — never a "blind root bot"
- Every action requires: find → validate → verify
- No infinite autonomous loops — recovery ladder always ends at human
- AccessibilityService not used (Play policy risk + FRIDAY is sideloaded CLI anyway)
- scrcpy + vision only for **verification**, not for autonomous planning
- Session state saved per device — login tokens preserved across runs

### Comparison: Phone vs Desktop vs Web

| Aspect | Desktop (UIA) | Web (Playwright) | Phone (ADB + scrcpy) |
|---|---|---|---|
| Element query | Sub-ms COM | ~50ms DOM query | No native element tree |
| Auto-verify | UIA patterns | State classification | OCR + screenshot |
| Session persistence | OS-managed | storage_state cookies | ADB app state + tokens |
| Recovery | Retry + alternate selector | Retry + refresh + re-query | Retry + screenshot diff |
| Fragility | Low | Low | Medium (UI changes break ADB) |

---

## Stability Principles

1. **Isolation**: Every engine (desktop/web/phone/vision/verify) is independent. One engine failure never crashes the system.
2. **One Brain**: Only `cognition/llm_engine.py` + `nexus/bus/bridge.py` make decisions. Modules are dumb executors.
3. **No Duplication**: Each automation pattern is written once — `web_engine.py` does all web, `uia_engine.py` does all desktop.
4. **Fail Visible**: Never fake success. Every action returns actual state + verification result.
5. **Conscious Limitations**: Vision is last resort. Phone control is assist-first. LLM never plans blind.

---

## Key Technology Decisions

| Decision | Choice | Why not alternative |
|---|---|---|
| Desktop automation | UIA (uiautomation) | WinAppDriver has HTTP overhead; pywinauto has limited tree |
| Web automation | Playwright | Auto-waiting, built-in assertions, cross-browser, tracing |
| Phone automation | ADB + scrcpy | Native ADB installed; scrcpy zero-setup mirror; no Play Store risk |
| WhatsApp | piwapp (native Web API) | WebSocket-based, no browser needed, persistent session |
| LLM orchestration | LangGraph | Structured state machine, not just linear chain |
| Vision | Tesseract OCR + Ollama LLaVA | Local only, no data leaves machine |
| Session storage | JSON + ChromaDB + SQLite | No cloud dependency, full privacy |
| Vector memory | ChromaDB | Lightweight, local, no external service |
| Protobuf | 6.33.6 (locked) | Compatible with piwapp, mem0ai, temporalio, xai-sdk |
