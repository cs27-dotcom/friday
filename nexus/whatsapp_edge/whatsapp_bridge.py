import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger("FRIDAY.WhatsAppEdge")

QUEUE_DB = os.path.join(os.getcwd(), "data", "whatsapp_queue.db")
AUTH_DIR = os.path.join(os.getcwd(), "data", "piwapp_auth")


class WhatsAppEdge:
    def __init__(self):
        self._client = None
        self._running = False
        self._loop = None
        self._thread = None
        self._on_message_cb: Optional[Callable] = None
        self._ensure_dirs()
        self._init_queue_db()

    def _ensure_dirs(self):
        os.makedirs(os.path.dirname(QUEUE_DB), exist_ok=True)
        os.makedirs(AUTH_DIR, exist_ok=True)

    def _init_queue_db(self):
        conn = sqlite3.connect(QUEUE_DB)
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS message_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    direction TEXT NOT NULL,
                    contact TEXT NOT NULL,
                    message TEXT,
                    media_path TEXT,
                    status TEXT DEFAULT 'pending',
                    created_at REAL NOT NULL,
                    processed_at REAL,
                    error TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS contact_profiles (
                    phone TEXT PRIMARY KEY,
                    name TEXT,
                    persona TEXT DEFAULT 'general',
                    last_interaction REAL,
                    interaction_count INTEGER DEFAULT 0
                )
            """)
            conn.commit()
        finally:
            conn.close()

    def set_message_callback(self, cb: Callable[[str, str, dict], None]):
        self._on_message_cb = cb

    @property
    def creds_path(self) -> Path:
        return Path(AUTH_DIR) / "creds.json"

    def is_paired(self) -> bool:
        return self.creds_path.exists()

    def _load_creds(self):
        from piwapp.auth.creds import AuthenticationCreds
        if not self.creds_path.exists():
            return AuthenticationCreds.initial()
        return AuthenticationCreds.from_json(self.creds_path.read_text())

    def _save_creds(self, creds):
        self.creds_path.write_text(creds.to_json())

    def generate_qr(self) -> str:
        if self.is_paired():
            return "Already paired."

        from piwapp.auth.creds import AuthenticationCreds
        from piwapp.auth.qr import render_qr_terminal, save_qr_png

        creds = AuthenticationCreds.initial()
        self._save_creds(creds)

        import piwapp
        config = piwapp.ConnectionConfig(
            push_name="FRIDAY 2030",
            sync_full_history=False,
        )
        client = piwapp.Client(creds, config, on_creds_update=self._save_creds)

        qr_payload = None
        qr_event = threading.Event()
        pair_success = threading.Event()
        pair_error = None
        result_qr_ascii = None

        def on_connection_update(data):
            nonlocal qr_payload, result_qr_ascii
            conn_state = data.get("connection", "")
            if conn_state == "open":
                pass
            qr = data.get("qr")
            if qr:
                qr_payload = qr
                result_qr_ascii = render_qr_terminal(qr)
                save_qr_png(qr, str(Path(AUTH_DIR) / "pair_qr.png"))
                qr_event.set()

        def on_pairing_success(data):
            pair_success.set()

        client.on("connection_update", on_connection_update)
        client.on("pairing.success", on_pairing_success)

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(client.start())
        except Exception as e:
            return f"Pairing error: {e}"

        qr_event.wait(timeout=30)
        if not qr_payload:
            return "Failed to get QR from WhatsApp. Check internet connection."

        pair_success.wait(timeout=120)
        loop.run_until_complete(client.stop())
        loop.close()

        if pair_success.is_set():
            return (
                f"Pairing successful! FRIDAY is now connected to WhatsApp.\n"
                f"Use whatsapp_listen_background() to start the message listener."
            )

        return (
            f"Scan this QR with WhatsApp (Linked Devices → Link a Device):\n\n"
            f"{result_qr_ascii}\n\n"
            f"QR saved as: {Path(AUTH_DIR) / 'pair_qr.png'}\n"
            f"Waiting for scan... (run whatsapp_pair() again if timed out)"
        )

    async def start_background(self):
        if self._running:
            return

        if not self.is_paired():
            logger.warning("WhatsApp Edge not paired.")
            return

        import piwapp

        creds = self._load_creds()
        config = piwapp.ConnectionConfig(
            push_name="FRIDAY 2030",
            sync_full_history=False,
        )
        self._client = piwapp.Client(creds, config, on_creds_update=self._save_creds)

        self._client.on("messages_upsert", self._on_messages_upsert)
        self._client.on("connection_update", self._on_connection_update)

        self._running = True
        logger.info("Starting WhatsApp Edge...")
        await self._client.start()

    def start_background_thread(self):
        if self._thread and self._thread.is_alive():
            return

        def _run():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            try:
                loop.run_until_complete(self.start_background())
            except Exception as e:
                logger.error(f"WhatsApp Edge thread error: {e}")

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        logger.info("WhatsApp Edge background thread started")

    def stop(self):
        self._running = False
        if self._client and self._loop:
            asyncio.run_coroutine_threadsafe(self._client.stop(), self._loop)

    # ── Event Handlers ─────────────────────────────────────────────────────

    def _on_messages_upsert(self, data):
        try:
            messages = data.get("messages", [])
            for msg in messages:
                key = msg.get("key", {})
                if key.get("fromMe"):
                    continue

                jid = key.get("remoteJid", "")
                text = ""
                msg_content = msg.get("message", {})
                if "conversation" in msg_content:
                    text = msg_content["conversation"]
                elif "extendedTextMessage" in msg_content:
                    text = msg_content["extendedTextMessage"].get("text", "")

                if not text:
                    continue

                self._queue_message("incoming", jid, text)

                if self._on_message_cb:
                    try:
                        self._on_message_cb(jid, text, {
                            "message_id": key.get("id"),
                            "timestamp": msg.get("messageTimestamp"),
                            "push_name": msg.get("pushName", ""),
                        })
                    except Exception as e:
                        logger.error(f"Message callback error: {e}")

                logger.info(f"WhatsApp Edge: message from {jid}: {text[:60]}")
        except Exception as e:
            logger.error(f"Error processing incoming message: {e}")

    def _on_connection_update(self, data):
        state = data.get("connection", "")
        if state == "open":
            logger.info("WhatsApp Edge: connected and online")
        elif state == "close":
            reason = data.get("reason", "")
            logged_out = data.get("logged_out", False)
            if logged_out:
                logger.warning(f"WhatsApp Edge: logged out (reason={reason})")
            else:
                logger.info(f"WhatsApp Edge: disconnected (reason={reason}), will reconnect")

    # ── Queue System ────────────────────────────────────────────────────────

    def _queue_message(self, direction: str, contact: str, message: str, media_path: str = ""):
        conn = sqlite3.connect(QUEUE_DB)
        try:
            conn.execute(
                "INSERT INTO message_queue (direction, contact, message, media_path, status, created_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?)",
                (direction, contact, message, media_path, time.time()),
            )
            conn.commit()
        finally:
            conn.close()

    def get_pending_incoming(self, limit: int = 10) -> list:
        conn = sqlite3.connect(QUEUE_DB)
        try:
            rows = conn.execute(
                "SELECT id, contact, message, created_at FROM message_queue "
                "WHERE direction='incoming' AND status='pending' ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [{"id": r[0], "from": r[1], "text": r[2], "time": r[3]} for r in rows]
        finally:
            conn.close()

    def mark_processed(self, msg_id: int, error: str = ""):
        conn = sqlite3.connect(QUEUE_DB)
        try:
            if error:
                conn.execute(
                    "UPDATE message_queue SET status='failed', processed_at=?, error=? WHERE id=?",
                    (time.time(), error, msg_id),
                )
            else:
                conn.execute(
                    "UPDATE message_queue SET status='processed', processed_at=? WHERE id=?",
                    (time.time(), msg_id),
                )
            conn.commit()
        finally:
            conn.close()

    def replay_pending(self):
        pending = self.get_pending_incoming(100)
        for msg in pending:
            if self._on_message_cb:
                try:
                    self._on_message_cb(msg["from"], msg["text"], {"replayed": True})
                    self.mark_processed(msg["id"])
                except Exception as e:
                    self.mark_processed(msg["id"], str(e))
        return len(pending)

    # ── Per-Contact Persona ─────────────────────────────────────────────────

    def get_contact_profile(self, phone: str) -> dict:
        conn = sqlite3.connect(QUEUE_DB)
        try:
            row = conn.execute(
                "SELECT name, persona, last_interaction, interaction_count FROM contact_profiles WHERE phone=?",
                (phone,),
            ).fetchone()
            if row:
                return {"name": row[0], "persona": row[1], "last_interaction": row[2], "count": row[3]}
            return {"name": "", "persona": "general", "last_interaction": 0, "count": 0}
        finally:
            conn.close()

    def set_contact_persona(self, phone: str, persona: str):
        conn = sqlite3.connect(QUEUE_DB)
        try:
            conn.execute(
                "INSERT INTO contact_profiles (phone, persona, last_interaction, interaction_count) "
                "VALUES (?, ?, ?, 1) ON CONFLICT(phone) DO UPDATE SET persona=excluded.persona",
                (phone, persona, time.time()),
            )
            conn.commit()
        finally:
            conn.close()

    def _update_contact_interaction(self, phone: str, name: str = ""):
        conn = sqlite3.connect(QUEUE_DB)
        try:
            conn.execute(
                "INSERT INTO contact_profiles (phone, name, last_interaction, interaction_count) "
                "VALUES (?, ?, ?, 1) ON CONFLICT(phone) DO UPDATE SET "
                "last_interaction=excluded.last_interaction, interaction_count=interaction_count+1, "
                "name=COALESCE(NULLIF(excluded.name, ''), contact_profiles.name)",
                (phone, name, time.time()),
            )
            conn.commit()
        finally:
            conn.close()

    # ── Safety Policies ─────────────────────────────────────────────────────

    SAFETY_POLICIES = {
        "info": {"max_tool_rounds": 1, "allow_system_cmd": False, "require_confirm": False},
        "moderate": {"max_tool_rounds": 2, "allow_system_cmd": False, "require_confirm": True},
        "restricted": {"max_tool_rounds": 0, "allow_system_cmd": False, "require_confirm": True},
    }

    def classify_intent(self, message: str) -> str:
        msg_lower = message.lower()
        high_risk = ["delete", "remove", "shutdown", "admin", "password", "money", "pay", "bank", "upi", "transfer"]
        medium_risk = ["schedule", "create", "add", "change", "update", "edit", "save", "command", "run"]
        if any(w in msg_lower for w in high_risk):
            return "restricted"
        if any(w in msg_lower for w in medium_risk):
            return "moderate"
        return "info"

    def get_safety_policy(self, message: str) -> dict:
        intent = self.classify_intent(message)
        return self.SAFETY_POLICIES.get(intent, self.SAFETY_POLICIES["info"])

    # ── Send Methods ───────────────────────────────────────────────────────

    async def send_message(self, contact_jid: str, text: str) -> str:
        if not self._client or not self._running:
            return "WhatsApp not connected."

        try:
            msg_id = await self._client.send_text(contact_jid, text)
            self._queue_message("outgoing", contact_jid, text)
            self._update_contact_interaction(contact_jid)
            return f"Sent to {contact_jid} (id: {msg_id})"
        except Exception as e:
            logger.error(f"Send error: {e}")
            return f"Send failed: {e}"

    async def send_group_message(self, group_jid: str, text: str) -> str:
        if not self._client or not self._running:
            return "WhatsApp not connected."

        try:
            msg_id = await self._client.send_group_text(group_jid, text)
            self._queue_message("outgoing", group_jid, text)
            return f"Sent to group {group_jid} (id: {msg_id})"
        except Exception as e:
            return f"Group send failed: {e}"


whatsapp_edge = WhatsAppEdge()
