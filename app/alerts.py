from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import os
import time
import cv2
@dataclass
class AlertStatus:
    enabled: bool
    alert_sent: bool
    last_alert_time: Optional[float]
    last_error: str
    last_snapshot_path: str
    last_snapshot_time: Optional[float]
class AlertManager:
    def __init__(self, outputs_dir: str) -> None:
        self.outputs_dir = outputs_dir
        self.alert_sent = False
        self.snapshot_saved = False
        self.last_alert_time: Optional[float] = None
        self.last_snapshot_time: Optional[float] = None
        self.last_error = ""
        self.last_snapshot_path = ""
        self._client = None
        self.account_sid = os.getenv("TWILIO_ACCOUNT_SID", "")
        self.auth_token = os.getenv("TWILIO_AUTH_TOKEN", "")
        self.whatsapp_from = os.getenv("TWILIO_WHATSAPP_FROM", "")
        self.whatsapp_to = os.getenv("TWILIO_WHATSAPP_TO", "")
        self.public_media_base_url = os.getenv("PUBLIC_MEDIA_BASE_URL", "")
    @property
    def enabled(self) -> bool:
        return all(
            [
                self.account_sid,
                self.auth_token,
                self.whatsapp_from,
                self.whatsapp_to,
            ]
        )

    def reset_incident(self) -> None:
        self.alert_sent = False
        self.snapshot_saved = False
        self.last_error = ""
        self.last_snapshot_path = ""
        self.last_alert_time = None
        self.last_snapshot_time = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from twilio.rest import Client
        except Exception as exc:
            self.last_error = f"Twilio import failed: {exc}"
            return None
        self._client = Client(self.account_sid, self.auth_token)
        return self._client
    def _ensure_outputs_dir(self) -> None:
        os.makedirs(self.outputs_dir, exist_ok=True)
    def save_snapshot(self, frame) -> str:
        self._ensure_outputs_dir()
        snapshot_path = os.path.join(self.outputs_dir, "last_seen_snapshot.jpg")
        success = cv2.imwrite(snapshot_path, frame)
        if success:
            self.snapshot_saved = True
            self.last_snapshot_path = snapshot_path
            self.last_snapshot_time = time.time()
            return snapshot_path
        self.last_error = "Snapshot save failed"
        return ""

    def send_whatsapp_alert(self, message: str, media_url: Optional[str] = None) -> bool:
        if not self.enabled:
            self.last_error = "WhatsApp disabled. Set TWILIO_* environment variables."
            return False
        client = self._get_client()
        if client is None:
            return False
        try:
            payload = {
                "body": message,
                "from_": self.whatsapp_from,
                "to": self.whatsapp_to,
            }
            if media_url:
                payload["media_url"] = [media_url]
            client.messages.create(**payload)
            self.alert_sent = True
            self.last_alert_time = time.time()
            self.last_error = ""
            return True
        except Exception as exc:
            self.last_error = f"WhatsApp send failed: {exc}"
            return False

    def build_alert_message(self, description: str, zone_label: str) -> str:
        safe_description = description or "No description provided"
        safe_zone = zone_label or "Unknown zone"
        return (
            "LOST CHILD ALERT\n\n"
            f"Child Description: {safe_description}\n"
            f"Last Seen: {safe_zone}\n\n"
            "Snapshot captured successfully.\n"
            "Immediate security response recommended."
        )

    def _build_media_url(self, snapshot_path: str) -> Tuple[Optional[str], str]:
        if not snapshot_path:
            return None, ""
        base_url = (self.public_media_base_url or "").strip().rstrip("/")
        if not base_url:
            return None, "WhatsApp media not sent: PUBLIC_MEDIA_BASE_URL not set."
        filename = os.path.basename(snapshot_path)
        return f"{base_url}/{filename}", ""

    def handle_missing(
        self,
        frame,
        missing_frames: int,
        snapshot_after: int,
        alert_after: int,
        description: str,
        zone_label: str,
    ) -> None:
        if missing_frames >= snapshot_after and not self.snapshot_saved:
            self.save_snapshot(frame)

        if missing_frames >= alert_after and not self.alert_sent:
            if not self.snapshot_saved:
                self.save_snapshot(frame)
            message = self.build_alert_message(description, zone_label)
            media_url, warning = self._build_media_url(self.last_snapshot_path)
            sent = self.send_whatsapp_alert(message, media_url=media_url)
            if sent and warning:
                self.last_error = warning

    def status(self) -> AlertStatus:
        return AlertStatus(
            enabled=self.enabled,
            alert_sent=self.alert_sent,
            last_alert_time=self.last_alert_time,
            last_error=self.last_error,
            last_snapshot_path=self.last_snapshot_path,
            last_snapshot_time=self.last_snapshot_time,
        )