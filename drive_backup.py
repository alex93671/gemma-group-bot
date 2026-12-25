"""Google Drive backup/restore for gemma.db (appDataFolder, stdlib only).

The live DB stays on the sandbox (fast); a consistent snapshot is uploaded
to the owner's Drive appDataFolder every few minutes when it changed, so
if the sandbox/account dies, a fresh `bash start.sh` restores the memory.
Only the last KEEP_VERSIONS snapshots are kept.

Credentials come from secrets.env (never the repo):
  DRIVE_CLIENT_ID, DRIVE_CLIENT_SECRET, DRIVE_REFRESH_TOKEN
Scope: https://www.googleapis.com/auth/drive.appdata
Daytona Tier 1 allows *.googleapis.com, so this works on the free tier.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
import uuid

BACKUP_PREFIX = "gemma-db-"
KEEP_VERSIONS = 5
TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE_API = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD = "https://www.googleapis.com/upload/drive/v3"


def _default_transport(method: str, url: str, headers: dict, data: bytes | None):
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read()


class DriveBackup:
    def __init__(self, client_id: str, client_secret: str, refresh_token: str,
                 transport=None):
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.transport = transport or _default_transport
        self._access_token: str | None = None
        self._token_expires = 0.0

    @classmethod
    def from_env(cls) -> "DriveBackup | None":
        cid = os.environ.get("DRIVE_CLIENT_ID", "").strip()
        secret = os.environ.get("DRIVE_CLIENT_SECRET", "").strip()
        refresh = os.environ.get("DRIVE_REFRESH_TOKEN", "").strip()
        if not (cid and secret and refresh):
            return None
        return cls(cid, secret, refresh)

    # -- auth ----------------------------------------------------------------
    def _token(self) -> str:
        if self._access_token and time.time() < self._token_expires - 60:
            return self._access_token
        body = urllib.parse.urlencode({
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": self.refresh_token,
            "grant_type": "refresh_token",
        }).encode()
        status, _, raw = self.transport(
            "POST", TOKEN_URL,
            {"Content-Type": "application/x-www-form-urlencoded"}, body)
        if status != 200:
            raise RuntimeError(f"Drive token refresh failed: HTTP {status}")
        data = json.loads(raw)
        self._access_token = data["access_token"]
        self._token_expires = time.time() + int(data.get("expires_in", 3600))
        return self._access_token

    def _headers(self, extra: dict | None = None) -> dict:
        h = {"Authorization": f"Bearer {self._token()}"}
        if extra:
            h.update(extra)
        return h

    # -- operations ------------------------------------------------------------
    def list_backups(self) -> list[dict]:
        q = urllib.parse.urlencode({
            "spaces": "appDataFolder",
            "q": f"name contains '{BACKUP_PREFIX}' and trashed=false",
            "orderBy": "createdTime desc",
            "fields": "files(id,name,createdTime,size)",
            "pageSize": "50",
        })
        status, _, raw = self.transport(
            "GET", f"{DRIVE_API}/files?{q}", self._headers(), None)
        if status != 200:
            raise RuntimeError(f"Drive list failed: HTTP {status}")
        return json.loads(raw).get("files", [])

    def upload_snapshot(self, path: str) -> str:
        name = BACKUP_PREFIX + time.strftime("%Y%m%d-%H%M%S") + ".db"
        with open(path, "rb") as f:
            payload = f.read()
        boundary = "gemma-" + uuid.uuid4().hex
        metadata = json.dumps({"name": name, "parents": ["appDataFolder"]})
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
            f"{metadata}\r\n--{boundary}\r\n"
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
        status, _, raw = self.transport(
            "POST", f"{DRIVE_UPLOAD}/files?uploadType=multipart",
            self._headers({"Content-Type": f"multipart/related; boundary={boundary}"}),
            body)
        if status not in (200, 201):
            raise RuntimeError(f"Drive upload failed: HTTP {status}")
        file_id = json.loads(raw)["id"]
        self._prune()
        return file_id

    def _prune(self) -> None:
        for old in self.list_backups()[KEEP_VERSIONS:]:
            self.transport("DELETE", f"{DRIVE_API}/files/{old['id']}",
                           self._headers(), None)

    def restore_latest(self, dest_path: str) -> bool:
        """Download the newest backup to dest_path. False if none exists."""
        backups = self.list_backups()
        if not backups:
            return False
        status, _, raw = self.transport(
            "GET", f"{DRIVE_API}/files/{backups[0]['id']}?alt=media",
            self._headers(), None)
        if status != 200 or not raw:
            raise RuntimeError(f"Drive download failed: HTTP {status}")
        tmp = dest_path + ".restore-tmp"
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, dest_path)
        return True


def restore_if_missing(db_path: str) -> bool:
    """On a fresh sandbox: pull the DB back from Drive if configured."""
    if os.path.exists(db_path):
        return False
    drive = DriveBackup.from_env()
    if drive is None:
        return False
    try:
        return drive.restore_latest(db_path)
    except Exception as e:  # never block startup on a backup problem
        print(f"Drive restore skipped: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "restore-if-missing":
        print("restored" if restore_if_missing(sys.argv[2]) else "nothing to restore")
    else:
        print("usage: drive_backup.py restore-if-missing <db_path>", file=sys.stderr)
        raise SystemExit(2)
