from __future__ import annotations

import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

from context_gateway.config import Settings
from context_gateway.services import Services

PY_AUTH = '''\
"""Authentication helpers."""
import hashlib
import hmac

from .db import get_connection


class AuthError(Exception):
    """Raised when credentials are rejected."""


class SessionManager:
    """Creates and validates login sessions."""

    def __init__(self, secret: str):
        self.secret = secret

    def create_session(self, user_id: int) -> str:
        """Create a signed session token for a user."""
        payload = str(user_id).encode()
        return hmac.new(self.secret.encode(), payload, hashlib.sha256).hexdigest()

    def validate_token(self, token: str, user_id: int) -> bool:
        expected = self.create_session(user_id)
        return hmac.compare_digest(token, expected)


def hash_password(password: str, salt: str) -> str:
    """Hash a password with PBKDF2."""
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()


def login(username: str, password: str) -> bool:
    conn = get_connection()
    row = conn.execute("SELECT salt, hash FROM users WHERE name = ?", (username,)).fetchone()
    if row is None:
        raise AuthError("unknown user")
    return hash_password(password, row[0]) == row[1]
'''

PY_DB = '''\
"""Database connection handling."""
import sqlite3

_POOL = {}


def get_connection(path: str = "app.db") -> sqlite3.Connection:
    """Return a cached sqlite connection."""
    if path not in _POOL:
        _POOL[path] = sqlite3.connect(path)
    return _POOL[path]


def close_all() -> None:
    for conn in _POOL.values():
        conn.close()
    _POOL.clear()
'''

PY_BILLING = '''\
"""Billing: invoices and payment retries."""
from .auth import login


def calculate_invoice_total(items, tax_rate=0.2):
    subtotal = sum(i["price"] * i["qty"] for i in items)
    return round(subtotal * (1 + tax_rate), 2)


def retry_failed_payment(payment_id, attempts=3):
    """Retry a failed payment with exponential backoff."""
    delay = 1
    for _ in range(attempts):
        delay *= 2
    return delay


class InvoiceRenderer:
    def render(self, invoice):
        return f"Invoice {invoice['id']}: {calculate_invoice_total(invoice['items'])}"
'''

JS_UI = """\
import { formatDate } from './util.js';

export class UserCard {
  constructor(user) {
    this.user = user;
  }

  render() {
    return `<div>${this.user.name} joined ${formatDate(this.user.created)}</div>`;
  }
}

export function renderUserList(users) {
  return users.map((u) => new UserCard(u).render()).join('\\n');
}
"""

JS_UTIL = """\
export function formatDate(d) {
  return new Date(d).toISOString().slice(0, 10);
}
"""

README = """\
# Sample App

Demo application with authentication, billing and a small UI.

## Architecture

We use SQLite for storage and sessions are signed with HMAC.

## Running

Run `python -m app` to start.
"""


def make_repo(root: Path) -> Path:
    files = {
        "README.md": README,
        "app/__init__.py": "",
        "app/auth.py": PY_AUTH,
        "app/db.py": PY_DB,
        "app/billing.py": PY_BILLING,
        "web/ui.js": JS_UI,
        "web/util.js": JS_UTIL,
        ".gitignore": "ignored_dir/\n*.log\n",
        "ignored_dir/secret_stuff.py": "def should_not_be_indexed():\n    return 1\n",
        "debug.log": "log line\n",
        "node_modules/dep/index.js": "module.exports = 1;\n",
        ".venv/lib/x.py": "x = 1\n",
        ".env": "API_TOKEN=sk-abcdefghijklmnopqrstuvwxyz0123456789\n",
        "tests/test_auth.py": "from app.auth import login\n\n\ndef test_login():\n    assert login\n",
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(content) if rel.endswith(".md") else content, encoding="utf-8", newline="\n")
    (root / "assets").mkdir(exist_ok=True)
    (root / "assets" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00binary")
    return root


def make_settings(tmp_path: Path, **sections: dict) -> Settings:
    data = {"storage": {"data_dir": str(tmp_path / "gw-data")}, "tokens": {"tiktoken_mode": "off"}}
    for k, v in sections.items():
        data.setdefault(k, {}).update(v)
    return Settings.model_validate(data)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repo(tmp_path / "repo")


@pytest.fixture
def svc(tmp_path: Path) -> Iterator[Services]:
    s = Services(make_settings(tmp_path), tmp_path)
    yield s
    s.close()


@pytest.fixture
def project(svc: Services, repo: Path) -> str:
    info, _ = svc.projects.register(str(repo), project_id="proj-a")
    svc.index("proj-a")
    return info["project_id"]
