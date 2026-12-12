"""Messaging, notifications and the audit trail."""
from __future__ import annotations

import hashlib
import hmac

import core_config as config
import core_db as db
from core_timeutil import stamp

GENESIS_HASH = "0" * 64


def _chain_key() -> bytes | None:
    """A secret key for the audit seal, derived from DATA_KEY (which lives in Secrets, not the database).
    With it, someone who only has database access can't rewrite the log and recompute valid seals.
    Without DATA_KEY set, the seal falls back to a plain hash (still catches naive edits)."""
    raw = config.DATA_KEY
    return hashlib.sha256(b"telemed-audit-chain:" + raw.encode()).digest() if raw else None


def _seal(prev: str, user_id, action: str, details: str, created_at: str, key: bytes | None) -> str:
    payload = f"{prev}|{user_id if user_id is not None else ''}|{action}|{details or ''}|{created_at}".encode("utf-8")
    if key is not None:
        return hmac.new(key, payload, hashlib.sha256).hexdigest()
    return hashlib.sha256(payload).hexdigest()


def _row_hash(prev: str, user_id, action: str, details: str, created_at: str) -> str:
    return _seal(prev, user_id, action, details, created_at, _chain_key())


# ── Audit (tamper-evident chain) ────────────────────────────────────────────
def audit(user_id: int | None, action: str, details: str = "") -> None:
    ts = stamp()
    with db.get_conn() as conn:
        last = conn.execute("SELECT row_hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
        prev = (last["row_hash"] if isinstance(last, dict) else last[0]) if last else GENESIS_HASH
        prev = prev or GENESIS_HASH
        h = _row_hash(prev, user_id, action, details, ts)  # over the plain text, before encryption
        conn.execute(
            "INSERT INTO audit_log (user_id, action, details, prev_hash, row_hash, created_at) VALUES (?,?,?,?,?,?)",
            (user_id, action, details, prev, h, ts),
        )


def _verify_with(key: bytes | None) -> tuple[bool, int, int | None]:
    rows = db.query("SELECT id, user_id, action, details, prev_hash, row_hash, created_at FROM audit_log ORDER BY id")
    prev = None
    checked = 0
    for r in rows:
        if not r["row_hash"]:
            continue  # legacy row written before the chain existed (e.g. seed data) — nothing to verify
        if prev is None:
            prev = r["prev_hash"] or GENESIS_HASH  # anchor the chain at the first sealed row
        expect = _seal(prev, r["user_id"], r["action"], r["details"], r["created_at"], key)
        if r["prev_hash"] != prev or r["row_hash"] != expect:
            return False, checked, r["id"]
        prev = r["row_hash"]
        checked += 1
    return True, checked, None


def verify_audit_chain() -> tuple[bool, int, int | None]:
    """Recompute the whole chain under the current key. Returns (intact, rows_checked, first_broken_id)."""
    return _verify_with(_chain_key())


def reseal_audit_chain() -> int:
    """Rewrite every seal under the current key (used once when upgrading an older, unkeyed log)."""
    rows = db.query("SELECT id, user_id, action, details, created_at FROM audit_log WHERE row_hash IS NOT NULL "
                    "ORDER BY id")
    key = _chain_key()
    prev = GENESIS_HASH
    for r in rows:
        h = _seal(prev, r["user_id"], r["action"], r["details"], r["created_at"], key)
        db.execute("UPDATE audit_log SET prev_hash=?, row_hash=? WHERE id=?", (prev, h, r["id"]))
        prev = h
    return len(rows)


def ensure_audit_seal() -> None:
    """One-time upgrade on start-up: if the log doesn't verify under the current key but is a valid
    *unkeyed* chain (i.e. it was written before keying and hasn't been tampered with), re-seal it with
    the key. A genuinely tampered log matches neither and is left for verify to flag."""
    key = _chain_key()
    if key is None:
        return
    if _verify_with(key)[0]:
        return
    if _verify_with(None)[0]:  # valid legacy chain -> safe to upgrade
        reseal_audit_chain()


# ── Notifications ───────────────────────────────────────────────────────────
def notify(user_id: int, title: str, body: str = "", kind: str = "info") -> None:
    db.execute(
        "INSERT INTO notifications (user_id, title, body, kind, created_at) VALUES (?,?,?,?,?)",
        (user_id, title, body, kind, stamp()),
    )


def notifications(user_id: int, limit: int = 100) -> list[dict]:
    return db.query(
        "SELECT * FROM notifications WHERE user_id=? ORDER BY created_at DESC, id DESC LIMIT ?",
        (user_id, limit),
    )


def unread_notifications(user_id: int) -> int:
    return db.scalar("SELECT COUNT(*) FROM notifications WHERE user_id=? AND is_read=0", (user_id,))


def mark_notifications_read(user_id: int) -> None:
    db.execute("UPDATE notifications SET is_read=1 WHERE user_id=?", (user_id,))


def clear_notifications(user_id: int) -> None:
    db.execute("DELETE FROM notifications WHERE user_id=?", (user_id,))


# ── Messages ────────────────────────────────────────────────────────────────
def send_message(sender_id: int, receiver_id: int, body: str) -> None:
    body = body.strip()
    if not body:
        return
    db.execute(
        "INSERT INTO messages (sender_id, receiver_id, body, created_at) VALUES (?,?,?,?)",
        (sender_id, receiver_id, body[:4000], stamp()),
    )


def conversation(user_id: int, other_id: int, limit: int = 300) -> list[dict]:
    rows = db.query(
        """SELECT * FROM messages
           WHERE (sender_id=? AND receiver_id=?) OR (sender_id=? AND receiver_id=?)
           ORDER BY created_at DESC, id DESC LIMIT ?""",
        (user_id, other_id, other_id, user_id, limit),
    )
    return list(reversed(rows))


def mark_conversation_read(user_id: int, other_id: int) -> None:
    db.execute(
        "UPDATE messages SET is_read=1 WHERE receiver_id=? AND sender_id=? AND is_read=0",
        (user_id, other_id),
    )


def unread_messages(user_id: int) -> int:
    return db.scalar("SELECT COUNT(*) FROM messages WHERE receiver_id=? AND is_read=0", (user_id,))


def contacts(user: dict) -> list[dict]:
    """People this user may message: anyone they share an appointment with."""
    if user["role"] == "patient":
        other_col, own_col = "doctor_id", "patient_id"
    elif user["role"] == "doctor":
        other_col, own_col = "patient_id", "doctor_id"
    else:
        return []
    rows = db.query(
        f"""
        SELECT u.id, u.full_name, u.avatar_color, u.role,
               dp.specialty,
               (SELECT COUNT(*) FROM messages m
                 WHERE m.sender_id=u.id AND m.receiver_id=? AND m.is_read=0) AS unread,
               (SELECT MAX(created_at) FROM messages m
                 WHERE (m.sender_id=u.id AND m.receiver_id=?)
                    OR (m.sender_id=? AND m.receiver_id=u.id)) AS last_at,
               (SELECT body FROM messages m
                 WHERE (m.sender_id=u.id AND m.receiver_id=?)
                    OR (m.sender_id=? AND m.receiver_id=u.id)
                 ORDER BY created_at DESC, id DESC LIMIT 1) AS last_body
        FROM users u
        LEFT JOIN doctor_profiles dp ON dp.user_id = u.id
        WHERE u.id IN (SELECT DISTINCT {other_col} FROM appointments WHERE {own_col}=?)
          AND u.is_active = 1
        """,
        (user["id"],) * 6,
    )
    rows.sort(key=lambda r: (r["last_at"] or ""), reverse=True)
    return rows


# ── Feedback (patients & doctors -> owner) ──────────────────────────────────
def submit_feedback(user_id: int, role: str, category: str, message: str, rating: int | None = None) -> None:
    from core_security import clean_text

    db.execute(
        "INSERT INTO feedback (user_id, role, category, rating, message, status, created_at) VALUES (?,?,?,?,?,'new',?)",
        (user_id, role, clean_text(category, 40), int(rating) if rating else None, clean_text(message, 2000), stamp()),
    )
    audit(user_id, "feedback_submitted", category)


def set_feedback_status(feedback_id: int, status: str) -> None:
    db.execute("UPDATE feedback SET status=? WHERE id=?", (status, feedback_id))


def feedback_rows(only_new: bool = False) -> list[dict]:
    q = ("SELECT f.id, f.role, f.category, f.rating, f.message, f.status, f.created_at, u.full_name AS name "
         "FROM feedback f LEFT JOIN users u ON u.id=f.user_id")
    if only_new:
        q += " WHERE f.status='new'"
    return db.query(q + " ORDER BY f.id DESC")


def feedback_counts() -> dict:
    return {"total": db.scalar("SELECT COUNT(*) FROM feedback"),
            "new": db.scalar("SELECT COUNT(*) FROM feedback WHERE status='new'"),
            "avg": db.scalar("SELECT AVG(rating) FROM feedback WHERE rating IS NOT NULL", default=0)}
