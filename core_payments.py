"""Razorpay online payments (optional).

Set RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in Secrets to switch it on. We use Razorpay Payment Links:
the patient pays on Razorpay's own secure page, and the app confirms the payment by asking Razorpay for
the link's status (which needs the secret key, so it can't be faked). With no keys, the portal falls back
to "pay at the clinic".

Use test keys (they start with rzp_test_) while trying it out; switch to live keys (rzp_live_) to take real money.
"""
from __future__ import annotations

import hashlib
import hmac
from typing import Any

import requests

import core_config as config

API = "https://api.razorpay.com/v1"
TIMEOUT = 20


def configured() -> bool:
    return bool(config.get_secret("RAZORPAY_KEY_ID", "") and config.get_secret("RAZORPAY_KEY_SECRET", ""))


def is_live() -> bool:
    return str(config.get_secret("RAZORPAY_KEY_ID", "")).startswith("rzp_live_")


def _auth() -> tuple[str, str]:
    return str(config.get_secret("RAZORPAY_KEY_ID", "")), str(config.get_secret("RAZORPAY_KEY_SECRET", ""))


def create_payment_link(amount_inr: float, description: str, name: str, email: str, contact: str,
                        callback_url: str, reference_id: str, notes: dict | None = None) -> dict[str, Any]:
    """Create a Razorpay Payment Link. Returns {'id', 'short_url'} on success, or {'error': msg}."""
    if not configured():
        return {"error": "Razorpay is not set up."}
    key, secret = _auth()
    payload = {
        "amount": int(round(float(amount_inr) * 100)),   # paise
        "currency": "INR",
        "accept_partial": False,
        "description": description[:255],
        "reference_id": reference_id[:40],
        "customer": {"name": name[:100], "email": email[:120], "contact": contact[:15]},
        "notify": {"sms": False, "email": False},
        "reminder_enable": False,
        "notes": notes or {},
    }
    if callback_url:
        payload["callback_url"] = callback_url
        payload["callback_method"] = "get"
    try:
        r = requests.post(f"{API}/payment_links", json=payload, auth=(key, secret), timeout=TIMEOUT)
        data = r.json()
        if r.status_code >= 400:
            return {"error": data.get("error", {}).get("description", "Could not create the payment link.")}
        return {"id": data["id"], "short_url": data["short_url"]}
    except requests.RequestException:
        return {"error": "Couldn't reach Razorpay. Check the keys and internet, then try again."}


def link_status(link_id: str) -> dict[str, Any]:
    """Ask Razorpay for the current status of a payment link (authoritative)."""
    if not configured():
        return {"error": "Razorpay is not set up."}
    key, secret = _auth()
    try:
        r = requests.get(f"{API}/payment_links/{link_id}", auth=(key, secret), timeout=TIMEOUT)
        data = r.json()
        if r.status_code >= 400:
            return {"error": data.get("error", {}).get("description", "Could not check the payment.")}
        # 'paid' once the full amount is received
        paid_payment = None
        for p in data.get("payments", []) or []:
            if p.get("status") == "captured":
                paid_payment = p.get("payment_id")
                break
        return {"status": data.get("status"), "amount_paid": data.get("amount_paid", 0) / 100,
                "payment_id": paid_payment}
    except requests.RequestException:
        return {"error": "Couldn't reach Razorpay to confirm the payment."}


def verify_webhook_signature(body: bytes, signature: str) -> bool:
    """Verify a Razorpay webhook signature (if you later add a webhook)."""
    secret = str(config.get_secret("RAZORPAY_WEBHOOK_SECRET", "") or config.get_secret("RAZORPAY_KEY_SECRET", ""))
    if not secret:
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature or "")


def verify_payment_signature(order_id: str, payment_id: str, signature: str) -> bool:
    """Verify a Razorpay Checkout signature (for the popup flow): HMAC(order_id|payment_id, secret)."""
    _key, secret = _auth()
    if not secret:
        return False
    expected = hmac.new(secret.encode(), f"{order_id}|{payment_id}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature or "")
