"""Supplier key for the silver layer: HMAC-SHA256 of the identifier (P1.11, plan 003 D5, D6).

The same identifier and the same secret always give the same key, so the silver rebuilds
identically; another secret gives other keys (rotation procedure: plan 003, section 9). The key is
computed in Python, never in SQL, so that the secret never appears in a statement or a server log.
Without the secret the company cannot link a key to a supplier; with it, it can: this is
pseudonymisation, not anonymisation, and the GDPR still applies.
"""

import hashlib
import hmac

from pydantic import SecretStr

MIN_SECRET_LENGTH = 32  # characters; secrets.token_hex(32) gives 64


class MissingSecret(RuntimeError):
    """The pseudonymisation secret is missing or too short: the build must stop (D6)."""


def check_secret(secret: SecretStr) -> bytes:
    value = secret.get_secret_value()
    if len(value) < MIN_SECRET_LENGTH:
        raise MissingSecret(
            f"RF_PSEUDONYMISATION_KEY must hold at least {MIN_SECRET_LENGTH} characters "
            '(generate one with: python -c "import secrets; print(secrets.token_hex(32))")'
        )
    return value.encode()


def supplier_key(fournisseur_id: str, secret: SecretStr) -> str:
    """'FOU-001971' -> 64 hexadecimal characters; surrounding spaces do not change the key."""
    return hmac.new(
        check_secret(secret), fournisseur_id.strip().encode(), hashlib.sha256
    ).hexdigest()
