"""Field-level encryption of stored complaint text and reviewer notes (ADR 011, part 2).

Fernet (AES-128-CBC with an HMAC-SHA256 tag, from the ``cryptography`` package): each value is encrypted
on its own with a fresh random IV, so the same text never gives the same ciphertext, and any change to a
stored value is detected when it is read.

Keys come only from the environment: ``TEXT_ENCRYPTION_KEYS``, a comma-separated list, **newest first**.
New values are encrypted with the first key; any listed key can decrypt. That is what makes rotation work:

1. Generate a key: ``python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"``
2. Put it at the front of ``TEXT_ENCRYPTION_KEYS`` (keep the old one after it) and restart the service.
3. ``make rotate-key`` re-encrypts every stored value with the new key.
4. Remove the old key from the list and restart. Anything still under the old key would now fail to read,
   loudly, rather than be returned wrong.

Without a key the service refuses to start: it never stores text in the clear.
"""
from __future__ import annotations

import os

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

ENV = "TEXT_ENCRYPTION_KEYS"
# Every Fernet token starts with version byte 0x80, which is "gAAAAA" in URL-safe base64.
TOKEN_PREFIX = "gAAAAA"


class MissingKey(RuntimeError):
    pass


class UnreadableText(RuntimeError):
    """Stored text that none of the configured keys can decrypt (wrong key, removed key, or tampering)."""


class TextCipher:
    def __init__(self, keys: list[str]):
        keys = [k.strip() for k in keys if k.strip()]
        if not keys:
            raise MissingKey(f"No encryption key: set {ENV}. Generate one with: python -c \"from "
                             "cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\"")
        self._f = MultiFernet([Fernet(k.encode()) for k in keys])

    def encrypt(self, text: str | None) -> str | None:
        return None if text is None else self._f.encrypt(text.encode()).decode()

    def decrypt(self, token: str | None) -> str | None:
        if token is None:
            return None
        try:
            return self._f.decrypt(token.encode()).decode()
        except InvalidToken as e:
            raise UnreadableText("Stored complaint text can't be decrypted with the configured keys "
                                 f"({ENV}). Was a key removed before `make rotate-key` ran?") from e

    def rotate(self, value: str) -> str:
        """Re-encrypt with the newest key. A value that isn't encrypted yet is encrypted."""
        if not is_encrypted(value):
            return self.encrypt(value)
        return self._f.rotate(value.encode()).decode()


def is_encrypted(value: str | None) -> bool:
    return bool(value) and value.startswith(TOKEN_PREFIX)


def cipher_from_env(environ=os.environ) -> TextCipher:
    return TextCipher(environ.get(ENV, "").split(","))
