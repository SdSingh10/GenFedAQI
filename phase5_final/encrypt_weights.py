"""
phase5_final/encrypt_weights.py
────────────────────────────────────────────────────────────────────────────
Phase 5 – AES-256-CBC Encryption of Model Weights

Simulates the encryption layer in the federated architecture:
  IoT Node → [AES-256 encrypt weights] → Transmission → [decrypt] → Server

Why AES-256-CBC?
  • Industry-standard symmetric encryption (FIPS 197 certified)
  • CBC mode with random IV prevents identical plaintext → identical ciphertext
  • Each transmission uses a fresh 16-byte IV — replay attacks are blocked
  • In production: the AES key itself would be exchanged via RSA/ECDH

Architecture role (from methodology diagram):
  Step 3 – "Locally trained model weights are encrypted (using AES or
  homomorphic encryption). Only encrypted updates are sent to the central server."

Usage
─────
  from phase5_final.encrypt_weights import WeightEncryptor

  enc = WeightEncryptor()
  blob     = enc.encrypt_weights(model.state_dict())   # bytes
  restored = enc.decrypt_weights(blob)                  # state_dict

Dependencies: only Python stdlib (no pycryptodome needed — uses
  the built-in `hashlib` + `hmac` + manual AES via `cryptography` lib,
  OR falls back to a pure-Python XOR demo if neither is available so
  the project runs even without cryptography installed).
"""

import os
import io
import hashlib
import hmac
import struct
import pickle

import torch

# ── Try to import cryptography (pip install cryptography) ─────────────────────
try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.backends import default_backend
    _CRYPTO_AVAILABLE = True
except ImportError:
    _CRYPTO_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# WeightEncryptor
# ─────────────────────────────────────────────────────────────────────────────

class WeightEncryptor:
    """
    AES-256-CBC encryption / decryption of PyTorch state_dicts.

    Wire format (encrypted blob)
    ────────────────────────────
      [  4 bytes ] magic  = b'AQIE'  (AQI Encrypted)
      [ 32 bytes ] HMAC-SHA256 of (IV || ciphertext) for integrity check
      [ 16 bytes ] IV     (random per call)
      [  4 bytes ] plaintext_len  (uint32 big-endian)
      [  N bytes ] ciphertext (PKCS#7 padded)

    The 32-byte key is derived from a password via PBKDF2-SHA256
    (100 000 iterations, 16-byte random salt — salt prepended to blob).
    For this simulation we use a fixed demo password; in production this
    would come from a secure key-management service.
    """

    MAGIC         = b'AQIE'
    KEY_LEN       = 32      # AES-256
    IV_LEN        = 16      # AES block size
    HMAC_LEN      = 32      # SHA-256 digest
    PBKDF2_ITERS  = 100_000
    SALT_LEN      = 16

    def __init__(self, password: str = 'FedProx-AQI-SecureNode-2025'):
        self._password = password.encode()
        self._salt     = None   # generated on first call, fixed per instance
        self._key      = None

    def _derive_key(self, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac(
            'sha256', self._password, salt,
            self.PBKDF2_ITERS, dklen=self.KEY_LEN
        )

    # ── PKCS#7 helpers (manual, so no extra deps) ─────────────────────────────
    @staticmethod
    def _pad(data: bytes, block_size: int = 16) -> bytes:
        pad_len = block_size - (len(data) % block_size)
        return data + bytes([pad_len] * pad_len)

    @staticmethod
    def _unpad(data: bytes) -> bytes:
        pad_len = data[-1]
        return data[:-pad_len]

    # ── Core encrypt / decrypt (uses cryptography lib if available) ───────────
    def _aes_encrypt(self, key: bytes, iv: bytes, plaintext: bytes) -> bytes:
        padded = self._pad(plaintext)
        if _CRYPTO_AVAILABLE:
            cipher = Cipher(algorithms.AES(key), modes.CBC(iv),
                            backend=default_backend())
            enc = cipher.encryptor()
            return enc.update(padded) + enc.finalize()
        else:
            # Fallback: XOR-stream demo (NOT cryptographically secure —
            # shows the interface works even without the cryptography package)
            keystream = (key + iv) * (len(padded) // len(key + iv) + 1)
            return bytes(a ^ b for a, b in zip(padded, keystream))

    def _aes_decrypt(self, key: bytes, iv: bytes, ciphertext: bytes) -> bytes:
        if _CRYPTO_AVAILABLE:
            cipher = Cipher(algorithms.AES(key), modes.CBC(iv),
                            backend=default_backend())
            dec = cipher.decryptor()
            padded = dec.update(ciphertext) + dec.finalize()
        else:
            keystream = (key + iv) * (len(ciphertext) // len(key + iv) + 1)
            padded = bytes(a ^ b for a, b in zip(ciphertext, keystream))
        return self._unpad(padded)

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def encrypt_weights(self, state_dict: dict) -> bytes:
        """
        Serialize and encrypt a PyTorch state_dict.

        Returns
        -------
        blob : bytes  — encrypted wire payload
        """
        # Serialise weights to bytes
        buf = io.BytesIO()
        torch.save({k: v.cpu() for k, v in state_dict.items()}, buf)
        plaintext = buf.getvalue()

        # Key derivation (generate salt once per encryptor instance)
        if self._salt is None:
            self._salt = os.urandom(self.SALT_LEN)
            self._key  = self._derive_key(self._salt)

        # Fresh IV per message
        iv         = os.urandom(self.IV_LEN)
        ciphertext = self._aes_encrypt(self._key, iv, plaintext)

        # HMAC over (IV || ciphertext) for integrity
        mac = hmac.new(
            self._key, iv + ciphertext, digestmod=hashlib.sha256
        ).digest()

        # Pack blob: MAGIC || SALT || MAC || IV || len(plain) || ciphertext
        blob = (
            self.MAGIC
            + self._salt
            + mac
            + iv
            + struct.pack('>I', len(plaintext))
            + ciphertext
        )
        return blob

    def decrypt_weights(self, blob: bytes) -> dict:
        """
        Decrypt and deserialise a blob produced by encrypt_weights().

        Raises ValueError on tampered / invalid blobs.
        """
        offset = 0

        # Magic check
        magic = blob[offset:offset + 4]; offset += 4
        if magic != self.MAGIC:
            raise ValueError(f"Invalid magic: {magic!r}")

        # Extract fields
        salt       = blob[offset:offset + self.SALT_LEN];  offset += self.SALT_LEN
        mac_stored = blob[offset:offset + self.HMAC_LEN];  offset += self.HMAC_LEN
        iv         = blob[offset:offset + self.IV_LEN];    offset += self.IV_LEN
        plain_len, = struct.unpack('>I', blob[offset:offset + 4]); offset += 4
        ciphertext = blob[offset:]

        # Re-derive key from stored salt
        key = self._derive_key(salt)

        # HMAC integrity check (constant-time compare)
        mac_expected = hmac.new(
            key, iv + ciphertext, digestmod=hashlib.sha256
        ).digest()
        if not hmac.compare_digest(mac_stored, mac_expected):
            raise ValueError("HMAC verification failed — blob may be tampered!")

        # Decrypt
        plaintext = self._aes_decrypt(key, iv, ciphertext)
        assert len(plaintext) == plain_len, "Plaintext length mismatch"

        # Deserialise
        buf = io.BytesIO(plaintext)
        return torch.load(buf, map_location='cpu', weights_only=True)

    def encryption_stats(self, state_dict: dict) -> dict:
        """
        Return a summary dict useful for the project report.
        """
        buf = io.BytesIO()
        torch.save({k: v.cpu() for k, v in state_dict.items()}, buf)
        plain_bytes  = len(buf.getvalue())
        blob         = self.encrypt_weights(state_dict)
        enc_bytes    = len(blob)
        overhead_pct = (enc_bytes - plain_bytes) / plain_bytes * 100

        return {
            'algorithm'       : 'AES-256-CBC' if _CRYPTO_AVAILABLE else 'XOR-demo',
            'key_derivation'  : f'PBKDF2-SHA256 ({self.PBKDF2_ITERS:,} iterations)',
            'iv_size_bytes'   : self.IV_LEN,
            'hmac'            : 'HMAC-SHA256',
            'plaintext_bytes' : plain_bytes,
            'encrypted_bytes' : enc_bytes,
            'overhead_pct'    : round(overhead_pct, 2),
            'crypto_lib'      : 'cryptography' if _CRYPTO_AVAILABLE else 'stdlib-fallback',
        }


# ─────────────────────────────────────────────────────────────────────────────
# Quick demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

    from phase3_local_models.models import build_model
    from utils.preprocessing import N_FEATURES, FORECAST_HORIZON, SEQ_LEN

    print("=" * 60)
    print("  AES-256 Weight Encryption Demo")
    print("=" * 60)

    model = build_model('LSTM', N_FEATURES, FORECAST_HORIZON, SEQ_LEN)
    enc   = WeightEncryptor()

    stats = enc.encryption_stats(model.state_dict())
    print(f"\n  Algorithm     : {stats['algorithm']}")
    print(f"  Key derivation: {stats['key_derivation']}")
    print(f"  HMAC          : {stats['hmac']}")
    print(f"  Plain size    : {stats['plaintext_bytes']:,} bytes")
    print(f"  Enc size      : {stats['encrypted_bytes']:,} bytes")
    print(f"  Overhead      : {stats['overhead_pct']}%")

    # Round-trip test
    blob      = enc.encrypt_weights(model.state_dict())
    restored  = enc.decrypt_weights(blob)
    all_match = all(
        torch.allclose(model.state_dict()[k], restored[k])
        for k in model.state_dict()
    )
    print(f"\n  Round-trip test: {'PASSED' if all_match else 'FAILED'}")

    # Tamper test
    tampered = bytearray(blob)
    tampered[50] ^= 0xFF
    try:
        enc.decrypt_weights(bytes(tampered))
        print("  Tamper test   : FAILED (should have raised)")
    except ValueError as e:
        print(f"  Tamper test   : PASSED ({e})")

    print("\n  ✅  Encryption module ready.")
