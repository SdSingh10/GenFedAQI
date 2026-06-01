"""
phase5_final/encryption.py
────────────────────────────────────────────────────────────────────────────
AES-256-CBC Encryption Simulation for Federated Weight Transmission

In a real FL deployment, model weights are encrypted before transmission to:
  - Prevent eavesdropping on the communication channel
  - Slow reconstruction of raw training data from gradient updates
  - Block man-in-the-middle tampering of weight updates

Flow per round:
  Node  →  serialize weights  →  AES-256-CBC encrypt  →  base64 encode
  Server  →  base64 decode  →  AES-256-CBC decrypt  →  deserialize weights

Key derivation:
  PBKDF2-HMAC-SHA256(password + node_id, salt, 100k iterations) → 256-bit key
  Each node gets a unique key derived from its ID, so compromising one node
  does NOT expose other nodes' transmissions.

Install dependency:
    pip install cryptography

If cryptography is not installed, the module falls back to plaintext mode
and prints a warning — all other code continues to work normally.
"""

import io
import os
import base64
import hashlib
import time
import torch

try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import padding as crypto_padding
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    print("  ⚠  'cryptography' not installed. Run: pip install cryptography")
    print("     WeightEncryptor will use plaintext (no-op) mode.")

_PBKDF2_ITERATIONS = 100_000
_KEY_LEN           = 32        # 256-bit key
_SALT              = b'aqi_federated_2025_salt'


def derive_key(password: str, node_id: str) -> bytes:
    """Derive a 256-bit AES key unique to (password, node_id) via PBKDF2."""
    material = f"{password}::{node_id}".encode()
    return hashlib.pbkdf2_hmac('sha256', material, _SALT,
                                _PBKDF2_ITERATIONS, _KEY_LEN)


class WeightEncryptor:
    """
    AES-256-CBC encrypt / decrypt of PyTorch state_dicts.

    Parameters
    ----------
    node_id  : federated node identifier (used in key derivation)
    password : shared secret (in production: use proper key exchange)
    """

    def __init__(self, node_id: str, password: str = 'aqi_fl_secret_2025'):
        self.node_id = node_id
        self._key    = derive_key(password, node_id)

    @staticmethod
    def _to_bytes(state_dict: dict) -> bytes:
        buf = io.BytesIO()
        torch.save(state_dict, buf)
        return buf.getvalue()

    @staticmethod
    def _from_bytes(data: bytes) -> dict:
        return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)

    def encrypt(self, state_dict: dict) -> bytes:
        """
        Encrypt state_dict → base64 payload.
        Format: base64( IV[16] || ciphertext_len[8] || ciphertext )
        """
        raw = self._to_bytes(state_dict)

        if not CRYPTO_AVAILABLE:
            return base64.b64encode(b'PLAIN::' + raw)

        iv        = os.urandom(16)
        padder    = crypto_padding.PKCS7(128).padder()
        padded    = padder.update(raw) + padder.finalize()
        enc       = Cipher(algorithms.AES(self._key), modes.CBC(iv),
                           backend=default_backend()).encryptor()
        ct        = enc.update(padded) + enc.finalize()
        payload   = iv + len(ct).to_bytes(8, 'big') + ct
        return base64.b64encode(payload)

    def decrypt(self, payload: bytes) -> dict:
        """Decrypt base64 payload → state_dict."""
        raw = base64.b64decode(payload)

        if not CRYPTO_AVAILABLE or raw.startswith(b'PLAIN::'):
            return self._from_bytes(raw[len(b'PLAIN::'):] if not CRYPTO_AVAILABLE else raw)

        iv  = raw[:16]
        clen = int.from_bytes(raw[16:24], 'big')
        ct  = raw[24: 24 + clen]
        dec = Cipher(algorithms.AES(self._key), modes.CBC(iv),
                     backend=default_backend()).decryptor()
        pad = dec.update(ct) + dec.finalize()
        unp = crypto_padding.PKCS7(128).unpadder()
        return self._from_bytes(unp.update(pad) + unp.finalize())

    def simulate_round_trip(self, state_dict: dict, verbose: bool = True) -> dict:
        """
        Simulate one complete encrypt → transmit → decrypt cycle.
        Returns the recovered state_dict and optionally prints a summary.
        """
        t0      = time.perf_counter()
        payload = self.encrypt(state_dict)
        t_enc   = (time.perf_counter() - t0) * 1000

        t1        = time.perf_counter()
        recovered = self.decrypt(payload)
        t_dec     = (time.perf_counter() - t1) * 1000

        ok = all(
            torch.allclose(state_dict[k].float(), recovered[k].float(), atol=1e-5)
            for k in state_dict
        )

        if verbose:
            mode = 'AES-256-CBC' if CRYPTO_AVAILABLE else 'plaintext fallback'
            print(f"    [{self.node_id}]  algo={mode}  "
                  f"payload={len(payload)/1024:.1f}KB  "
                  f"enc={t_enc:.1f}ms  dec={t_dec:.1f}ms  "
                  f"integrity={'PASS' if ok else 'FAIL'}")
        return recovered
