"""Crypto primitives for the Agent Mesh.

- Identity: Ed25519 signing keypairs (agents, bus message authentication).
- P2P encryption: X25519 SealedBox, with Ed25519 keys converted via the
  crypto_sign_ed25519_{pk,sk}_to_curve25519 bindings.
- Group encryption: NaCl SecretBox with rotating epoch keys distributed by the bus.
- Mesh tokens: HMAC-SHA256 bearer tokens minted by the registry.

Key material never leaves the owning process; only public keys are registered.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from typing import Any

import nacl.encoding
import nacl.signing
from nacl.bindings import (
    crypto_sign_ed25519_pk_to_curve25519,
    crypto_sign_ed25519_sk_to_curve25519,
)
from nacl.exceptions import BadSignatureError
from nacl.public import PrivateKey, PublicKey, SealedBox
from nacl.secret import SecretBox
from nacl.utils import random as nacl_random

from .schemas import MeshMessage, PTCEnvelope

GENESIS_HASH = "0" * 64


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def unb64(data: str) -> bytes:
    return base64.b64decode(data.encode("ascii"))


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON encoding used for signatures and hashes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- identity


def generate_keypair() -> tuple[str, str]:
    """Generate an Ed25519 signing keypair.

    Returns (private_key_b64, public_key_b64). The private key is the 32-byte seed.
    """
    sk = nacl.signing.SigningKey.generate()
    return b64(bytes(sk)), b64(bytes(sk.verify_key))


def _signing_key(private_b64: str) -> nacl.signing.SigningKey:
    return nacl.signing.SigningKey(unb64(private_b64))


def sign_bytes(private_b64: str, data: bytes) -> str:
    return b64(_signing_key(private_b64).sign(data).signature)


def verify_bytes(public_b64: str, sig_b64: str, data: bytes) -> bool:
    try:
        nacl.signing.VerifyKey(unb64(public_b64)).verify(data, unb64(sig_b64))
        return True
    except (BadSignatureError, ValueError, TypeError):
        return False


def message_signing_bytes(msg: MeshMessage) -> bytes:
    """Canonical bytes covered by a MeshMessage signature (all fields except sig)."""
    return canonical_json(msg.model_dump(exclude={"sig"}))


def sign_message(private_b64: str, msg: MeshMessage) -> MeshMessage:
    msg.sig = sign_bytes(private_b64, message_signing_bytes(msg))
    return msg


def verify_message(public_b64: str, msg: MeshMessage) -> bool:
    if not msg.sig:
        return False
    return verify_bytes(public_b64, msg.sig, message_signing_bytes(msg))


# ---------------------------------------------------------------- PTC envelopes


def ptc_signing_bytes(env: PTCEnvelope) -> bytes:
    """Canonical bytes covered by a PTC envelope signature."""
    return canonical_json(env.model_dump(exclude={"signature"}))


def sign_ptc(private_b64: str, env: PTCEnvelope) -> PTCEnvelope:
    """Sign a PTC envelope in place with the issuer's Ed25519 key."""
    env.signature = sign_bytes(private_b64, ptc_signing_bytes(env))
    return env


def verify_ptc(public_b64: str, env: PTCEnvelope) -> bool:
    """Verify a PTC envelope signature; unsigned or malformed envelopes fail."""
    if not env.signature:
        return False
    return verify_bytes(public_b64, env.signature, ptc_signing_bytes(env))


# ---------------------------------------------------------------- control models


def control_signing_bytes(model: Any) -> bytes:
    """Canonical bytes covered by a control-model signature (SessionGrant /
    ReadReceipt): every field except ``signature``."""
    return canonical_json(model.model_dump(exclude={"signature"}))


def sign_control(private_b64: str, model: Any) -> Any:
    """Sign a control model in place with the issuer's Ed25519 key."""
    model.signature = sign_bytes(private_b64, control_signing_bytes(model))
    return model


def verify_control(public_b64: str, model: Any) -> bool:
    """Verify a control-model signature; unsigned or malformed models fail."""
    if not getattr(model, "signature", ""):
        return False
    return verify_bytes(public_b64, model.signature, control_signing_bytes(model))


# ---------------------------------------------------------------- p2p sealing


def _ed25519_pk_to_curve25519(public_b64: str) -> bytes:
    return crypto_sign_ed25519_pk_to_curve25519(unb64(public_b64))


def _ed25519_sk_to_curve25519(private_b64: str) -> bytes:
    seed = unb64(private_b64)
    sk64 = seed + bytes(nacl.signing.SigningKey(seed).verify_key)
    return crypto_sign_ed25519_sk_to_curve25519(sk64)


def seal_to_agent(recipient_public_b64: str, plaintext: bytes) -> str:
    """Seal plaintext to an agent's registered Ed25519 public key (converted to X25519)."""
    box = SealedBox(PublicKey(_ed25519_pk_to_curve25519(recipient_public_b64)))
    return b64(box.encrypt(plaintext))


def open_sealed(private_b64: str, sealed_b64: str) -> bytes:
    """Open a payload sealed to our public key using our private key."""
    box = SealedBox(PrivateKey(_ed25519_sk_to_curve25519(private_b64)))
    return box.decrypt(unb64(sealed_b64))


# ---------------------------------------------------------------- epoch group keys


def generate_epoch_key() -> str:
    """A fresh symmetric SecretBox key (base64) for a bus epoch."""
    return b64(nacl_random(SecretBox.KEY_SIZE))


def group_seal(key_b64: str, plaintext: bytes) -> str:
    box = SecretBox(unb64(key_b64))
    return b64(box.encrypt(plaintext))


def group_open(key_b64: str, sealed_b64: str) -> bytes:
    box = SecretBox(unb64(key_b64))
    return box.decrypt(unb64(sealed_b64))


# ---------------------------------------------------------------- mesh tokens


def mint_token(secret: str, agent_id: str) -> str:
    """Bearer token: v1.<agent_id>.<hmac_b64url>. Expiry is tracked registry-side."""
    mac = hmac.new(secret.encode("utf-8"), agent_id.encode("utf-8"), hashlib.sha256)
    sig = base64.urlsafe_b64encode(mac.digest()).rstrip(b"=").decode("ascii")
    return f"v1.{agent_id}.{sig}"


def verify_token(secret: str, token: str) -> str | None:
    """Return the agent_id if the token is well-formed and authentic, else None."""
    try:
        prefix, agent_id, sig = token.split(".")
        if prefix != "v1":
            return None
        expected = mint_token(secret, agent_id).split(".", 2)[2]
        if hmac.compare_digest(sig, expected):
            return agent_id
    except (ValueError, AttributeError):
        pass
    return None


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))
