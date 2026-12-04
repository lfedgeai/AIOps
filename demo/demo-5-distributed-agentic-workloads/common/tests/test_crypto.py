import json

import pytest
from nacl.exceptions import CryptoError
from pydantic import ValidationError
from superbp_common.crypto import (
    canonical_json,
    generate_epoch_key,
    generate_keypair,
    group_open,
    group_seal,
    mint_token,
    open_sealed,
    seal_to_agent,
    sign_message,
    sign_ptc,
    verify_message,
    verify_ptc,
    verify_token,
)
from superbp_common.schemas import MeshMessage, PTCEnvelope


def _message(**kwargs) -> MeshMessage:
    base = {
        "from_agent": "agent-a",
        "to_agent": "agent-b",
        "msg_type": "task.request",
        "payload": {"hello": "world"},
    }
    base.update(kwargs)
    return MeshMessage(**base)


def test_keypair_sign_verify_roundtrip():
    priv, pub = generate_keypair()
    msg = _message()
    sign_message(priv, msg)
    assert msg.sig
    assert verify_message(pub, msg)


def test_tampered_message_fails_verification():
    priv, pub = generate_keypair()
    msg = _message()
    sign_message(priv, msg)
    msg.payload = {"hello": "tampered"}
    assert not verify_message(pub, msg)


def test_unsigned_message_fails():
    msg = _message()
    assert not verify_message(generate_keypair()[1], msg)


def test_seal_open_roundtrip():
    recipient_priv, recipient_pub = generate_keypair()
    plaintext = canonical_json({"secret": "ripple-on-3v3"})
    sealed = seal_to_agent(recipient_pub, plaintext)
    assert open_sealed(recipient_priv, sealed) == plaintext


def test_seal_with_wrong_key_fails():
    _, recipient_pub = generate_keypair()
    other_priv, _ = generate_keypair()
    sealed = seal_to_agent(recipient_pub, b"secret")
    with pytest.raises(CryptoError):
        open_sealed(other_priv, sealed)


def test_group_seal_open_roundtrip_and_wrong_key():
    key = generate_epoch_key()
    sealed = group_seal(key, b"broadcast")
    assert group_open(key, sealed) == b"broadcast"
    with pytest.raises(CryptoError):
        group_open(generate_epoch_key(), sealed)


def test_epoch_keys_are_distinct():
    assert generate_epoch_key() != generate_epoch_key()


def test_canonical_json_is_deterministic():
    a = canonical_json({"b": 1, "a": [2, 3]})
    b = canonical_json(json.loads('{"a": [2, 3], "b": 1}'))
    assert a == b


def test_token_mint_verify():
    token = mint_token("registry-secret", "agent-42")
    assert token.startswith("v1.agent-42.")
    assert verify_token("registry-secret", token) == "agent-42"
    assert verify_token("wrong-secret", token) is None
    assert verify_token("registry-secret", "garbage") is None
    assert verify_token("registry-secret", "v2.agent-42.abc") is None


def test_ptc_sign_verify_roundtrip():
    priv, pub = generate_keypair()
    env = PTCEnvelope(
        sender_class="external",
        source="get_vendor_quotes",
        taint=True,
        trust_label="untrusted",
        issuer="agent-42",
    )
    sign_ptc(priv, env)
    assert env.signature
    assert verify_ptc(pub, env)


def test_ptc_tamper_or_wrong_key_fails():
    priv, pub = generate_keypair()
    other_priv, other_pub = generate_keypair()
    env = PTCEnvelope(sender_class="human", source="airlock", issuer="airlock")
    sign_ptc(priv, env)
    assert verify_ptc(pub, env)
    assert not verify_ptc(other_pub, env)
    env.taint = True
    assert not verify_ptc(pub, env)
    assert not verify_ptc(pub, PTCEnvelope(source="unsigned"))


def test_mesh_message_payload_xor_sealed():
    with pytest.raises(ValidationError):
        MeshMessage(from_agent="a", to_agent="b", msg_type="x", payload=None, sealed=None)
    with pytest.raises(ValidationError):
        MeshMessage(
            from_agent="a",
            to_agent="b",
            msg_type="x",
            payload={"k": 1},
            sealed="base64blob",
        )
    msg = MeshMessage(from_agent="a", to_agent="b", msg_type="x", sealed="base64blob")
    assert msg.payload is None
