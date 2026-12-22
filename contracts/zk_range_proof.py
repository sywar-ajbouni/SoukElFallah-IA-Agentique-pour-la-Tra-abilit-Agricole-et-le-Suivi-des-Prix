import hashlib
import json
import math
import secrets
from decimal import Decimal, InvalidOperation
from functools import lru_cache


_P = int(
    "DAEE028DCF4B42AC67D7E0EDEC18E43F43E152E6B918BCB456EF419EB13DF80F",
    16,
)
_Q = (_P - 1) // 2
_G = 4
_SCALE = 1000


def _canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _hash_scalar(*parts: str) -> int:
    payload = b"SoukElFallah-Pedersen-RangeProof-v1\x00"
    payload += b"\x00".join(part.encode("utf-8") for part in parts)
    return int.from_bytes(hashlib.sha256(payload).digest(), "big") % _Q


@lru_cache(maxsize=1)
def _h_generator() -> int:
    for counter in range(1, 1000):
        digest = hashlib.sha256(
            b"SoukElFallah-Pedersen-H-v1\x00" + str(counter).encode("ascii")
        ).digest()
        candidate = int.from_bytes(digest, "big") % _P
        h = pow(candidate, 2, _P)
        if h != 1 and h != _G:
            return h
    raise RuntimeError("Could not derive the Pedersen secondary generator.")


def _scale_units(value: float) -> int:
    try:
        decimal_value = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("Quota values must be valid decimals.") from exc
    if not decimal_value.is_finite() or not math.isfinite(float(decimal_value)):
        raise ValueError("Quota values must be finite.")
    scaled = decimal_value * _SCALE
    if scaled != scaled.to_integral_value():
        raise ValueError("Quota values may have at most three decimal places.")
    return int(scaled)


def _hex(value: int) -> str:
    return format(value, "x")


def _parse_hex(value, upper_bound: int) -> int:
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise ValueError("Proof contains a malformed integer.")
    parsed = int(value, 16)
    if parsed < 0 or parsed >= upper_bound:
        raise ValueError("Proof integer is outside the cryptographic group.")
    return parsed


def _make_bit_proof(bit: int, blinding: int, commitment: int, label: str, index: int, context_hash: str) -> dict:
    h = _h_generator()
    statements = (commitment, commitment * pow(_G, -1, _P) % _P)
    true_branch = bit
    fake_branch = 1 - true_branch
    fake_challenge = secrets.randbelow(_Q)
    fake_response = secrets.randbelow(_Q)
    commitments = [0, 0]
    challenges = [0, 0]
    responses = [0, 0]

    commitments[fake_branch] = (
        pow(h, fake_response, _P)
        * pow(pow(statements[fake_branch], fake_challenge, _P), -1, _P)
    ) % _P
    nonce = secrets.randbelow(_Q)
    commitments[true_branch] = pow(h, nonce, _P)

    challenge = _hash_scalar(
        context_hash,
        label,
        str(index),
        _hex(commitment),
        _hex(commitments[0]),
        _hex(commitments[1]),
    )
    challenges[fake_branch] = fake_challenge
    challenges[true_branch] = (challenge - fake_challenge) % _Q
    responses[fake_branch] = fake_response
    responses[true_branch] = (
        nonce + challenges[true_branch] * blinding
    ) % _Q
    return {
        "commitment": _hex(commitment),
        "t0": _hex(commitments[0]),
        "t1": _hex(commitments[1]),
        "c0": _hex(challenges[0]),
        "c1": _hex(challenges[1]),
        "s0": _hex(responses[0]),
        "s1": _hex(responses[1]),
    }


def _prove_bits(value: int, bit_count: int, label: str, context_hash: str) -> tuple[list[dict], int, int]:
    h = _h_generator()
    proofs = []
    aggregate = 1
    aggregate_blinding = 0
    for index in range(bit_count):
        bit = (value >> index) & 1
        blinding = secrets.randbelow(_Q)
        commitment = (
            pow(_G, bit, _P) * pow(h, blinding, _P)
        ) % _P
        proofs.append(
            _make_bit_proof(bit, blinding, commitment, label, index, context_hash)
        )
        aggregate = aggregate * pow(commitment, 1 << index, _P) % _P
        aggregate_blinding = (
            aggregate_blinding + blinding * (1 << index)
        ) % _Q
    return proofs, aggregate, aggregate_blinding


def _verify_bits(proofs, bit_count: int, label: str, context_hash: str) -> int:
    if not isinstance(proofs, list) or len(proofs) != bit_count:
        raise ValueError("Proof has the wrong number of bit commitments.")

    h = _h_generator()
    aggregate = 1
    for index, bit_proof in enumerate(proofs):
        commitment = _parse_hex(bit_proof["commitment"], _P)
        t0 = _parse_hex(bit_proof["t0"], _P)
        t1 = _parse_hex(bit_proof["t1"], _P)
        c0 = _parse_hex(bit_proof["c0"], _Q)
        c1 = _parse_hex(bit_proof["c1"], _Q)
        s0 = _parse_hex(bit_proof["s0"], _Q)
        s1 = _parse_hex(bit_proof["s1"], _Q)
        statements = (commitment, commitment * pow(_G, -1, _P) % _P)
        challenge = _hash_scalar(
            context_hash,
            label,
            str(index),
            _hex(commitment),
            _hex(t0),
            _hex(t1),
        )
        if (c0 + c1) % _Q != challenge:
            raise ValueError("Bit proof challenge is invalid.")
        if pow(h, s0, _P) != t0 * pow(statements[0], c0, _P) % _P:
            raise ValueError("Bit-zero proof is invalid.")
        if pow(h, s1, _P) != t1 * pow(statements[1], c1, _P) % _P:
            raise ValueError("Bit-one proof is invalid.")
        aggregate = aggregate * pow(commitment, 1 << index, _P) % _P
    return aggregate


def proof_digest(proof: dict) -> str:
    digest = hashlib.sha256(_canonical_json(proof).encode("ascii")).hexdigest()
    return "0x" + digest


def build_quota_range_proof(
    approved_units: float,
    max_quota: float,
    context: dict,
) -> dict:
    approved = _scale_units(approved_units)
    maximum = _scale_units(max_quota)
    if maximum <= 0 or approved < 0 or approved > maximum:
        raise ValueError("Approved units must be within the positive maximum quota.")
    if maximum >= _Q:
        raise ValueError("Maximum quota is too large for the proof group.")
    if not isinstance(context, dict):
        raise ValueError("Proof context must be a JSON object.")

    context_hash = hashlib.sha256(
        _canonical_json(context).encode("utf-8")
    ).hexdigest()
    bit_count = max(1, maximum.bit_length())
    value_bits, value_commitment, value_blinding = _prove_bits(
        approved, bit_count, "value", context_hash
    )
    complement = maximum - approved
    complement_bits, complement_commitment, complement_blinding = _prove_bits(
        complement, bit_count, "complement", context_hash
    )

    h = _h_generator()
    statement = (
        value_commitment
        * complement_commitment
        * pow(pow(_G, maximum, _P), -1, _P)
    ) % _P
    nonce = secrets.randbelow(_Q)
    commitment_to_nonce = pow(h, nonce, _P)
    challenge = _hash_scalar(
        context_hash,
        str(maximum),
        _hex(value_commitment),
        _hex(complement_commitment),
        _hex(commitment_to_nonce),
    )
    response = (
        nonce + challenge * (value_blinding + complement_blinding)
    ) % _Q

    proof = {
        "version": "pedersen-bit-range-v1",
        "scale": _SCALE,
        "max_quota_scaled": maximum,
        "context_hash": context_hash,
        "commitment": _hex(value_commitment),
        "complement_commitment": _hex(complement_commitment),
        "value_bits": value_bits,
        "complement_bits": complement_bits,
        "sum_proof": {
            "t": _hex(commitment_to_nonce),
            "s": _hex(response),
        },
    }
    return {
        "proof": proof,
        "commitment_hash": proof_digest(proof),
        "max_quota_scaled": maximum,
        "proof_type": "Pedersen bit-decomposition Fiat-Shamir range proof",
    }


def verify_quota_range_proof(
    proof: dict,
    expected_context: dict | None = None,
    expected_max_quota: float | None = None,
) -> bool:
    try:
        if not isinstance(proof, dict) or proof.get("version") != "pedersen-bit-range-v1":
            return False
        if proof.get("scale") != _SCALE:
            return False
        maximum = proof["max_quota_scaled"]
        if not isinstance(maximum, int) or maximum <= 0 or maximum >= _Q:
            return False
        if expected_max_quota is not None and _scale_units(expected_max_quota) != maximum:
            return False
        context_hash = proof["context_hash"]
        if (
            not isinstance(context_hash, str)
            or len(context_hash) != 64
            or any(char not in "0123456789abcdef" for char in context_hash)
        ):
            return False
        if expected_context is not None:
            expected_hash = hashlib.sha256(
                _canonical_json(expected_context).encode("utf-8")
            ).hexdigest()
            if expected_hash != context_hash:
                return False

        bit_count = max(1, maximum.bit_length())
        value_commitment = _verify_bits(
            proof["value_bits"], bit_count, "value", context_hash
        )
        complement_commitment = _verify_bits(
            proof["complement_bits"], bit_count, "complement", context_hash
        )
        if value_commitment != _parse_hex(proof["commitment"], _P):
            return False
        if complement_commitment != _parse_hex(proof["complement_commitment"], _P):
            return False

        sum_proof = proof["sum_proof"]
        t = _parse_hex(sum_proof["t"], _P)
        response = _parse_hex(sum_proof["s"], _Q)
        statement = (
            value_commitment
            * complement_commitment
            * pow(pow(_G, maximum, _P), -1, _P)
        ) % _P
        challenge = _hash_scalar(
            context_hash,
            str(maximum),
            _hex(value_commitment),
            _hex(complement_commitment),
            _hex(t),
        )
        return pow(_h_generator(), response, _P) == (
            t * pow(statement, challenge, _P) % _P
        )
    except (KeyError, TypeError, ValueError, InvalidOperation, OverflowError):
        return False
