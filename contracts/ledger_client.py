import argparse
import json
import math
import os
import sys
from decimal import Decimal
from pathlib import Path

import solcx
from dotenv import load_dotenv
from web3 import Web3

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from contracts.zk_range_proof import (
    build_quota_range_proof,
    proof_digest,
    verify_quota_range_proof,
)


SOLC_VERSION = "0.8.20"
UNITS_SCALE = 1000
# The one-shot `contract-deploy` compose service writes the deployed address here (shared volume),
# so `docker compose up` needs no manual copy/paste of CONTRACT_ADDRESS.
CONTRACT_ADDRESS_FILE = Path(os.getenv("CONTRACT_ADDRESS_FILE", "/shared/contract_address"))


def resolve_contract_address() -> str:
    address = os.getenv("CONTRACT_ADDRESS", "").strip()
    if not address and CONTRACT_ADDRESS_FILE.exists():
        address = CONTRACT_ADDRESS_FILE.read_text(encoding="utf-8").strip()
    if not address:
        raise RuntimeError(
            "No ledger address: set CONTRACT_ADDRESS or run `python -m contracts.ledger_client --deploy`."
        )
    return address


def compile_ledger() -> tuple[list[dict], str]:
    if not any(str(version) == SOLC_VERSION for version in solcx.get_installed_solc_versions()):
        solcx.install_solc(SOLC_VERSION)

    source_path = Path(__file__).with_name("TuniSovereignLedger.sol")
    compiled = solcx.compile_source(
        source_path.read_text(encoding="utf-8"),
        output_values=["abi", "bin"],
        solc_version=SOLC_VERSION,
    )
    artifact = compiled[f"<stdin>:TuniSovereignLedger"]
    return artifact["abi"], artifact["bin"]


def _connection() -> tuple[Web3, str, object | None]:
    web3 = Web3(Web3.HTTPProvider(os.getenv("WEB3_RPC_URL", "http://localhost:8545")))
    if not web3.is_connected():
        raise ConnectionError("Could not connect to WEB3_RPC_URL.")
    if (
        web3.eth.chain_id != 31337
        and os.getenv("ALLOW_PUBLIC_CHAIN_TRANSACTIONS", "").lower() != "true"
    ):
        raise RuntimeError(
            "Public-chain transactions require ALLOW_PUBLIC_CHAIN_TRANSACTIONS=true."
        )

    private_key = os.getenv("AGENT_PRIVATE_KEY")
    if private_key:
        account = web3.eth.account.from_key(private_key)
        sender = account.address
    else:
        if web3.eth.chain_id != 31337:
            raise RuntimeError(
                "AGENT_PRIVATE_KEY is required for every network except local Anvil."
            )
        accounts = web3.eth.accounts
        if not accounts:
            raise RuntimeError("The local Anvil node exposes no unlocked accounts.")
        account = None
        sender = accounts[0]
    return web3, sender, account


def _send_transaction(web3: Web3, sender: str, account, operation, value: int = 0):
    transaction = operation.build_transaction(
        {
            "from": sender,
            "nonce": web3.eth.get_transaction_count(sender, "pending"),
            "chainId": web3.eth.chain_id,
            "gas": operation.estimate_gas({"from": sender, "value": value}) + 50000,
            "gasPrice": web3.eth.gas_price,
            "value": value,
        }
    )
    if account is None:
        tx_hash = web3.eth.send_transaction(transaction)
    else:
        signed = account.sign_transaction(transaction)
        tx_hash = web3.eth.send_raw_transaction(signed.raw_transaction)

    receipt = web3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
    if receipt.status != 1:
        raise RuntimeError(f"Transaction {_hex_hash(tx_hash)} reverted.")
    return receipt


def _hex_hash(value) -> str:
    hex_value = value.hex()
    return hex_value if hex_value.startswith("0x") else f"0x{hex_value}"


def deploy_ledger() -> dict:
    web3, sender, account = _connection()
    abi, bytecode = compile_ledger()
    factory = web3.eth.contract(abi=abi, bytecode=bytecode)
    receipt = _send_transaction(web3, sender, account, factory.constructor())
    funding_receipt = None
    if web3.eth.chain_id == 31337:
        contract = web3.eth.contract(address=receipt.contractAddress, abi=abi)
        funding_receipt = _send_transaction(
            web3,
            sender,
            account,
            contract.functions.fund(),
            value=10**18,
        )
    return {
        "contract_address": receipt.contractAddress,
        "deployment_tx_hash": _hex_hash(receipt.transactionHash),
        "funding_tx_hash": (
            _hex_hash(funding_receipt.transactionHash) if funding_receipt else None
        ),
        "block_number": receipt.blockNumber,
        "chain_id": web3.eth.chain_id,
        "owner": sender,
    }


def _scaled_units(value: float) -> int:
    decimal_value = Decimal(str(value))
    if not decimal_value.is_finite() or not math.isfinite(value) or decimal_value < 0:
        raise ValueError("Quota units must be non-negative.")
    scaled = decimal_value * UNITS_SCALE
    if scaled != scaled.to_integral_value():
        raise ValueError("Quota units may have at most three decimal places.")
    return int(scaled)


def anchor_quota_settlement(
    contract_address: str,
    node_code: str,
    governorate: str,
    agent_thread_id: str,
    approved_units: float,
    max_quota: float,
    commitment_hash: str | None = None,
    range_proof: dict | None = None,
    proof_context: dict | None = None,
) -> dict:
    if not Web3.is_address(contract_address):
        raise ValueError("CONTRACT_ADDRESS must be a valid EVM address.")
    if not governorate.strip() or not agent_thread_id.strip():
        raise ValueError("Governorate and agent thread ID are required.")

    approved = _scaled_units(approved_units)
    maximum = _scaled_units(max_quota)
    if maximum <= 0 or approved > maximum:
        raise ValueError("Approved units must not exceed the positive maximum quota.")

    web3, sender, account = _connection()
    abi, _ = compile_ledger()
    checksum_address = Web3.to_checksum_address(contract_address)
    if not web3.eth.get_code(checksum_address):
        raise ValueError("CONTRACT_ADDRESS does not contain a deployed contract.")
    contract = web3.eth.contract(
        address=checksum_address, abi=abi
    )
    if range_proof is None:
        if commitment_hash is not None:
            raise ValueError("A quota range proof is required for a supplied commitment.")
        proof_context = proof_context or {
            "node_code": node_code,
            "governorate": governorate,
            "thread_id": agent_thread_id,
            "purpose": "quota",
        }
        proof_bundle = build_quota_range_proof(
            approved_units, max_quota, proof_context
        )
        range_proof = proof_bundle["proof"]
        commitment_hash = proof_bundle["commitment_hash"]
    elif not verify_quota_range_proof(
        range_proof,
        expected_context=proof_context,
        expected_max_quota=max_quota,
    ):
        raise ValueError("The supplied quota range proof is invalid.")
    elif commitment_hash != proof_digest(range_proof):
        raise ValueError("Commitment hash does not match the supplied quota proof.")

    if commitment_hash is None:
        raise RuntimeError("Quota proof generation did not return a commitment hash.")
    if len(commitment_hash) != 66 or not commitment_hash.startswith("0x"):
        raise ValueError("Commitment must be a 32-byte 0x-prefixed hash.")
    try:
        commitment = bytes.fromhex(commitment_hash[2:])
    except ValueError as exc:
        raise ValueError("Commitment must be a 32-byte 0x-prefixed hash.") from exc
    # Default (spec listing 4): the contract itself reverts when allocated > max, at the cost of
    # publishing the units. ONCHAIN_QUOTA_ENFORCEMENT=false keeps the units private (commitment only).
    enforce_on_chain = os.getenv("ONCHAIN_QUOTA_ENFORCEMENT", "true").lower() == "true"
    if enforce_on_chain:
        operation = contract.functions.anchorQuotaSettlement(
            commitment, governorate, agent_thread_id, approved, maximum
        )
    else:
        operation = contract.functions.anchorCommitment(commitment)
    receipt = _send_transaction(web3, sender, account, operation)
    settlement = contract.functions.settlements(commitment).call()
    if (
        settlement[0] != commitment
        or settlement[1] == 0
        or settlement[2].lower() != sender.lower()
    ):
        raise RuntimeError("The mined transaction did not persist the expected commitment.")
    return {
        "commitment_hash": commitment_hash,
        "tx_hash": _hex_hash(receipt.transactionHash),
        "block_number": receipt.blockNumber,
        "chain_id": web3.eth.chain_id,
        "submitted_on_chain": True,
        "is_zero_knowledge_proof": True,
        "proof_verified_off_chain": True,
        "proof_type": "Pedersen bit-decomposition Fiat-Shamir range proof",
        "quota_range_proof": range_proof,
        "quota_enforced_on_chain": enforce_on_chain,
        "is_verified_on_chain": True,
    }


def release_producer_payout(
    contract_address: str,
    commitment_hash: str,
    producer_address: str,
    amount_tnd: float,
) -> dict:
    if not Web3.is_address(contract_address) or not Web3.is_address(producer_address):
        raise ValueError("Contract and producer addresses must be valid EVM addresses.")
    if len(commitment_hash) != 66 or not commitment_hash.startswith("0x"):
        raise ValueError("Commitment must be a 32-byte 0x-prefixed hash.")
    try:
        commitment = bytes.fromhex(commitment_hash[2:])
    except ValueError as exc:
        raise ValueError("Commitment must be a 32-byte 0x-prefixed hash.") from exc

    amount = Decimal(str(amount_tnd))
    wei_per_demo_tnd = int(os.getenv("DEMO_WEI_PER_TND", "1000000000"))
    if not amount.is_finite() or amount <= 0 or wei_per_demo_tnd <= 0:
        raise ValueError("Demo payout and conversion factor must be positive finite values.")
    amount_wei = int(amount * wei_per_demo_tnd)
    if amount_wei <= 0:
        raise ValueError("Demo payout is below the smallest supported local amount.")

    web3, sender, account = _connection()
    abi, _ = compile_ledger()
    checksum_contract = Web3.to_checksum_address(contract_address)
    checksum_producer = Web3.to_checksum_address(producer_address)
    if not web3.eth.get_code(checksum_contract):
        raise ValueError("CONTRACT_ADDRESS does not contain a deployed contract.")
    contract = web3.eth.contract(address=checksum_contract, abi=abi)
    operation = contract.functions.releaseProducerPayout(
        commitment,
        checksum_producer,
        amount_wei,
    )
    receipt = _send_transaction(web3, sender, account, operation)
    settlement = contract.functions.settlements(commitment).call()
    if (
        not settlement[3]
        or settlement[4].lower() != checksum_producer.lower()
        or settlement[5] != amount_wei
    ):
        raise RuntimeError("The mined transaction did not persist the expected producer payout.")
    return {
        "payout_tx_hash": _hex_hash(receipt.transactionHash),
        "payout_recipient": checksum_producer,
        "payout_amount_wei": amount_wei,
        "payout_amount_tnd": str(amount),
        "payout_currency_note": "local test-ETH conversion only; not a TND payment",
        "payout_submitted_on_chain": True,
    }


def verify_on_chain_receipt(
    contract_address: str,
    commitment_hash: str,
    transaction_hash: str,
) -> dict:
    if not Web3.is_address(contract_address):
        raise ValueError("CONTRACT_ADDRESS must be a valid EVM address.")
    if len(commitment_hash) != 66 or not commitment_hash.startswith("0x"):
        raise ValueError("Commitment must be a 32-byte 0x-prefixed hash.")
    try:
        commitment = bytes.fromhex(commitment_hash[2:])
        transaction = Web3.to_bytes(hexstr=transaction_hash)
    except ValueError as exc:
        raise ValueError("Commitment or transaction hash is malformed.") from exc
    if len(transaction) != 32:
        raise ValueError("Transaction hash must contain exactly 32 bytes.")

    web3, _, _ = _connection()
    receipt = web3.eth.get_transaction_receipt(transaction)
    checksum_address = Web3.to_checksum_address(contract_address)
    if not web3.eth.get_code(checksum_address):
        raise ValueError("CONTRACT_ADDRESS does not contain a deployed contract.")
    transaction_receipt = web3.eth.get_transaction_receipt(transaction)
    transaction_data = web3.eth.get_transaction(transaction)
    abi, _ = compile_ledger()
    contract = web3.eth.contract(
        address=checksum_address,
        abi=abi,
    )
    settlement = contract.functions.settlements(commitment).call()
    anchor_events = contract.events.CommitmentAnchored().process_receipt(
        transaction_receipt
    )
    matching_anchor_event = any(
        event["args"]["commitment"] == commitment for event in anchor_events
    )
    verified = (
        transaction_receipt.status == 1
        and transaction_data.to is not None
        and transaction_data.to.lower() == checksum_address.lower()
        and matching_anchor_event
        and settlement[0] == commitment
        and settlement[1] > 0
    )
    return {
        "verified": verified,
        "commitment_hash": commitment_hash,
        "transaction_hash": _hex_hash(transaction_receipt.transactionHash),
        "block_number": transaction_receipt.blockNumber,
        "chain_id": web3.eth.chain_id,
        "is_zero_knowledge_proof": False,
    }


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(
        description="Deploy the quota ledger or anchor a simulated quota commitment."
    )
    parser.add_argument("--deploy", action="store_true", help="Deploy the Solidity ledger.")
    parser.add_argument("--anchor", action="store_true", help="Anchor one quota commitment.")
    parser.add_argument("--node-code", default="SFAX-OLIVE-LOT-04")
    parser.add_argument("--governorate", default="Sfax")
    parser.add_argument("--thread-id", default="track08-local-demo")
    parser.add_argument("--approved-units", type=float, default=3150.0)
    parser.add_argument("--max-quota", type=float, default=4200.0)
    args = parser.parse_args()

    contract_address = os.getenv("CONTRACT_ADDRESS", "")
    if args.deploy:
        deployment = deploy_ledger()
        contract_address = deployment["contract_address"]
        print(json.dumps(deployment, indent=2))
        try:
            CONTRACT_ADDRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
            CONTRACT_ADDRESS_FILE.write_text(contract_address, encoding="utf-8")
        except OSError as exc:
            print(f"(address not written to {CONTRACT_ADDRESS_FILE}: {exc})")
    if args.anchor:
        if not contract_address:
            raise RuntimeError("Set CONTRACT_ADDRESS or deploy with --deploy first.")
        print(json.dumps(
            anchor_quota_settlement(
                contract_address=contract_address,
                node_code=args.node_code,
                governorate=args.governorate,
                agent_thread_id=args.thread_id,
                approved_units=args.approved_units,
                max_quota=args.max_quota,
            ),
            indent=2,
        ))
    if not args.deploy and not args.anchor:
        parser.print_help()


if __name__ == "__main__":
    main()
