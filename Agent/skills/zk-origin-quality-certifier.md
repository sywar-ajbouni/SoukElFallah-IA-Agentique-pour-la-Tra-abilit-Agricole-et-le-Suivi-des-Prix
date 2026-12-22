---
name: ZKOriginAndQualityCertifierSkill
description: Prove approved_units <= max_quota with a Pedersen range proof, refuse failed quality, anchor the digest on the EVM ledger and release the test-ETH payout.
---
# ZKOriginAndQualityCertifierSkill
- `prove(...)`: raises if quality failed or the quota is breached; verifies its own proof.
- `settle(...)`: anchors `proof_digest` through `contracts/ledger_client.py` when `ANCHOR_SETTLEMENTS=true`
  (address from `CONTRACT_ADDRESS` or the shared file written by `contract-deploy`); otherwise returns an
  explicitly non-anchored receipt.
- The proof is verified off-chain; the chain stores only the digest. Tests: `ZKOriginAndQualityCertifierSkillTests`.
