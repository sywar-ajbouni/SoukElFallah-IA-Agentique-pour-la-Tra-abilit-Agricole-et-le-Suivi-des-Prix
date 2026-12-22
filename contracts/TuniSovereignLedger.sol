// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract TuniSovereignLedger {
    struct Settlement {
        bytes32 commitment;
        uint256 timestamp;
        address verifier;
        bool paid;
        address payoutRecipient;
        uint256 payoutAmountWei;
    }

    // Optional public disclosure used only in "quota enforcement" mode (see anchorQuotaSettlement).
    struct QuotaDisclosure {
        string governorate;
        string agentThreadId;
        uint256 allocatedUnits;
        uint256 maxQuotaUnits;
    }

    mapping(bytes32 => Settlement) public settlements;
    mapping(bytes32 => QuotaDisclosure) public quotaDisclosures;
    mapping(address => bool) public authorizedVerifiers;
    address public owner;

    event VerifierAuthorizationChanged(address indexed verifier, bool authorized);
    event CommitmentAnchored(bytes32 indexed commitment, address indexed verifier, uint256 timestamp);
    event ProducerPaid(
        bytes32 indexed commitment,
        address indexed producer,
        uint256 amountWei,
        uint256 timestamp
    );
    event LedgerFunded(address indexed funder, uint256 amountWei);
    event QuotaSettlementAnchored(
        bytes32 indexed commitment,
        uint256 allocatedUnits,
        uint256 maxQuotaUnits,
        uint256 timestamp
    );

    constructor() {
        owner = msg.sender;
        authorizedVerifiers[msg.sender] = true;
        emit VerifierAuthorizationChanged(msg.sender, true);
    }

    modifier onlyOwner() {
        require(msg.sender == owner, "Only owner");
        _;
    }

    modifier onlyVerifier() {
        require(authorizedVerifiers[msg.sender], "Only authorized verifier");
        _;
    }

    function setVerifier(address verifier, bool authorized) external onlyOwner {
        require(verifier != address(0), "Invalid verifier");
        authorizedVerifiers[verifier] = authorized;
        emit VerifierAuthorizationChanged(verifier, authorized);
    }

    function fund() external payable onlyOwner {
        require(msg.value > 0, "Funding amount must be positive");
        emit LedgerFunded(msg.sender, msg.value);
    }

    /// Privacy-preserving mode (ONCHAIN_QUOTA_ENFORCEMENT=false): only the commitment is public. The quota
    /// compliance (allocated <= max) is proven off-chain by the Pedersen range proof.
    function anchorCommitment(bytes32 commitment) external onlyVerifier {
        _anchor(commitment);
    }

    /// Enforcement mode (spec listing 4): the contract itself rejects a quota breach.
    /// Trade-off: allocated and max units become public on-chain.
    function anchorQuotaSettlement(
        bytes32 commitment,
        string calldata governorate,
        string calldata agentThreadId,
        uint256 allocatedUnits,
        uint256 maxQuotaUnits
    ) external onlyVerifier {
        require(allocatedUnits <= maxQuotaUnits, "Quota breach rejected by smart contract");
        _anchor(commitment);
        QuotaDisclosure storage disclosure = quotaDisclosures[commitment];
        disclosure.governorate = governorate;
        disclosure.agentThreadId = agentThreadId;
        disclosure.allocatedUnits = allocatedUnits;
        disclosure.maxQuotaUnits = maxQuotaUnits;
        emit QuotaSettlementAnchored(commitment, allocatedUnits, maxQuotaUnits, block.timestamp);
    }

    function _anchor(bytes32 commitment) internal {
        require(commitment != bytes32(0), "Invalid commitment");
        require(settlements[commitment].timestamp == 0, "Commitment already anchored");

        settlements[commitment] = Settlement({
            commitment: commitment,
            timestamp: block.timestamp,
            verifier: msg.sender,
            paid: false,
            payoutRecipient: address(0),
            payoutAmountWei: 0
        });
        emit CommitmentAnchored(commitment, msg.sender, block.timestamp);
    }

    function releaseProducerPayout(
        bytes32 commitment,
        address payable producer,
        uint256 amountWei
    ) external onlyVerifier {
        Settlement storage settlement = settlements[commitment];
        require(settlement.timestamp != 0, "Commitment is not anchored");
        require(!settlement.paid, "Payout already released");
        require(producer != address(0), "Invalid producer address");
        require(amountWei > 0, "Payout amount must be positive");
        require(address(this).balance >= amountWei, "Insufficient demo ledger balance");

        settlement.paid = true;
        settlement.payoutRecipient = producer;
        settlement.payoutAmountWei = amountWei;
        (bool success, ) = producer.call{value: amountWei}("");
        require(success, "Producer payout failed");
        emit ProducerPaid(commitment, producer, amountWei, block.timestamp);
    }
}
