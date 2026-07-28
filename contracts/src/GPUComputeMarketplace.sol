// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Ownable} from "@openzeppelin/contracts/access/Ownable.sol";
import {Pausable} from "@openzeppelin/contracts/utils/Pausable.sol";

import {ComputeCoin} from "./ComputeCoin.sol";

contract GPUComputeMarketplace is Ownable, Pausable {
    ComputeCoin public immutable cc;
    address public oracle;
    uint256 public marketRatePerHourCC;
    uint256 public totalSubsidyMinted;

    struct Listing {
        address provider;
        string hardwareType;
        uint256 pricePerHourCC;
        bool active;
    }

    struct Rental {
        uint256 listingId;
        address agent;
        uint256 hoursCount;
        uint256 escrow;
        uint256 subsidy;
        Status status;
    }

    enum Status {
        Active,
        Completed,
        Cancelled
    }

    Listing[] public listings;
    Rental[] public rentals;
    mapping(address => uint256) public providerEarnings;
    mapping(address => uint256) public providerStakes;

    event OracleUpdated(address indexed oracle);
    event MarketRateUpdated(uint256 marketRatePerHourCC);
    event Listed(uint256 indexed listingId, address indexed provider, string hardwareType, uint256 pricePerHourCC);
    event Deactivated(uint256 indexed listingId);
    event Rented(
        uint256 indexed rentalId, uint256 indexed listingId, address indexed agent, uint256 hoursCount, uint256 escrow
    );
    event Completed(uint256 indexed rentalId, address indexed provider, uint256 base, uint256 subsidy);
    event Cancelled(uint256 indexed rentalId, address indexed agent, uint256 escrow);
    event StakeDeposited(address indexed provider, uint256 amount);
    event StakeWithdrawn(address indexed provider, uint256 amount);
    event FraudFlagged(uint256 indexed rentalId, address indexed provider, uint256 penalty, uint256 refund);

    modifier onlyOwnerOrOracle() {
        require(msg.sender == owner() || msg.sender == oracle, "not authorized");
        _;
    }

    constructor(ComputeCoin cc_) Ownable(msg.sender) {
        cc = cc_;
        oracle = msg.sender;
    }

    function setOracle(address oracle_) external onlyOwner {
        oracle = oracle_;
        emit OracleUpdated(oracle_);
    }

    function setMarketRate(uint256 marketRatePerHourCC_) external onlyOwnerOrOracle {
        marketRatePerHourCC = marketRatePerHourCC_;
        emit MarketRateUpdated(marketRatePerHourCC_);
    }

    function pause() external onlyOwner {
        _pause();
    }

    function unpause() external onlyOwner {
        _unpause();
    }

    function depositStake(uint256 amount) external {
        require(cc.transferFrom(msg.sender, address(this), amount), "transfer failed");
        providerStakes[msg.sender] += amount;
        emit StakeDeposited(msg.sender, amount);
    }

    function withdrawStake(uint256 amount) external {
        require(providerStakes[msg.sender] >= amount, "insufficient stake");
        providerStakes[msg.sender] -= amount;
        require(cc.transfer(msg.sender, amount), "transfer failed");
        emit StakeWithdrawn(msg.sender, amount);
    }

    function listCompute(string memory hardwareType, uint256 pricePerHourCC)
        external
        whenNotPaused
        returns (uint256 id)
    {
        require(pricePerHourCC <= marketRatePerHourCC, "price exceeds market rate");
        id = listings.length;
        listings.push(
            Listing({provider: msg.sender, hardwareType: hardwareType, pricePerHourCC: pricePerHourCC, active: true})
        );
        emit Listed(id, msg.sender, hardwareType, pricePerHourCC);
    }

    function deactivateListing(uint256 id) external {
        Listing storage listing = listings[id];
        require(msg.sender == listing.provider, "not provider");
        require(listing.active, "inactive");
        listing.active = false;
        emit Deactivated(id);
    }

    function rentCompute(uint256 listingId, uint256 hoursCount) external whenNotPaused returns (uint256 rentalId) {
        require(hoursCount > 0 && hoursCount <= 1_000_000, "invalid hours");
        Listing storage listing = listings[listingId];
        require(listing.active, "inactive");
        uint256 cost = listing.pricePerHourCC * hoursCount;
        require(cc.transferFrom(msg.sender, address(this), cost), "transfer failed");

        rentalId = rentals.length;
        rentals.push(
            Rental({
                listingId: listingId,
                agent: msg.sender,
                hoursCount: hoursCount,
                escrow: cost,
                subsidy: 0,
                status: Status.Active
            })
        );

        emit Rented(rentalId, listingId, msg.sender, hoursCount, cost);
    }

    function confirmCompletion(uint256 rentalId) external whenNotPaused {
        Rental storage rental = rentals[rentalId];
        require(rental.status == Status.Active, "not active");
        Listing storage listing = listings[rental.listingId];
        require(msg.sender == rental.agent || msg.sender == listing.provider || msg.sender == owner(), "not authorized");

        rental.status = Status.Completed;
        uint256 base = rental.escrow;
        uint256 subsidy = 0;
        if (marketRatePerHourCC > listing.pricePerHourCC) {
            subsidy = (marketRatePerHourCC - listing.pricePerHourCC) * rental.hoursCount;
            cc.mint(listing.provider, subsidy);
            totalSubsidyMinted += subsidy;
        }

        providerEarnings[listing.provider] += base + subsidy;
        require(cc.transfer(listing.provider, base), "transfer failed");
        rental.subsidy = subsidy;

        emit Completed(rentalId, listing.provider, base, subsidy);
    }

    function cancelRental(uint256 rentalId) external {
        Rental storage rental = rentals[rentalId];
        require(rental.status == Status.Active, "not active");
        Listing storage listing = listings[rental.listingId];
        require(msg.sender == rental.agent || msg.sender == listing.provider || msg.sender == owner(), "not authorized");

        rental.status = Status.Cancelled;
        require(cc.transfer(rental.agent, rental.escrow), "transfer failed");
        emit Cancelled(rentalId, rental.agent, rental.escrow);
    }

    function flagFraud(uint256 rentalId) external onlyOwnerOrOracle {
        Rental storage rental = rentals[rentalId];
        Listing storage listing = listings[rental.listingId];
        
        uint256 penaltyAmount = rental.escrow;
        uint256 availableStake = providerStakes[listing.provider];
        uint256 penalty = penaltyAmount > availableStake ? availableStake : penaltyAmount;
        
        providerStakes[listing.provider] -= penalty;
        
        uint256 refund = 0;
        uint256 burnAmount = 0;

        if (rental.status == Status.Active) {
            rental.status = Status.Cancelled;
            // The escrow is still in the contract, return it to the agent
            require(cc.transfer(rental.agent, rental.escrow), "transfer failed");
            // The penalty is fully burned
            burnAmount = penalty;
            if (burnAmount > 0) {
                cc.burn(address(this), burnAmount);
            }
            refund = rental.escrow;
        } else if (rental.status == Status.Completed) {
            // The provider already received the escrow, so we use the penalty to refund the agent
            refund = penalty;
            if (refund > 0) {
                require(cc.transfer(rental.agent, refund), "transfer failed");
            }
        }
        
        emit FraudFlagged(rentalId, listing.provider, penalty, refund);
    }
}
