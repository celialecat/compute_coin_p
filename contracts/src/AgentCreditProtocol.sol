// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Ownable} from "@openzeppelin/contracts/access/Ownable.sol";
import {Pausable} from "@openzeppelin/contracts/utils/Pausable.sol";

import {ComputeCoin} from "./ComputeCoin.sol";

contract AgentCreditProtocol is Ownable, Pausable {
    ComputeCoin public immutable cc;
    address public oracle;

    mapping(address => uint256) public collateral;
    mapping(address => uint256) public debt;
    mapping(address => uint256) public creditLimit;
    mapping(address => bool) public registered;
    mapping(address => bool) public liquidated;

    uint256 public totalAgents;
    uint256 public totalLiquidations;
    uint256 public totalDebt;

    event OracleUpdated(address indexed oracle);
    event Registered(address indexed agent);
    event CollateralDeposited(address indexed agent, uint256 amount);
    event CollateralWithdrawn(address indexed agent, uint256 amount);
    event CreditLimitUpdated(address indexed agent, uint256 limit);
    event Borrowed(address indexed agent, uint256 amount);
    event Repaid(address indexed agent, uint256 amount);
    event Liquidated(address indexed agent, uint256 seizedCollateral, uint256 forgivenDebt);

    modifier onlyOracle() {
        require(msg.sender == oracle, "not oracle");
        _;
    }

    constructor(ComputeCoin cc_, address oracle_) Ownable(msg.sender) {
        cc = cc_;
        oracle = oracle_;
    }

    function setOracle(address oracle_) external onlyOwner {
        oracle = oracle_;
        emit OracleUpdated(oracle_);
    }

    function pause() external onlyOwner {
        _pause();
    }

    function unpause() external onlyOwner {
        _unpause();
    }

    function registerAgent() external {
        require(!registered[msg.sender], "already registered");
        registered[msg.sender] = true;
        totalAgents += 1;
        emit Registered(msg.sender);
    }

    function depositCollateral(uint256 amount) external {
        require(registered[msg.sender], "not registered");
        require(!liquidated[msg.sender], "liquidated");
        require(cc.transferFrom(msg.sender, address(this), amount), "transfer failed");
        collateral[msg.sender] += amount;
        emit CollateralDeposited(msg.sender, amount);
    }

    function withdrawCollateral(uint256 amount) external {
        require(registered[msg.sender], "not registered");
        require(!liquidated[msg.sender], "liquidated");
        require(debt[msg.sender] == 0, "outstanding debt");
        require(collateral[msg.sender] >= amount, "insufficient collateral");
        collateral[msg.sender] -= amount;
        require(cc.transfer(msg.sender, amount), "transfer failed");
        emit CollateralWithdrawn(msg.sender, amount);
    }

    function setCreditLimit(address agent, uint256 limit) external onlyOracle {
        require(registered[agent], "not registered");
        creditLimit[agent] = limit;
        emit CreditLimitUpdated(agent, limit);
    }

    function borrow(uint256 amount) external whenNotPaused {
        require(registered[msg.sender], "not registered");
        require(!liquidated[msg.sender], "liquidated");
        require(debt[msg.sender] + amount <= creditLimit[msg.sender], "over limit");
        debt[msg.sender] += amount;
        totalDebt += amount;
        cc.mint(msg.sender, amount);
        emit Borrowed(msg.sender, amount);
    }

    function repay(uint256 amount) external whenNotPaused {
        require(registered[msg.sender], "not registered");
        require(!liquidated[msg.sender], "liquidated");
        uint256 repayment = amount > debt[msg.sender] ? debt[msg.sender] : amount;
        debt[msg.sender] -= repayment;
        totalDebt -= repayment;
        cc.burn(msg.sender, repayment);
        emit Repaid(msg.sender, repayment);
    }

    function isLiquidatable(address agent) public view returns (bool) {
        return registered[agent] && !liquidated[agent] && debt[agent] > 0 && debt[agent] > creditLimit[agent];
    }

    function liquidate(address agent) external whenNotPaused {
        require(registered[agent], "not registered");
        require(!liquidated[agent], "liquidated");
        require(msg.sender == oracle || msg.sender == owner() || isLiquidatable(agent), "not authorized");

        uint256 seizedCollateral = collateral[agent];
        uint256 forgivenDebt = debt[agent];

        collateral[agent] = 0;
        debt[agent] = 0;
        creditLimit[agent] = 0;
        liquidated[agent] = true;
        totalLiquidations += 1;

        if (forgivenDebt > 0) {
            totalDebt -= forgivenDebt;
        }

        if (seizedCollateral > 0) {
            require(cc.transfer(owner(), seizedCollateral), "transfer failed");
        }

        emit Liquidated(agent, seizedCollateral, forgivenDebt);
    }
}
