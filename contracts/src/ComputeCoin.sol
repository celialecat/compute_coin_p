// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {ERC20} from "@openzeppelin/contracts/token/ERC20/ERC20.sol";
import {Ownable} from "@openzeppelin/contracts/access/Ownable.sol";

contract ComputeCoin is ERC20, Ownable {
    mapping(address => bool) public isMinter;
    uint256 public totalMinted;
    uint256 public totalBurned;

    event MinterUpdated(address indexed minter, bool allowed);

    constructor() ERC20("ComputeCoin", "CC") Ownable(msg.sender) {}

    modifier onlyMinter() {
        require(isMinter[msg.sender] || msg.sender == owner(), "not authorized");
        _;
    }

    function setMinter(address minter, bool allowed) external onlyOwner {
        isMinter[minter] = allowed;
        emit MinterUpdated(minter, allowed);
    }

    function mint(address to, uint256 amount) external onlyMinter {
        _mint(to, amount);
        totalMinted += amount;
    }

    function burn(address from, uint256 amount) external onlyMinter {
        _burn(from, amount);
        totalBurned += amount;
    }
}
