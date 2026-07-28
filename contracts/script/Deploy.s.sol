// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Script} from "forge-std/Script.sol";
import {console2} from "forge-std/console2.sol";
import {ComputeCoin} from "../src/ComputeCoin.sol";
import {GPUComputeMarketplace} from "../src/GPUComputeMarketplace.sol";
import {AgentCreditProtocol} from "../src/AgentCreditProtocol.sol";

contract DeployScript is Script {
    function run() external returns (ComputeCoin cc, GPUComputeMarketplace marketplace, AgentCreditProtocol credit) {
        uint256 deployerKey =
            vm.envOr("PRIVATE_KEY", uint256(0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80));
        address deployer = vm.addr(deployerKey);
        address oracle = vm.envOr("ORACLE_ADDRESS", deployer);
        uint256 marketRate = vm.envOr("MARKET_RATE_PER_HOUR_CC", uint256(1e18));
        string memory rpcUrl = vm.envOr("RPC_URL", string("http://localhost:8545"));
        address oracleForCredit = vm.envOr("CREDIT_ORACLE_ADDRESS", oracle);

        vm.startBroadcast(deployerKey);
        cc = new ComputeCoin();
        marketplace = new GPUComputeMarketplace(cc);
        credit = new AgentCreditProtocol(cc, oracleForCredit);

        cc.setMinter(address(marketplace), true);
        cc.setMinter(address(credit), true);

        marketplace.setOracle(oracle);
        marketplace.setMarketRate(marketRate);
        credit.setOracle(oracleForCredit);
        vm.stopBroadcast();

        vm.createDir("deployments", true);
        string memory json = string.concat(
            "{",
            '"computeCoin":"',
            vm.toString(address(cc)),
            '",',
            '"marketplace":"',
            vm.toString(address(marketplace)),
            '",',
            '"credit":"',
            vm.toString(address(credit)),
            '",',
            '"oracle":"',
            vm.toString(oracleForCredit),
            '",',
            '"marketplaceOracle":"',
            vm.toString(oracle),
            '",',
            '"marketRatePerHourCC":',
            vm.toString(marketRate),
            ",",
            '"rpcUrl":"',
            rpcUrl,
            '"',
            "}"
        );
        vm.writeJson(json, "deployments/local.json");

        console2.log("ComputeCoin", address(cc));
        console2.log("Marketplace", address(marketplace));
        console2.log("CreditProtocol", address(credit));
    }
}
