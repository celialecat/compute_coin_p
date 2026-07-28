// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Test} from "forge-std/Test.sol";

import {ComputeCoin} from "../src/ComputeCoin.sol";
import {GPUComputeMarketplace} from "../src/GPUComputeMarketplace.sol";

contract GPUComputeMarketplaceTest is Test {
    ComputeCoin cc;
    GPUComputeMarketplace marketplace;
    address provider = address(0x100);
    address agent = address(0x200);
    address oracle = address(0x300);

    function setUp() public {
        cc = new ComputeCoin();
        marketplace = new GPUComputeMarketplace(cc);
        marketplace.setMarketRate(10 ether);
        marketplace.setOracle(oracle);
        cc.setMinter(address(marketplace), true);
    }

    function testListComputeRejectsAboveMarketRate() public {
        vm.prank(provider);
        vm.expectRevert(bytes("price exceeds market rate"));
        marketplace.listCompute("A100", 11 ether);
    }

    function testRentConfirmAndSubsidyAccounting() public {
        vm.prank(provider);
        uint256 listingId = marketplace.listCompute("A100", 7 ether);
        cc.mint(agent, 21 ether);
        vm.prank(agent);
        cc.approve(address(marketplace), 21 ether);

        vm.prank(agent);
        uint256 rentalId = marketplace.rentCompute(listingId, 3);

        assertEq(cc.balanceOf(address(marketplace)), 21 ether);

        vm.prank(provider);
        marketplace.confirmCompletion(rentalId);

        assertEq(cc.balanceOf(provider), 30 ether);
        assertEq(marketplace.providerEarnings(provider), 30 ether);
        assertEq(marketplace.totalSubsidyMinted(), 9 ether);
        assertEq(cc.totalMinted(), 30 ether);
        assertEq(cc.balanceOf(address(marketplace)), 0);
    }

    function testCancelRentalRefundsEscrow() public {
        vm.prank(provider);
        uint256 listingId = marketplace.listCompute("A100", 4 ether);
        cc.mint(agent, 8 ether);
        vm.prank(agent);
        cc.approve(address(marketplace), 8 ether);
        vm.prank(agent);
        uint256 rentalId = marketplace.rentCompute(listingId, 2);

        vm.prank(provider);
        marketplace.cancelRental(rentalId);

        assertEq(cc.balanceOf(agent), 8 ether);
        assertEq(cc.balanceOf(address(marketplace)), 0);
    }

    function testPauseBlocksRenting() public {
        vm.prank(provider);
        uint256 listingId = marketplace.listCompute("A100", 1 ether);
        marketplace.pause();
        cc.mint(agent, 1 ether);
        vm.prank(agent);
        cc.approve(address(marketplace), 1 ether);
        vm.prank(agent);
        vm.expectRevert();
        marketplace.rentCompute(listingId, 1);
    }

    function testOnlyOwnerOrOracleCanSetMarketRate() public {
        vm.prank(provider);
        vm.expectRevert(bytes("not authorized"));
        marketplace.setMarketRate(3 ether);

        vm.prank(oracle);
        marketplace.setMarketRate(3 ether);
        assertEq(marketplace.marketRatePerHourCC(), 3 ether);
    }

    function testProviderAlwaysGetsFairValue() public {
        for (uint256 i = 1; i <= 10; i++) {
            uint256 marketRate = (i + 10) * 1 ether;
            uint256 price = i * 1 ether;
            uint256 hoursCount = i + 1;

            marketplace.setMarketRate(marketRate);
            vm.prank(provider);
            uint256 listingId = marketplace.listCompute("A100", price);

            uint256 cost = price * hoursCount;
            uint256 providerBefore = cc.balanceOf(provider);
            uint256 earningsBefore = marketplace.providerEarnings(provider);
            cc.mint(agent, cost);
            vm.prank(agent);
            cc.approve(address(marketplace), cost);
            vm.prank(agent);
            uint256 rentalId = marketplace.rentCompute(listingId, hoursCount);

            vm.prank(provider);
            marketplace.confirmCompletion(rentalId);

            assertEq(cc.balanceOf(provider), providerBefore + marketRate * hoursCount);
            assertEq(marketplace.providerEarnings(provider), earningsBefore + marketRate * hoursCount);

            vm.prank(provider);
            marketplace.deactivateListing(listingId);
        }
    }

    function testFuzzProviderReceivesFairValue(uint256 marketRate, uint256 price, uint256 hoursCount) public {
        marketRate = bound(marketRate, 1 ether, 1000 ether);
        price = bound(price, 0, marketRate);
        hoursCount = bound(hoursCount, 1, 50);

        marketplace.setMarketRate(marketRate);
        vm.prank(provider);
        uint256 listingId = marketplace.listCompute("A100", price);

        uint256 cost = price * hoursCount;
        uint256 providerBefore = cc.balanceOf(provider);
        cc.mint(agent, cost);
        vm.prank(agent);
        cc.approve(address(marketplace), cost);
        vm.prank(agent);
        uint256 rentalId = marketplace.rentCompute(listingId, hoursCount);

        vm.prank(provider);
        marketplace.confirmCompletion(rentalId);

        assertEq(cc.balanceOf(provider), providerBefore + marketRate * hoursCount);
        assertEq(marketplace.providerEarnings(provider), marketRate * hoursCount);
    }
}
