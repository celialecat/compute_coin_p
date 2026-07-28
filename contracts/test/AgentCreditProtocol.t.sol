// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Test} from "forge-std/Test.sol";

import {ComputeCoin} from "../src/ComputeCoin.sol";
import {AgentCreditProtocol} from "../src/AgentCreditProtocol.sol";

contract AgentCreditProtocolTest is Test {
    ComputeCoin cc;
    AgentCreditProtocol credit;
    address agent = address(0x111);
    address oracle = address(0x222);
    address outsider = address(0x333);

    function setUp() public {
        cc = new ComputeCoin();
        credit = new AgentCreditProtocol(cc, oracle);
        cc.setMinter(address(credit), true);
        cc.setMinter(address(this), true);

        vm.prank(agent);
        credit.registerAgent();
        vm.prank(oracle);
        credit.setCreditLimit(agent, 100 ether);
    }

    function testRegisterDepositWithdraw() public {
        cc.mint(agent, 50 ether);
        vm.prank(agent);
        cc.approve(address(credit), 50 ether);
        vm.prank(agent);
        credit.depositCollateral(50 ether);
        assertEq(credit.collateral(agent), 50 ether);

        vm.prank(agent);
        credit.withdrawCollateral(20 ether);
        assertEq(credit.collateral(agent), 30 ether);
        assertEq(cc.balanceOf(agent), 20 ether);
    }

    function testOnlyOracleSetsCreditLimit() public {
        vm.prank(outsider);
        vm.expectRevert(bytes("not oracle"));
        credit.setCreditLimit(agent, 1 ether);
    }

    function testBorrowWithinLimitAndRepay() public {
        vm.prank(agent);
        credit.borrow(40 ether);
        assertEq(cc.balanceOf(agent), 40 ether);
        assertEq(credit.debt(agent), 40 ether);
        assertEq(credit.totalDebt(), 40 ether);

        vm.prank(agent);
        credit.repay(15 ether);
        assertEq(credit.debt(agent), 25 ether);
        assertEq(credit.totalDebt(), 25 ether);
        assertEq(cc.balanceOf(agent), 25 ether);
    }

    function testBorrowOverLimitReverts() public {
        vm.prank(agent);
        vm.expectRevert(bytes("over limit"));
        credit.borrow(101 ether);
    }

    function testLiquidatableThresholdAndLiquidation() public {
        vm.prank(oracle);
        credit.setCreditLimit(agent, 50 ether);
        vm.prank(agent);
        credit.borrow(50 ether);

        vm.prank(oracle);
        credit.setCreditLimit(agent, 49 ether); // reduce limit to trigger liquidation

        assertTrue(credit.isLiquidatable(agent));

        cc.mint(agent, 30 ether);
        vm.prank(agent);
        cc.approve(address(credit), 30 ether);
        vm.prank(agent);
        credit.depositCollateral(30 ether);

        uint256 ownerBefore = cc.balanceOf(address(this));
        vm.prank(outsider);
        credit.liquidate(agent);

        assertTrue(credit.liquidated(agent));
        assertEq(credit.collateral(agent), 0);
        assertEq(credit.debt(agent), 0);
        assertEq(credit.creditLimit(agent), 0);
        assertEq(credit.totalLiquidations(), 1);
        assertEq(cc.balanceOf(address(this)), ownerBefore + 30 ether);
    }

    function testNonOracleCannotLiquidateHealthyAgent() public {
        cc.mint(agent, 10 ether);
        vm.prank(agent);
        cc.approve(address(credit), 10 ether);
        vm.prank(agent);
        credit.depositCollateral(10 ether);

        vm.prank(outsider);
        vm.expectRevert(bytes("not authorized"));
        credit.liquidate(agent);
    }

    function testOwnerCanArbitrarilyLiquidateHealthyAgent() public {
        cc.mint(agent, 10 ether);
        vm.prank(agent);
        cc.approve(address(credit), 10 ether);
        vm.prank(agent);
        credit.depositCollateral(10 ether);

        credit.liquidate(agent);
        assertTrue(credit.liquidated(agent));
        assertEq(cc.balanceOf(address(this)), 10 ether);
    }

    function testPauseBlocksBorrow() public {
        credit.pause();
        vm.prank(agent);
        vm.expectRevert();
        credit.borrow(1 ether);
    }

    function testFuzzBorrowAndRepay(uint256 borrowAmount, uint256 repayAmount) public {
        borrowAmount = bound(borrowAmount, 0, 100 ether);
        repayAmount = bound(repayAmount, 0, 100 ether);

        vm.prank(agent);
        credit.borrow(borrowAmount);
        assertEq(credit.debt(agent), borrowAmount);
        assertEq(credit.totalDebt(), borrowAmount);

        uint256 expectedRepay = repayAmount > borrowAmount ? borrowAmount : repayAmount;
        vm.prank(agent);
        credit.repay(repayAmount);
        assertEq(credit.debt(agent), borrowAmount - expectedRepay);
        assertEq(credit.totalDebt(), borrowAmount - expectedRepay);
    }
}
