// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Test} from "forge-std/Test.sol";

import {ComputeCoin} from "../src/ComputeCoin.sol";

contract ComputeCoinTest is Test {
    ComputeCoin cc;
    address alice = address(0x1);
    address bob = address(0x2);

    function setUp() public {
        cc = new ComputeCoin();
    }

    function testOwnerCanSetMinterAndMintBurn() public {
        cc.setMinter(alice, true);
        vm.prank(alice);
        cc.mint(bob, 100 ether);
        assertEq(cc.balanceOf(bob), 100 ether);
        assertEq(cc.totalMinted(), 100 ether);

        vm.prank(alice);
        cc.burn(bob, 25 ether);
        assertEq(cc.balanceOf(bob), 75 ether);
        assertEq(cc.totalBurned(), 25 ether);
    }

    function testNonMinterReverts() public {
        vm.expectRevert(bytes("not authorized"));
        vm.prank(alice);
        cc.mint(alice, 1 ether);

        vm.expectRevert(bytes("not authorized"));
        vm.prank(alice);
        cc.burn(alice, 1 ether);
    }

    function testOwnerCanMintBurnWithoutRole() public {
        cc.mint(alice, 10 ether);
        assertEq(cc.balanceOf(alice), 10 ether);
        cc.burn(alice, 4 ether);
        assertEq(cc.balanceOf(alice), 6 ether);
    }

    function testOnlyOwnerCanSetMinter() public {
        vm.prank(alice);
        vm.expectRevert();
        cc.setMinter(bob, true);
    }

    function testP2PTransferWorks() public {
        cc.mint(alice, 5 ether);
        vm.prank(alice);
        assertTrue(cc.transfer(bob, 2 ether));
        assertEq(cc.balanceOf(alice), 3 ether);
        assertEq(cc.balanceOf(bob), 2 ether);
    }
}
