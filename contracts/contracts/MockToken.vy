# pragma version ^0.4.0
"""
MockToken.vy — Minimal ERC-20 token used for Anvil/Sepolia GuardedPool testing
and rug pull simulation (RugBench, Group 5 - IS355).
"""

event Transfer:
    sender: indexed(address)
    receiver: indexed(address)
    value: uint256

event Approval:
    owner: indexed(address)
    spender: indexed(address)
    value: uint256

name: public(String[64])
symbol: public(String[16])
decimals: public(uint8)
totalSupply: public(uint256)
owner: public(address)

balanceOf: public(HashMap[address, uint256])
allowance: public(HashMap[address, HashMap[address, uint256]])


@deploy
def __init__(_name: String[64], _symbol: String[16], _initial_supply: uint256):
    self.name = _name
    self.symbol = _symbol
    self.decimals = 18
    self.owner = msg.sender
    self.totalSupply = _initial_supply
    self.balanceOf[msg.sender] = _initial_supply
    log Transfer(sender=empty(address), receiver=msg.sender, value=_initial_supply)


@external
def transfer(_to: address, _value: uint256) -> bool:
    assert _to != empty(address), "zero address"
    assert self.balanceOf[msg.sender] >= _value, "insufficient balance"
    self.balanceOf[msg.sender] -= _value
    self.balanceOf[_to] += _value
    log Transfer(sender=msg.sender, receiver=_to, value=_value)
    return True


@external
def approve(_spender: address, _value: uint256) -> bool:
    assert _spender != empty(address), "zero spender"
    self.allowance[msg.sender][_spender] = _value
    log Approval(owner=msg.sender, spender=_spender, value=_value)
    return True


@external
def transferFrom(_from: address, _to: address, _value: uint256) -> bool:
    assert _to != empty(address), "zero address"
    assert self.balanceOf[_from] >= _value, "insufficient balance"
    assert self.allowance[_from][msg.sender] >= _value, "insufficient allowance"
    self.balanceOf[_from] -= _value
    self.allowance[_from][msg.sender] -= _value
    self.balanceOf[_to] += _value
    log Transfer(sender=_from, receiver=_to, value=_value)
    return True


@external
def mint(_to: address, _value: uint256):
    assert msg.sender == self.owner, "not owner"
    assert _to != empty(address), "zero address"
    self.totalSupply += _value
    self.balanceOf[_to] += _value
    log Transfer(sender=empty(address), receiver=_to, value=_value)
