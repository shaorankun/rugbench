# pragma version ^0.4.0
"""
GuardedPool.vy — Constant-product (x * y = k) AMM pool guarded by RugRiskRegistry
(RugBench, Group 5 - IS355).

Before every swap or add_liquidity, queries registry.is_high_risk(token_a) and
registry.is_high_risk(token_b). Reverts with "high-risk token" unless caller
explicitly passes accept_risk=True, in which case a RiskWarning event is emitted.
"""

interface IERC20:
    def transfer(_to: address, _value: uint256) -> bool: nonpayable
    def transferFrom(_from: address, _to: address, _value: uint256) -> bool: nonpayable

interface IRugRiskRegistry:
    def is_high_risk(_token: address) -> bool: view
    def records(_token: address) -> (uint16, bool, bytes32, bytes32, uint256, address): view

event LiquidityAdded:
    provider: indexed(address)
    amount_a: uint256
    amount_b: uint256
    shares: uint256

event LiquidityRemoved:
    provider: indexed(address)
    amount_a: uint256
    amount_b: uint256
    shares: uint256

event Swap:
    trader: indexed(address)
    token_in: indexed(address)
    amount_in: uint256
    amount_out: uint256

event RiskWarning:
    user: indexed(address)
    token: indexed(address)
    score: uint16

registry: public(immutable(IRugRiskRegistry))
token_a: public(immutable(address))
token_b: public(immutable(address))

reserve_a: public(uint256)
reserve_b: public(uint256)
total_shares: public(uint256)
shares: public(HashMap[address, uint256])


@deploy
def __init__(_registry: address, _token_a: address, _token_b: address):
    assert _registry != empty(address), "zero registry"
    assert _token_a != empty(address) and _token_b != empty(address), "zero token"
    assert _token_a != _token_b, "identical tokens"
    registry = IRugRiskRegistry(_registry)
    token_a = _token_a
    token_b = _token_b


@internal
def _check_risk(_token: address, _accept_risk: bool):
    if staticcall registry.is_high_risk(_token):
        assert _accept_risk, "high-risk token"
        rec_score: uint16 = 0
        rec_flagged: bool = False
        rec_fh: bytes32 = empty(bytes32)
        rec_mid: bytes32 = empty(bytes32)
        rec_ts: uint256 = 0
        rec_rep: address = empty(address)
        rec_score, rec_flagged, rec_fh, rec_mid, rec_ts, rec_rep = staticcall registry.records(_token)
        log RiskWarning(user=msg.sender, token=_token, score=rec_score)


@external
@nonreentrant
def add_liquidity(_amount_a: uint256, _amount_b: uint256, _accept_risk: bool) -> uint256:
    assert _amount_a > 0 and _amount_b > 0, "zero amount"
    self._check_risk(token_a, _accept_risk)
    self._check_risk(token_b, _accept_risk)

    assert extcall IERC20(token_a).transferFrom(msg.sender, self, _amount_a), "transfer_a failed"
    assert extcall IERC20(token_b).transferFrom(msg.sender, self, _amount_b), "transfer_b failed"

    minted: uint256 = 0
    if self.total_shares == 0:
        minted = isqrt(_amount_a * _amount_b)
    else:
        share_a: uint256 = (_amount_a * self.total_shares) // self.reserve_a
        share_b: uint256 = (_amount_b * self.total_shares) // self.reserve_b
        minted = min(share_a, share_b)

    assert minted > 0, "zero shares"
    self.shares[msg.sender] += minted
    self.total_shares += minted
    self.reserve_a += _amount_a
    self.reserve_b += _amount_b

    log LiquidityAdded(provider=msg.sender, amount_a=_amount_a, amount_b=_amount_b, shares=minted)
    return minted


@external
@nonreentrant
def remove_liquidity(_shares: uint256) -> (uint256, uint256):
    assert _shares > 0, "zero shares"
    assert self.shares[msg.sender] >= _shares, "insufficient shares"
    assert self.total_shares > 0, "empty pool"

    amount_a: uint256 = (_shares * self.reserve_a) // self.total_shares
    amount_b: uint256 = (_shares * self.reserve_b) // self.total_shares
    assert amount_a > 0 and amount_b > 0, "zero output"

    self.shares[msg.sender] -= _shares
    self.total_shares -= _shares
    self.reserve_a -= amount_a
    self.reserve_b -= amount_b

    assert extcall IERC20(token_a).transfer(msg.sender, amount_a), "transfer_a failed"
    assert extcall IERC20(token_b).transfer(msg.sender, amount_b), "transfer_b failed"

    log LiquidityRemoved(provider=msg.sender, amount_a=amount_a, amount_b=amount_b, shares=_shares)
    return amount_a, amount_b


@external
@nonreentrant
def swap(_token_in: address, _amount_in: uint256, _min_out: uint256, _accept_risk: bool) -> uint256:
    assert _token_in == token_a or _token_in == token_b, "invalid token"
    assert _amount_in > 0, "zero amount"

    is_a: bool = _token_in == token_a
    token_out: address = token_b if is_a else token_a
    res_in: uint256 = self.reserve_a if is_a else self.reserve_b
    res_out: uint256 = self.reserve_b if is_a else self.reserve_a
    assert res_in > 0 and res_out > 0, "empty pool"

    # Guard the token the user is interacting with (especially token_out being purchased)
    self._check_risk(token_out, _accept_risk)
    self._check_risk(_token_in, _accept_risk)

    # Constant-product formula with 0.3% fee (997 / 1000)
    amount_in_with_fee: uint256 = _amount_in * 997
    amount_out: uint256 = (amount_in_with_fee * res_out) // (res_in * 1000 + amount_in_with_fee)
    assert amount_out >= _min_out and amount_out > 0, "slippage exceeded"
    assert amount_out < res_out, "insufficient liquidity"

    assert extcall IERC20(_token_in).transferFrom(msg.sender, self, _amount_in), "transfer_in failed"
    assert extcall IERC20(token_out).transfer(msg.sender, amount_out), "transfer_out failed"

    if is_a:
        self.reserve_a += _amount_in
        self.reserve_b -= amount_out
    else:
        self.reserve_b += _amount_in
        self.reserve_a -= amount_out

    log Swap(trader=msg.sender, token_in=_token_in, amount_in=_amount_in, amount_out=amount_out)
    return amount_out
