# pragma version ^0.4.0
"""
RugRiskRegistry.vy — On-chain registry of ML-computed rug pull risk scores
(RugBench, Group 5 - IS355).

Stores per-token risk score (0-10,000 bps), high-risk flag, SHA-256 hash of
canonical feature row, registered model ID, update timestamp, and reporter.
Includes configurable score TTL (time-to-live) per Week 3 lecturer feedback.
"""

struct RiskRecord:
    score: uint16          # Probability * 10,000 (0 .. 10,000)
    flagged: bool          # True if score >= threshold at submission time
    feature_hash: bytes32  # SHA-256 of canonical JSON feature vector
    model_id: bytes32      # SHA-256 of registered model artifact
    updated_at: uint256    # block.timestamp of last update
    reporter: address      # Authorised reporter that submitted this score

struct ScoreInput:
    token: address
    score: uint16
    feature_hash: bytes32
    model_id: bytes32

event ReporterUpdated:
    reporter: indexed(address)
    allowed: bool

event ModelRegistered:
    model_id: indexed(bytes32)
    metadata_hash: bytes32

event ModelDeregistered:
    model_id: indexed(bytes32)

event OwnershipTransferred:
    old_owner: indexed(address)
    new_owner: indexed(address)

event ThresholdChanged:
    old_threshold: uint16
    new_threshold: uint16

event ScoreTTLChanged:
    old_ttl: uint256
    new_ttl: uint256

event RiskScored:
    token: indexed(address)
    score: uint16
    flagged: bool
    feature_hash: bytes32
    model_id: indexed(bytes32)
    reporter: indexed(address)

MAX_SCORE: public(constant(uint16)) = 10000
MAX_BATCH: public(constant(uint256)) = 50

owner: public(address)
threshold: public(uint16)
score_ttl: public(uint256)
reporters: public(HashMap[address, bool])
models: public(HashMap[bytes32, bool])
model_metadata: public(HashMap[bytes32, bytes32])
records: public(HashMap[address, RiskRecord])


@deploy
def __init__(_threshold: uint16, _score_ttl: uint256):
    assert _threshold <= MAX_SCORE, "threshold > 10000"
    self.owner = msg.sender
    self.threshold = _threshold
    self.score_ttl = _score_ttl


@external
def add_reporter(_reporter: address):
    assert msg.sender == self.owner, "not owner"
    assert _reporter != empty(address), "zero address"
    assert not self.reporters[_reporter], "already reporter"
    self.reporters[_reporter] = True
    log ReporterUpdated(reporter=_reporter, allowed=True)


@external
def remove_reporter(_reporter: address):
    assert msg.sender == self.owner, "not owner"
    assert self.reporters[_reporter], "not a reporter"
    self.reporters[_reporter] = False
    log ReporterUpdated(reporter=_reporter, allowed=False)


@external
def register_model(_model_id: bytes32, _metadata_hash: bytes32):
    assert msg.sender == self.owner, "not owner"
    assert _model_id != empty(bytes32), "empty model_id"
    assert _metadata_hash != empty(bytes32), "empty metadata_hash"
    assert not self.models[_model_id], "model already registered"
    self.models[_model_id] = True
    self.model_metadata[_model_id] = _metadata_hash
    log ModelRegistered(model_id=_model_id, metadata_hash=_metadata_hash)

@external
def deregister_model(_model_id: bytes32):
    assert msg.sender == self.owner, "not owner"
    assert self.models[_model_id], "model not registered"
    self.models[_model_id] = False
    log ModelDeregistered(model_id=_model_id)


@external
def transfer_ownership(_new_owner: address):
    assert msg.sender == self.owner, "not owner"
    assert _new_owner != empty(address), "zero address"
    old: address = self.owner
    self.owner = _new_owner
    log OwnershipTransferred(old_owner=old, new_owner=_new_owner)

@external
def set_threshold(_new_threshold: uint16):
    assert msg.sender == self.owner, "not owner"
    assert _new_threshold <= MAX_SCORE, "threshold > 10000"
    old: uint16 = self.threshold
    self.threshold = _new_threshold
    log ThresholdChanged(old_threshold=old, new_threshold=_new_threshold)


@external
def set_score_ttl(_new_ttl: uint256):
    assert msg.sender == self.owner, "not owner"
    old: uint256 = self.score_ttl
    self.score_ttl = _new_ttl
    log ScoreTTLChanged(old_ttl=old, new_ttl=_new_ttl)


@internal
def _store_score(
    _token: address,
    _score: uint16,
    _feature_hash: bytes32,
    _model_id: bytes32,
):
    assert _token != empty(address), "zero token"
    assert _score <= MAX_SCORE, "score > 10000"
    assert _feature_hash != empty(bytes32), "empty feature_hash"
    assert self.models[_model_id], "unregistered model"

    is_flagged: bool = _score >= self.threshold
    self.records[_token] = RiskRecord(
        score=_score,
        flagged=is_flagged,
        feature_hash=_feature_hash,
        model_id=_model_id,
        updated_at=block.timestamp,
        reporter=msg.sender,
    )
    log RiskScored(
        token=_token,
        score=_score,
        flagged=is_flagged,
        feature_hash=_feature_hash,
        model_id=_model_id,
        reporter=msg.sender,
    )


@external
def submit_score(
    _token: address,
    _score: uint16,
    _feature_hash: bytes32,
    _model_id: bytes32,
):
    assert self.reporters[msg.sender], "not reporter"
    self._store_score(_token, _score, _feature_hash, _model_id)


@external
def submit_batch(_items: DynArray[ScoreInput, 50]):
    assert self.reporters[msg.sender], "not reporter"
    assert len(_items) > 0, "empty batch"
    for item: ScoreInput in _items:
        self._store_score(item.token, item.score, item.feature_hash, item.model_id)


@external
@view
def get_record(_token: address) -> RiskRecord:
    return self.records[_token]


@external
@view
def is_score_fresh(_token: address) -> bool:
    rec: RiskRecord = self.records[_token]
    if rec.updated_at == 0:
        return False
    if self.score_ttl == 0:
        return True
    return block.timestamp <= rec.updated_at + self.score_ttl


@external
@view
def is_high_risk(_token: address) -> bool:
    rec: RiskRecord = self.records[_token]
    if rec.updated_at == 0:
        return False
    if self.score_ttl > 0 and block.timestamp > rec.updated_at + self.score_ttl:
        return False
    return rec.score >= self.threshold
