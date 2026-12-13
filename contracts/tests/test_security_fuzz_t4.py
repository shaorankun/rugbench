import hashlib
import boa
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from conftest import CONTRACTS_DIR, DEFAULT_TTL


# --- T4-01: Access Control (Phân quyền chặt chẽ) ---
def test_t4_01_access_control(accounts, registry, model_hashes):
    owner = accounts["owner"]
    reporter = accounts["reporter"]
    attacker = accounts["attacker"]
    tok = boa.env.generate_address("tok_acl")
    fh, mid = model_hashes["feature_hash"], model_hashes["model_id"]

    # 1. Attacker không được gọi bất kỳ hàm admin hay reporter nào
    with boa.env.prank(attacker):
        with boa.reverts("not owner"):
            registry.add_reporter(attacker)
        with boa.reverts("not owner"):
            registry.remove_reporter(reporter)
        with boa.reverts("not owner"):
            registry.register_model(hashlib.sha256(b"evil").digest(), fh)
        with boa.reverts("not owner"):
            registry.set_threshold(0)
        with boa.reverts("not owner"):
            registry.set_score_ttl(0)
        with boa.reverts("not reporter"):
            registry.submit_score(tok, 9000, fh, mid)
        with boa.reverts("not reporter"):
            registry.submit_batch([(tok, 9000, fh, mid)])

    # 2. Tách biệt vai trò: chính owner (nếu chưa tự add làm reporter) cũng không được submit_score
    with boa.env.prank(owner):
        with boa.reverts("not reporter"):
            registry.submit_score(tok, 9000, fh, mid)


# --- T4-02a: Fuzzing 200 đầu vào ngẫu nhiên cho RugRiskRegistry ---
@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    score=st.integers(min_value=0, max_value=65535),
    threshold=st.integers(min_value=0, max_value=10000),
)
def test_t4_02a_fuzz_registry_scores(accounts, registry, model_hashes, score, threshold):
    owner, rep = accounts["owner"], accounts["reporter"]
    tok = boa.env.generate_address("tok_fuzz")
    fh, mid = model_hashes["feature_hash"], model_hashes["model_id"]

    with boa.env.anchor():
        with boa.env.prank(owner):
            registry.set_threshold(threshold)

        with boa.env.prank(rep):
            if score > 10000:
                with boa.reverts("score > 10000"):
                    registry.submit_score(tok, score, fh, mid)
            else:
                registry.submit_score(tok, score, fh, mid)
                saved_score, flagged, _, _, _, _ = registry.get_record(tok)
                assert saved_score == score
                assert flagged == (score >= threshold)
                assert registry.is_high_risk(tok) == (score >= threshold)


# --- T4-02b: Fuzzing 200 lệnh swap ngẫu nhiên kiểm chứng bất biến k = x * y ---
@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(amount_in=st.integers(min_value=10**12, max_value=10**19))
def test_t4_02b_fuzz_pool_amm_invariant(accounts, tokens_and_pool, amount_in):
    creator, victim = accounts["creator"], accounts["victim"]
    scam, weth, pool = tokens_and_pool["scam"], tokens_and_pool["weth"], tokens_and_pool["pool"]

    with boa.env.anchor():
        with boa.env.prank(creator):
            scam.approve(pool.address, 10**23)
            weth.approve(pool.address, 10**23)
            pool.add_liquidity(10**21, 10**20, False)

        k_before = pool.reserve_a() * pool.reserve_b()

        with boa.env.prank(victim):
            weth.approve(pool.address, amount_in)
            out = pool.swap(weth.address, amount_in, 1, False)
            assert out > 0

        k_after = pool.reserve_a() * pool.reserve_b()
        # Phí 0.3% ở lại trong bể nên k_sau luôn phải >= k_trước (không thể rút ruột pool)
        assert k_after >= k_before


# --- T4-03: Tính nguyên tử của submit_batch (lỗi 1 phần tử -> hủy sạch cả lô) ---
def test_t4_03_batch_atomicity(accounts, registry, model_hashes):
    rep = accounts["reporter"]
    mid = model_hashes["model_id"]

    # Trường hợp 1: 9 token đầu hợp lệ, token thứ 10 có score = 10001
    good_tokens = [boa.env.generate_address(f"atom_s_{i}") for i in range(9)]
    bad_tok = boa.env.generate_address("atom_bad_score")
    items_bad_score = [
        (t, 8000, hashlib.sha256(f"a_{i}".encode()).digest(), mid)
        for i, t in enumerate(good_tokens)
    ] + [(bad_tok, 10001, hashlib.sha256(b"bad").digest(), mid)]

    with boa.env.prank(rep):
        with boa.reverts("score > 10000"):
            registry.submit_batch(items_bad_score)

    # Xác nhận KHÔNG có bất kỳ token nào trong 9 token đầu bị lọt vào Storage
    for t in good_tokens:
        assert registry.is_score_fresh(t) is False
        assert registry.get_record(t)[4] == 0  # updated_at == 0

    # Trường hợp 2: token cuối dùng model_id chưa đăng ký
    fake_mid = hashlib.sha256(b"unregistered_model").digest()
    items_bad_model = [
        (t, 8000, hashlib.sha256(f"b_{i}".encode()).digest(), mid)
        for i, t in enumerate(good_tokens)
    ] + [(bad_tok, 8000, hashlib.sha256(b"bad2").digest(), fake_mid)]

    with boa.env.prank(rep):
        with boa.reverts("unregistered model"):
            registry.submit_batch(items_bad_model)

    for t in good_tokens:
        assert registry.is_score_fresh(t) is False


# --- T4-04: Chống tấn công Reentrancy trên GuardedPool ---
EVIL_TOKEN_VY = """
# pragma version ^0.4.0

interface IPool:
    def swap(_token_in: address, _amount_in: uint256, _min_out: uint256, _accept_risk: bool) -> uint256: nonpayable

target_pool: public(address)
armed: public(bool)

@external
def arm(_pool: address):
    self.target_pool = _pool
    self.armed = True

@external
def transferFrom(_from: address, _to: address, _value: uint256) -> bool:
    if self.armed:
        self.armed = False
        # Cố tình gọi tái nhập vào swap() trước khi pool kịp cập nhật reserve!
        extcall IPool(self.target_pool).swap(self, _value, 1, True)
    return True

@external
def transfer(_to: address, _value: uint256) -> bool:
    return True
"""


def test_t4_04_reentrancy_blocked(accounts, registry):
    creator, attacker = accounts["creator"], accounts["attacker"]

    with boa.env.prank(creator):
        evil_token = boa.loads(EVIL_TOKEN_VY)
        weth = boa.load(str(CONTRACTS_DIR / "MockToken.vy"), "Mock WETH", "mWETH", 10**24)
        pool = boa.load(
            str(CONTRACTS_DIR / "GuardedPool.vy"),
            registry.address,
            evil_token.address,
            weth.address,
        )
        weth.approve(pool.address, 10**23)
        # Nạp thanh khoản ban đầu (khi chưa kích hoạt bẫy)
        pool.add_liquidity(10**20, 10**20, True)

    # Kích hoạt bẫy tái nhập rồi thử gọi swap -> khóa @nonreentrant phải chặn đứng!
    with boa.env.prank(attacker):
        evil_token.arm(pool.address)
        with boa.reverts():
            pool.swap(evil_token.address, 10**18, 1, True)


# --- T4-05: Lộ khóa Reporter & Khắc phục sự cố (Feedback Tuần 3) ---
def test_t4_05_compromised_reporter_revocation(accounts, registry, model_hashes):
    owner = accounts["owner"]
    bad_rep = accounts["reporter"]
    backup_rep = accounts["reporter2"]
    scam_tok = boa.env.generate_address("tok_compromised")
    fh_fake = hashlib.sha256(b"fake_features").digest()
    fh_real = hashlib.sha256(b"real_features").digest()
    mid = model_hashes["model_id"]

    # 1. Ví reporter bị lộ khóa, kẻ gian ghi điểm giả = 100 (giả vờ coin an toàn)
    with boa.env.prank(bad_rep):
        registry.submit_score(scam_tok, 100, fh_fake, mid)
    assert registry.is_high_risk(scam_tok) is False
    # Kiểm toán on-chain truy vết chính xác địa chỉ ví đã ký điểm sai
    assert registry.get_record(scam_tok)[5] == bad_rep

    # 2. Owner phát hiện -> thu hồi khóa bị lộ & cấp quyền ví dự phòng
    with boa.env.prank(owner):
        registry.remove_reporter(bad_rep)
        registry.add_reporter(backup_rep)

    # 3. Khóa cũ bị chặn vĩnh viễn
    with boa.env.prank(bad_rep):
        with boa.reverts("not reporter"):
            registry.submit_score(scam_tok, 0, fh_fake, mid)

    # 4. Ví dự phòng ghi đè điểm thật -> hệ thống bảo vệ hoạt động trở lại
    with boa.env.prank(backup_rep):
        registry.submit_score(scam_tok, 9400, fh_real, mid)
    assert registry.is_high_risk(scam_tok) is True
    assert registry.get_record(scam_tok)[5] == backup_rep


# --- T4-06: Hết hạn điểm rủi ro TTL 7 ngày (Feedback Tuần 3) ---
def test_t4_06_score_ttl_expiry_and_refresh(accounts, registry, model_hashes, tokens_and_pool):
    creator, victim, rep = accounts["creator"], accounts["victim"], accounts["reporter"]
    scam, weth, pool = tokens_and_pool["scam"], tokens_and_pool["weth"], tokens_and_pool["pool"]
    fh, mid = model_hashes["feature_hash"], model_hashes["model_id"]

    with boa.env.prank(creator):
        scam.approve(pool.address, 10**23)
        weth.approve(pool.address, 10**23)
        pool.add_liquidity(10**21, 10**20, False)

    # Gắn cờ SCAM là rủi ro cao
    with boa.env.prank(rep):
        registry.submit_score(scam.address, 9200, fh, mid)

    with boa.env.prank(victim):
        weth.approve(pool.address, 10**20)
        with boa.reverts("high-risk token"):
            pool.swap(weth.address, 10**18, 1, False)

    with boa.env.anchor():
        # Đúng mốc biên 7 ngày (604,800 giây): điểm VẪN còn hiệu lực
        boa.env.time_travel(seconds=DEFAULT_TTL)
        assert registry.is_score_fresh(scam.address) is True
        assert registry.is_high_risk(scam.address) is True

        # Quá hạn thêm 1 giây (604,801 giây): điểm tự hết hiệu lực -> sàn không bị khóa chết
        boa.env.time_travel(seconds=1)
        assert registry.is_score_fresh(scam.address) is False
        assert registry.is_high_risk(scam.address) is False

        with boa.env.prank(victim):
            out = pool.swap(weth.address, 10**18, 1, False)
            assert out > 0

        # Reporter chấm điểm làm mới lại -> lớp bảo vệ kích hoạt trở lại ngay
        with boa.env.prank(rep):
            registry.submit_score(scam.address, 9300, fh, mid)
        assert registry.is_score_fresh(scam.address) is True
        assert registry.is_high_risk(scam.address) is True
        with boa.env.prank(victim):
            with boa.reverts("high-risk token"):
                pool.swap(weth.address, 10**18, 1, False)