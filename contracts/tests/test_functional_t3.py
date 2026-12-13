import hashlib
import boa
from conftest import DEFAULT_THRESHOLD, DEFAULT_TTL

ZERO_ADDR = "0x0000000000000000000000000000000000000000"
ZERO_BYTES32 = b"\x00" * 32


# --- T3-01: add_reporter ---
def test_t3_01_add_reporter(accounts, registry):
    owner, rep2 = accounts["owner"], accounts["reporter2"]
    assert registry.reporters(rep2) is False

    with boa.env.prank(owner):
        registry.add_reporter(rep2)
        assert registry.reporters(rep2) is True

        # Thêm trùng hoặc địa chỉ 0 đều phải bị chặn
        with boa.reverts("already reporter"):
            registry.add_reporter(rep2)
        with boa.reverts("zero address"):
            registry.add_reporter(ZERO_ADDR)


# --- T3-02: remove_reporter ---
def test_t3_02_remove_reporter(accounts, registry):
    owner, rep = accounts["owner"], accounts["reporter"]
    with boa.env.prank(owner):
        registry.remove_reporter(rep)
        assert registry.reporters(rep) is False

        with boa.reverts("not a reporter"):
            registry.remove_reporter(rep)


# --- T3-03: register_model ---
def test_t3_03_register_model(accounts, registry, model_hashes):
    owner = accounts["owner"]
    new_mid = hashlib.sha256(b"lgbm_d2_v2").digest()
    new_meta = hashlib.sha256(b"meta_v2").digest()

    with boa.env.prank(owner):
        registry.register_model(new_mid, new_meta)
        assert registry.models(new_mid) is True
        assert registry.model_metadata(new_mid) == new_meta

        with boa.reverts("model already registered"):
            registry.register_model(new_mid, new_meta)
        with boa.reverts("empty model_id"):
            registry.register_model(ZERO_BYTES32, new_meta)
        with boa.reverts("empty metadata_hash"):
            registry.register_model(hashlib.sha256(b"m3").digest(), ZERO_BYTES32)


# --- T3-04: set_threshold ---
def test_t3_04_set_threshold(accounts, registry):
    owner = accounts["owner"]
    assert registry.threshold() == DEFAULT_THRESHOLD

    with boa.env.prank(owner):
        registry.set_threshold(8500)
        assert registry.threshold() == 8500

        with boa.reverts("threshold > 10000"):
            registry.set_threshold(10001)


# --- T3-05: set_score_ttl ---
def test_t3_05_set_score_ttl(accounts, registry, model_hashes):
    owner, rep = accounts["owner"], accounts["reporter"]
    tok = boa.env.generate_address("tok_ttl_zero")
    assert registry.score_ttl() == DEFAULT_TTL

    with boa.env.prank(rep):
        registry.submit_score(tok, 8000, model_hashes["feature_hash"], model_hashes["model_id"])

    # Đặt TTL = 0 nghĩa là điểm không bao giờ hết hạn
    with boa.env.prank(owner):
        registry.set_score_ttl(0)
    assert registry.score_ttl() == 0

    with boa.env.anchor():
        boa.env.time_travel(seconds=10_000_000)
        assert registry.is_score_fresh(tok) is True
        assert registry.is_high_risk(tok) is True


# --- T3-06: submit_score ---
def test_t3_06_submit_score(accounts, registry, model_hashes):
    rep = accounts["reporter"]
    tok = boa.env.generate_address("tok_single")
    fh, mid = model_hashes["feature_hash"], model_hashes["model_id"]

    with boa.env.prank(rep):
        registry.submit_score(tok, 7500, fh, mid)
        score, flagged, saved_fh, saved_mid, updated_at, saved_rep = registry.get_record(tok)
        assert score == 7500
        assert flagged is True
        assert saved_fh == fh
        assert saved_mid == mid
        assert updated_at > 0
        assert saved_rep == rep

        # Kiểm tra chặn dữ liệu sai
        with boa.reverts("zero token"):
            registry.submit_score(ZERO_ADDR, 5000, fh, mid)
        with boa.reverts("score > 10000"):
            registry.submit_score(tok, 10001, fh, mid)
        with boa.reverts("empty feature_hash"):
            registry.submit_score(tok, 5000, ZERO_BYTES32, mid)
        with boa.reverts("unregistered model"):
            registry.submit_score(tok, 5000, fh, hashlib.sha256(b"unknown").digest())


# --- T3-07: submit_batch ---
def test_t3_07_submit_batch(accounts, registry, model_hashes):
    rep = accounts["reporter"]
    mid = model_hashes["model_id"]

    items = [
        (
            boa.env.generate_address(f"batch_tok_{i}"),
            6995 + i,  # 5 token dưới ngưỡng 7000, 5 token >= 7000
            hashlib.sha256(f"f_{i}".encode()).digest(),
            mid,
        )
        for i in range(10)
    ]

    with boa.env.prank(rep):
        with boa.reverts("empty batch"):
            registry.submit_batch([])

        registry.submit_batch(items)

    # Token thứ 0 (score 6995) -> an toàn; token thứ 5 (score 7000) -> high risk
    assert registry.is_high_risk(items[0][0]) is False
    assert registry.is_high_risk(items[5][0]) is True


# --- T3-08: get_record, is_score_fresh, is_high_risk ---
def test_t3_08_views_and_dynamic_threshold(accounts, registry, model_hashes):
    owner, rep = accounts["owner"], accounts["reporter"]
    tok = boa.env.generate_address("tok_views")

    # Token chưa từng được chấm điểm -> không fresh và không high_risk
    assert registry.is_score_fresh(tok) is False
    assert registry.is_high_risk(tok) is False

    with boa.env.prank(rep):
        registry.submit_score(tok, 6500, model_hashes["feature_hash"], model_hashes["model_id"])
    assert registry.is_score_fresh(tok) is True
    assert registry.is_high_risk(tok) is False  # 6500 < 7000

    # Nếu owner hạ ngưỡng xuống 6000 -> is_high_risk tự động đổi thành True ngay
    with boa.env.prank(owner):
        registry.set_threshold(6000)
    assert registry.is_high_risk(tok) is True


# --- T3-09: MockToken (ERC-20) ---
def test_t3_09_mock_token(accounts, tokens_and_pool):
    creator, victim, attacker = accounts["creator"], accounts["victim"], accounts["attacker"]
    scam = tokens_and_pool["scam"]

    # Mint chỉ owner (creator) mới được gọi
    with boa.env.prank(creator):
        before = scam.totalSupply()
        scam.mint(victim, 5000)
        assert scam.balanceOf(victim) == 5000
        assert scam.totalSupply() == before + 5000

    with boa.env.prank(attacker):
        with boa.reverts("not owner"):
            scam.mint(attacker, 1000)

    # Approve + transferFrom
    with boa.env.prank(victim):
        scam.approve(attacker, 1000)
    with boa.env.prank(attacker):
        scam.transferFrom(victim, attacker, 600)
        assert scam.balanceOf(attacker) == 600
        assert scam.allowance(victim, attacker) == 400


# --- T3-10: GuardedPool.add_liquidity ---
def test_t3_10_pool_add_liquidity(accounts, registry, model_hashes, tokens_and_pool):
    creator, rep = accounts["creator"], accounts["reporter"]
    scam, weth, pool = tokens_and_pool["scam"], tokens_and_pool["weth"], tokens_and_pool["pool"]

    with boa.env.prank(creator):
        scam.approve(pool.address, 10**23)
        weth.approve(pool.address, 10**23)
        shares1 = pool.add_liquidity(10**20, 10**18, False)
        assert shares1 == 10**19  # isqrt(10^20 * 10^18) = 10^19
        assert pool.reserve_a() == 10**20
        assert pool.reserve_b() == 10**18

    # Gắn cờ SCAM là rủi ro cao -> nạp thêm thanh khoản với accept_risk=False bị chặn
    with boa.env.prank(rep):
        registry.submit_score(scam.address, 9500, model_hashes["feature_hash"], model_hashes["model_id"])

    with boa.env.prank(creator):
        with boa.reverts("high-risk token"):
            pool.add_liquidity(10**19, 10**17, False)
        # Nếu chấp nhận rủi ro -> cho phép nạp
        shares2 = pool.add_liquidity(10**19, 10**17, True)
        assert shares2 > 0


# --- T3-11: GuardedPool.swap ---
def test_t3_11_pool_swap(accounts, registry, model_hashes, tokens_and_pool):
    creator, victim, rep = accounts["creator"], accounts["victim"], accounts["reporter"]
    scam, weth, pool = tokens_and_pool["scam"], tokens_and_pool["weth"], tokens_and_pool["pool"]

    with boa.env.prank(creator):
        scam.approve(pool.address, 10**23)
        weth.approve(pool.address, 10**23)
        pool.add_liquidity(10**21, 10**20, False)

    # 1. Trước khi gắn cờ: victim swap mWETH lấy SCAM bình thường
    amount_in = 10**19
    with boa.env.prank(victim):
        weth.approve(pool.address, 10**20)
        # Kiểm tra đúng công thức AMM: (amount_in * 997 * res_out) // (res_in * 1000 + amount_in * 997)
        expected_out = (amount_in * 997 * 10**21) // (10**20 * 1000 + amount_in * 997)
        actual_out = pool.swap(weth.address, amount_in, expected_out, False)
        assert actual_out == expected_out

        # Slippage quá cao phải bị revert
        with boa.reverts("slippage exceeded"):
            pool.swap(weth.address, amount_in, 10**30, False)

    # 2. Sau khi AI gắn cờ SCAM (score 9200 >= 7000): victim bị chặn khi accept_risk=False
    with boa.env.prank(rep):
        registry.submit_score(scam.address, 9200, model_hashes["feature_hash"], model_hashes["model_id"])

    with boa.env.prank(victim):
        with boa.reverts("high-risk token"):
            pool.swap(weth.address, amount_in, 1, False)

        # 3. Nếu victim chủ động chọn accept_risk=True -> đi qua thành công
        out_optin = pool.swap(weth.address, amount_in, 1, True)
        assert out_optin > 0


# --- T3-12: GuardedPool.remove_liquidity ---
def test_t3_12_pool_remove_liquidity(accounts, registry, model_hashes, tokens_and_pool):
    creator, rep = accounts["creator"], accounts["reporter"]
    scam, weth, pool = tokens_and_pool["scam"], tokens_and_pool["weth"], tokens_and_pool["pool"]

    with boa.env.prank(creator):
        scam.approve(pool.address, 10**23)
        weth.approve(pool.address, 10**23)
        shares = pool.add_liquidity(10**20, 10**19, False)

    # Ngay cả khi SCAM bị gắn cờ nguy hiểm, LP vẫn được quyền rút thanh khoản để không bị kẹt tiền
    with boa.env.prank(rep):
        registry.submit_score(scam.address, 9900, model_hashes["feature_hash"], model_hashes["model_id"])

    with boa.env.prank(creator):
        out_a, out_b = pool.remove_liquidity(shares)
        assert out_a == 10**20
        assert out_b == 10**19
        assert pool.total_shares() == 0

        with boa.reverts("insufficient shares"):
            pool.remove_liquidity(1)