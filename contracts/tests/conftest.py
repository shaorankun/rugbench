import hashlib
from pathlib import Path
import boa
import pytest

CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "contracts"
DEFAULT_THRESHOLD = 7000       # 70.00%
DEFAULT_TTL = 7 * 24 * 3600    # 604,800 giây (7 ngày)


@pytest.fixture
def accounts():
    """Tạo bộ địa chỉ ví giả lập trên EVM cục bộ (Titanoboa)."""
    return {
        "owner": boa.env.generate_address("owner"),
        "reporter": boa.env.generate_address("reporter"),
        "reporter2": boa.env.generate_address("reporter2"),
        "attacker": boa.env.generate_address("attacker"),
        "creator": boa.env.generate_address("creator"),
        "victim": boa.env.generate_address("victim"),
    }


@pytest.fixture
def model_hashes():
    """Giả lập SHA-256 của file model AI và metadata."""
    return {
        "model_id": hashlib.sha256(b"rugbench_best_model_v1").digest(),
        "meta_hash": hashlib.sha256(b"rugbench_meta_v1").digest(),
        "feature_hash": hashlib.sha256(b'{"n_tx":120,"liq":5000}').digest(),
    }


@pytest.fixture
def registry(accounts, model_hashes):
    """Deploy RugRiskRegistry và đăng ký sẵn 1 reporter + 1 model AI."""
    with boa.env.prank(accounts["owner"]):
        reg = boa.load(
            str(CONTRACTS_DIR / "RugRiskRegistry.vy"),
            DEFAULT_THRESHOLD,
            DEFAULT_TTL,
        )
        reg.add_reporter(accounts["reporter"])
        reg.register_model(model_hashes["model_id"], model_hashes["meta_hash"])
    return reg


@pytest.fixture
def tokens_and_pool(accounts, registry):
    """Deploy 2 MockToken (SCAM, mWETH) và 1 GuardedPool nối với registry."""
    creator = accounts["creator"]
    victim = accounts["victim"]
    with boa.env.prank(creator):
        scam = boa.load(str(CONTRACTS_DIR / "MockToken.vy"), "Scam Token", "SCAM", 10**24)
        weth = boa.load(str(CONTRACTS_DIR / "MockToken.vy"), "Mock WETH", "mWETH", 10**24)
        pool = boa.load(
            str(CONTRACTS_DIR / "GuardedPool.vy"),
            registry.address,
            scam.address,
            weth.address,
        )
        # Cấp cho victim 100 mWETH để thử mua coin
        weth.transfer(victim, 10**20)
    return {"scam": scam, "weth": weth, "pool": pool}