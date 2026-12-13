import hashlib
import json
import math
from pathlib import Path
from web3 import Web3


def sha256_file(path: str | Path) -> bytes:
    """Trả về 32 byte SHA-256 của một file (dùng làm model_id / metadata_hash)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.digest()


def canonical_feature_hash(feature_dict: dict) -> bytes:
    """
    Chuẩn hóa vector đặc trưng thành JSON cố định (sort key, không khoảng trắng thừa,
    NaN -> None, làm tròn 8 chữ số thập phân) rồi băm SHA-256 ra đúng 32 bytes.
    """
    clean = {}
    for k in sorted(feature_dict.keys()):
        v = feature_dict[k]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            clean[k] = None
        elif isinstance(v, (int, bool)):
            clean[k] = int(v)
        else:
            clean[k] = round(float(v), 8)

    payload = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).digest()


def prob_to_bps(p_rug: float) -> int:
    """Đổi xác suất [0.0, 1.0] sang basis points nguyên [0, 10000] cho Vyper uint16."""
    bps = int(round(float(p_rug) * 10000))
    return max(0, min(10000, bps))


def deterministic_token_address(row_id: int) -> str:
    """
    Tạo địa chỉ ví EVM chuẩn Checksum (20 bytes) cố định từ row_id của D1
    (dùng khi test local/Anvil/Sepolia với tập test D1).
    """
    raw20 = hashlib.sha256(f"rugbench_d1_token_{row_id}".encode("utf-8")).digest()[:20]
    return Web3.to_checksum_address("0x" + raw20.hex())