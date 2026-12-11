"""CIFAR-10 공식 아카이브 → pickle 배치 변환 (torch/torchvision 불필요).

`scripts/prepare_cifar_mirror.py` 는 HuggingFace Parquet 미러를 쓰지만, 미러 접근이
안 되는 환경에서는 공식 아카이브 `cifar-10-python.tar.gz`(md5 c58f30108f718f92721af3b95e74349a)
를 내려받아 `data/cifar-10-batches-py/` 를 만드는 쪽이 원본에 더 가깝다.
`src/transfer.py` 는 이 디렉터리의 pickle 형식만 읽으므로 두 경로 모두 같은 코드로
학습된다.

실행:
  python scripts/fetch_cifar_official.py            # 다운로드 + 변환 + md5/sha256 기록
  python scripts/fetch_cifar_official.py --archive data/cifar-10-python.tar.gz  # 이미 받은 파일 사용
"""
import argparse
import hashlib
import json
import pathlib
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256sum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=str(ROOT / "data" / "cifar-10-python.tar.gz"))
    ap.add_argument("--out", default=str(ROOT / "data"))
    args = ap.parse_args()
    archive = pathlib.Path(args.archive)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"download {URL}")
        urllib.request.urlretrieve(URL, archive)
    got = md5sum(archive)
    assert got == MD5, f"CIFAR-10 md5 불일치: {got} != {MD5}"
    with tarfile.open(archive) as tf:
        names = tf.getnames()
        assert any(n.endswith("data_batch_1") for n in names), "예상한 배치 파일이 없다"
        tf.extractall(out)
    target = out / "cifar-10-batches-py"
    (ROOT / "reports" / "cifar-official-provenance.json").write_text(json.dumps({
        "archive": str(archive.relative_to(ROOT)) if archive.is_relative_to(ROOT) else str(archive),
        "url": URL,
        "md5": got,
        "sha256": sha256sum(archive),
        "batches_dir": str(target.relative_to(ROOT)),
        "files": sorted(p.name for p in target.glob("*")),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ok: {target} (md5 {got})")


if __name__ == "__main__":
    main()
