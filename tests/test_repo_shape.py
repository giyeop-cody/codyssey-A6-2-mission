"""레포 꼴 검사 — 항상 실행된다(구현 여부와 무관하게 지켜야 할 것)."""
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_READM_존재하고_실행법포함():
    p = ROOT / "README.md"
    assert p.exists(), "README.md 필요"
    t = p.read_text(encoding="utf-8")
    assert "실행" in t, "README에 실행 방법이 있어야 한다"


def test_학습맵_존재():
    p = ROOT / "docs" / "learning-map.md"
    assert p.exists() and "게이트" in p.read_text(encoding="utf-8")


def test_데이터를_커밋하지_않는다():
    """원본 데이터(csv/npy)는 재생성 가능한 입력이므로 커밋하지 않는다 (reports/*.csv 는 예외)."""
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    assert "*.csv" in gi or "data/" in gi, ".gitignore 에 데이터 제외 규칙이 필요하다"


def test_시드_상수():
    """시드 리터럴은 한 곳(CLI 기본값 또는 config)에만 있어야 한다 — 재현성의 최소 조건."""
    import re
    roots = [d for d in (ROOT / "src", ROOT / "scripts") if d.exists()]
    if not roots:
        pytest.skip("코드가 아직 없다")
    bad = []
    for f in [p for d in roots for p in d.rglob("*.py")]:
        for ln in f.read_text(encoding="utf-8").splitlines():
            if re.search(r"(?<![\w_])seed\s*=\s*\d", ln) and not re.search(r"default_rng|add_argument", ln):
                bad.append(f"{f.name}: {ln.strip()[:48]}")
    assert not bad, "시드가 여러 곳에 리터럴로 박혔다: " + "; ".join(bad[:3])


def test_발표자료_산출물과_생성스크립트():
    """index.html · pptx 와 이를 만든 스크립트가 함께 있어야 한다 (PPT 는 손으로 고치지 않는다)."""
    for rel in ["index.html", "scripts/build_deck.py", "scripts/build_pptx.py",
                "presentation/A6-2-발표자료.pptx"]:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 1000, f"{rel} 없음/너무 작음"
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert html.count('<section class="slide') == 19, "슬라이드 수가 19장이 아니다"
    # 덱에 넣은 그림은 실제 파일이어야 한다
    import re
    for src in re.findall(r'<img src="([^"]+)"', html):
        assert (ROOT / src).exists(), f"덱 그림 없음: {src}"


def test_테스트수는_한_곳에서_온다():
    """README·덱·PPT 의 테스트 수치가 reports/improvement-validation.json 과 어긋나지 않게."""
    import json
    v = json.loads((ROOT / "reports" / "improvement-validation.json").read_text(encoding="utf-8"))
    n = v["tests_passed"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    deck = (ROOT / "index.html").read_text(encoding="utf-8")
    assert f"tests-{n}%20passed" in readme, f"README 배지가 {n} 과 다르다"
    assert f"# {n} passed" in readme, f"README 실행 예시가 {n} 과 다르다"
    assert f"# {n} pass · 1 skip" in deck, f"덱 실행 예시가 {n} 과 다르다"
    files = len(sorted((ROOT / "tests").glob("test_*.py")))
    card = f"{files} 파일 · {v['tests_collected']}개"
    assert card in deck, f"덱 카드가 '{card}' 가 아니다"


def test_재현문서의_테스트수도_같은_출처():
    import json
    v = json.loads((ROOT / "reports" / "improvement-validation.json").read_text(encoding="utf-8"))
    doc = (ROOT / "docs" / "reproduce-verification.md").read_text(encoding="utf-8")
    assert f"# {v['tests_passed']} passed · {v['tests_skipped']} skipped" in doc


def test_다른_레포_링크가_없다():
    """제출물은 이 레포만 가리킨다 — 소유자의 다른 레포 링크·언급을 남기지 않는다."""
    import re, zipfile
    self_repo = re.compile(r"github\.com/giyeop-cody/codyssey-A6-2-mission(?:\.git)?(?![A-Za-z0-9_.-])")
    any_repo = re.compile(r"github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
    skip = {".git", ".venv", "__pycache__", "node_modules"}
    bad = []
    for f in ROOT.rglob("*"):
        if not f.is_file() or skip & set(f.parts):
            continue
        if f.suffix in {".md", ".html", ".py", ".json", ".csv", ".txt", ".yml", ".toml"} or f.name == "LICENSE":
            text = f.read_text(encoding="utf-8", errors="ignore")
        elif f.suffix == ".pptx":
            with zipfile.ZipFile(f) as z:
                text = " ".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist())
        else:
            continue
        for m in any_repo.findall(text):
            if not self_repo.match(m):
                bad.append(f"{f.relative_to(ROOT)}: {m}")
    assert not bad, "다른 레포를 가리키는 링크가 남아 있다:\n" + "\n".join(sorted(set(bad))[:10])
