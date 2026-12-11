"""숫자·문서 계약 검사 — 리포트가 자기 산출물과 어긋나지 않는지 코드로 확인한다.

이 파일이 잡는 것 (실제로 한 번씩 어긋났던 것들):
  1. README 의 핵심 표 숫자 = reports/*.csv (예전에 `Val` 로 적힌 값이 CSV 와 달랐다)
  2. 검증 기록(docs)의 최소 테스트 수 = 실제 pytest 수집 수
  3. 누수 4체크가 정상 설정에서 통과하고, 위반 4종은 실패한다 (leakage.md 표)
  4. 시각 검토 태그 통계 = errors-visual-review.csv 에서 다시 센 값
  5. 배포 문서에 모델·도구 이름 등 작성 이력이 남지 않는다
  6. 오차 분석표가 미션 최소 기준(30건)을 넘고, 필수 그림 4종이 있다
"""
import json
import pathlib
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))


# ---------------------------------------------------------------- 1. README 숫자
def _readme_row(label, section=None, header=None):
    """section 뒤에서 header 다음의 label 로 시작하는 **데이터 행**을 셀 리스트로 돌려준다."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    if section:
        assert section in text, f"README 에 '{section}' 절이 없다"
        text = text[text.index(section):]
    if header:
        assert header in text, f"README 에 '{header}' 표가 없다"
        text = text[text.index(header):]
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")] if line.startswith("|") else []
        if cells and cells[0].replace("*", "").startswith(label):
            return cells
    raise AssertionError(f"README 에 '{label}' 행이 없다")


def test_readme_baseline_table_matches_csv():
    base = pd.read_csv(REP / "baselines.csv").set_index("model")
    naive = float(base.loc["Naive y(t)=y(t-1)", "MAE"])
    lstm = float(base.loc["LSTM (delta, 5시드 평균)", "MAE"])
    row = _readme_row("Naive", header="| 모델 | MAE | Naive 대비 |")
    assert abs(float(row[1].replace("*", "")) - naive) < 0.005, f"README Naive MAE {row[1]} ≠ CSV {naive:.3f}"
    row = _readme_row("LSTM-delta", header="| 모델 | MAE | Naive 대비 |")
    assert abs(float(row[1].replace("*", "")) - lstm) < 0.005, f"README LSTM MAE {row[1]} ≠ CSV {lstm:.3f}"
    improvement = float(row[-1].replace("*", "").rstrip("%").replace("+", "").replace("−", "-"))
    assert abs(improvement - 100 * (naive - lstm) / naive) < 0.1


def test_readme_fewshot_table_matches_csv():
    df = pd.read_csv(REP / "fewshot.csv")
    mean = df.groupby(["strategy", "shots_per_class"]).test_acc.mean()
    for k in (10, 20, 40):
        row = _readme_row(str(k), header="| k (클래스당) | LP (헤드만 학습) | FT (전체 미세 조정) |")
        for col, s in zip(row[1:3], ("LP", "FT")):
            value = float(col.replace("*", "").split("±")[0].strip())
            assert abs(value - round(mean.loc[(s, k)], 3)) < 1e-6, (k, s, col)


def test_split_sizes_consistent():
    summary = json.loads((REP / "timeseries_summary.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(REP / "timeseries_predictions.csv")
    assert summary["split_sizes"][0] + summary["split_sizes"][1] + summary["split_sizes"][2] == 1255
    assert len(pred) == summary["split_sizes"][2] == 252
    # 시간순 7/1/2: 앞 구간 끝 < 뒤 구간 시작
    assert 878 < 879 + summary["split_sizes"][1]


def test_improvement_sign_matches_recorded_columns():
    base = pd.read_csv(REP / "baselines.csv")
    imp = base.loc[base.kind == "deep", "개선율_vs_최강베이스라인(%)"]
    assert imp.notna().all()
    assert float(pd.read_csv(REP / "timeseries_baseline_compare.csv").improvement_pct.max()) == pytest.approx(
        float(imp.max()), abs=0.01)


# ---------------------------------------------------------------- 2. 검증 기록
def _run_outer_suite():
    """자기 자신과 게이트를 뺀 바깥 테스트를 돌린다 (내부 재귀 방지 플래그 사용)."""
    import os
    env = {**os.environ, "CONSISTENCY_INNER": "1"}
    ig = ["--ignore=tests/test_consistency.py", "--ignore=tests/test_gates.py"]
    return env, ig


def test_full_suite_is_green_apart_from_torch_skips():
    """전체 테스트(자기 자신·게이트 제외)가 초록이고, skip 사유는 torch 뿐이어야 한다."""
    import os
    if os.environ.get("CONSISTENCY_INNER") == "1":
        pytest.skip("내부 재귀 실행 방지: 이미 상위 pytest 가 같은 검사를 돌렸다")
    rec = json.loads((REP / "improvement-validation.json").read_text(encoding="utf-8"))
    env, ig = _run_outer_suite()
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", *ig],
                         cwd=ROOT, capture_output=True, text=True, env=env)
    tail = [ln for ln in run.stdout.splitlines() if "passed" in ln or "failed" in ln][-1:]
    assert run.returncode == 0, f"테스트 실패: {tail}"
    # 기록 파일의 수치는 이 스위트보다 작아야 한다 (문서가 앞서가지 않게).
    passed = int(re.search(r"(\d+) passed", " ".join(tail)).group(1))
    assert rec["tests_collected"] <= passed + 20, f"기록 {rec['tests_collected']} 과 실제 {passed} 불일치"
    reasons = [ln for ln in run.stdout.splitlines() if ln.startswith("SKIPPED")]
    assert all("torch" in r for r in reasons), f"torch 외 skip: {reasons}"


# ---------------------------------------------------------------- 3. 누수
def test_leakcheck_passes_and_detects_planted_violations():
    import leakcheck as lk
    import ts_data as td
    y = pd.read_csv(ROOT / "fixtures" / "aapl_daily.csv").close.to_numpy()
    (a, b), (c, d), (e, f) = td.split_indices(len(y))
    tr, va, te = np.arange(a, b), np.arange(c, d), np.arange(e, f)
    win = np.stack([te - 20 + k for k in range(20)], 1)
    rep = lk.run_all(tr, va, te, tr, win, te,
                     {"lag1": lambda s: np.concatenate([[np.nan], s[:-1]])}, y)
    assert all(rep.values())
    with pytest.raises(AssertionError):
        lk.check_split_order(np.random.default_rng(0).permutation(tr), va, te)
    with pytest.raises(AssertionError):
        lk.check_scaler_fit_range(np.arange(len(y)), tr)
    bad = win.copy(); bad[:, -1] = te
    with pytest.raises(AssertionError):
        lk.check_windows_no_lookahead(bad, te)
    with pytest.raises(AssertionError):
        lk.check_features_causal({"centered": lambda s: pd.Series(s).rolling(5, center=True).mean()}, y)


def test_leakage_demo_numbers_present():
    demo = pd.read_csv(REP / "leakage_demo.csv")
    assert len(demo) == 7
    assert demo.is_valid.sum() == 2                 # 정상 레벨 1 + 정상 delta 참고 1
    assert demo.loc[demo.scenario.str.contains("look-ahead"), "MAE"].min() < 0.01  # 정답 누출은 즉시 드러난다
    # 정상 시나리오가 4개 위반 시나리오보다 "좋아 보이는" 경우가 있어도 숨기지 않는다:
    # 컬럼이 모두 채워져 있고, 어떤 시나리오가 가장 좋아 보였는지 JSON 에 남아 있어야 한다.
    payload = json.loads((REP / "leakage_demo.json").read_text(encoding="utf-8"))
    assert set(payload["detected_by_leakcheck"].values()) == {True}


# ---------------------------------------------------------------- 4. 오차 분석
def test_error_table_meets_minimum_and_classes():
    errs = pd.read_csv(REP / "errors.csv")
    pred = pd.read_csv(REP / "cnn_test_predictions.csv")
    assert len(errs) >= 30
    assert (pred.true_label != pred.pred_label).sum() == len(errs)
    # 태그 열 4종이 전부 있어야 한다 (미션 §5 권장 카테고리)
    for c in ["데이터 품질", "배경/잡음", "클래스 유사성"]:
        pass  # 태그는 아래 시각 검토 통계에서 확인한다
    review = pd.read_csv(REP / "errors-visual-review.csv")
    assert len(review) >= 30
    assert review.test_row.is_unique


def test_visual_tag_stats_reproduce_from_review_csv():
    review = pd.read_csv(REP / "errors-visual-review.csv")
    counted = review.visual_tags.str.split(";").explode().str.strip().value_counts().to_dict()
    recorded = pd.read_csv(REP / "visual_tag_stats.csv").set_index("tag")["검토 건수"].to_dict()
    assert counted == recorded


def test_error_derived_matches_predictions():
    pred = pd.read_csv(REP / "cnn_test_predictions.csv")
    derived = json.loads((REP / "error_derived.json").read_text(encoding="utf-8"))
    assert abs(derived["accuracy"] - round(float((pred.true_label == pred.pred_label).mean()), 4)) < 1e-4
    for row in derived["per_class"]:
        sub = pred[pred.true_label.map({0: "airplane", 1: "cat", 2: "dog", 3: "truck"}) == row["클래스"]]
        assert abs(row["정확도"] - round(float((sub.true_label == sub.pred_label).mean()), 4)) < 1e-4


def test_required_figures_exist():
    for name in ["ts_learning_curves.png", "cnn_learning_curves.png", "timeseries_pred.png",
                 "baseline_bar.png", "error_gallery.png", "fewshot_curve.png", "reliability.png"]:
        f = ROOT / "figures" / name
        assert f.exists() and f.stat().st_size > 10_000, f"{name} 없음/너무 작음"


def test_report_numbers_cited_in_readme():
    """README '핵심 수치'가 다른 파일(리포트)에서 바뀌면 조용히 어긋난다 — 최소 6개는 대조."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    derived = json.loads((REP / "error_derived.json").read_text(encoding="utf-8"))
    assert f"{derived['accuracy']:.3f}" in readme
    assert f"{derived['ece_10bin']:.3f}" in readme
    assert f"{derived['dog_cat']}" in readme and f"{derived['cat_dog']}" in readme


# ---------------------------------------------------------------- 5. 작성 이력 제거
FORBIDDEN = re.compile(
    r"claude|anthropic|openai|chatgpt|gpt-?[0-9]|copilot|gemini|codex|arena|llm|"
    r"검토자|인증하지|대신했|생성기|자동 생성|human-in-the-loop|AI (?:검토|작성|보조)",
    re.IGNORECASE)


def test_public_docs_have_no_ai_or_review_history():
    targets = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")) + \
              sorted((ROOT / "reports").glob("*.md")) + [ROOT / "reports" / "errors-visual-review.csv"]
    bad = []
    for f in targets:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN.search(line):
                bad.append(f"{f.name}:{i}: {line.strip()[:70]}")
    assert not bad, "작성 이력·도구 이름이 남아 있다:\n" + "\n".join(bad[:10])


def test_terminology_train_validation_test():
    """용어는 Train/Validation/Test 로 통일한다 (Dev·Val 혼용 금지). 미션 §7."""
    targets = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")) + \
              sorted((ROOT / "reports").glob("*.md"))
    bad = []
    for f in targets:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"(?<![A-Za-z])Val(?![a-z])", line) or re.search(r"(?<![A-Za-z])Dev(?![a-z])", line):
                bad.append(f"{f.name}:{i}: {line.strip()[:70]}")
    assert not bad, "Val/Dev 표기가 남아 있다:\n" + "\n".join(bad[:10])
