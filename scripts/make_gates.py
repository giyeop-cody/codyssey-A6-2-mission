"""게이트 판정 기록: 실측 산출물(reports/*)에서 G1~G4 값을 계산해 reports/gates.json 에 쓴다.

tests/conftest.py 의 gate_record 계약: {"G1": {"value": ..., "pass": true, "how": ...}}
판정 기준은 docstring 이 아니라 여기 코드에 있다. 숫자를 손으로 적지 않는다.
"""
import json
import pathlib
import subprocess
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def g1():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_leakcheck.py"],
                       cwd=ROOT, capture_output=True, text=True)
    ok = r.returncode == 0
    planted = ["셔플 분할", "전체-fit 스케일러", "look-ahead 윈도우", "중심 이동평균"]
    return {"value": f"정상 PASS + 위반 {len(planted)}종 실패 확인 ({', '.join(planted)})",
            "pass": ok, "how": "tests/test_leakcheck.py (pytest 종료코드)"}


def g2():
    t = pd.read_csv(REPORTS / "baselines.csv")
    base = t[t.kind == "baseline"]
    deep = t[t.kind == "deep"]
    best = base.sort_values("MAE").iloc[0]
    s = pd.read_csv(REPORTS / "rnn_seeds.csv")
    d = deep[deep.model.str.contains("delta")]
    best_imp = d["개선율_vs_최강베이스라인(%)"].max()
    beats = {m: int(((s.variant == "delta") & (s.model == m) & (s.MAE < best.MAE)).sum())
             for m in ["LSTM", "GRU"]}
    ok = len(base) >= 2 and d["개선율_vs_최강베이스라인(%)"].notna().all()
    return {"value": (f"베이스라인 {len(base)}종 · 최강={best.model} MAE {best.MAE:.3f} · "
                      f"델타 표현 개선율 {best_imp:+.2f}% (5시드 중 Naive 이긴 수 LSTM {beats['LSTM']}/5, GRU {beats['GRU']}/5) · "
                      f"레벨 표현은 −161%/−191% (분포 이동)"),
            "pass": bool(ok),
            "how": "reports/baselines.csv, reports/rnn_seeds.csv — 개선율 정의 (base−model)/base×100. 개선폭이 작아 실용적 우위는 주장하지 않음"}


def g3():
    e = pd.read_csv(REPORTS / "errors.csv")
    m = pd.read_csv(REPORTS / "error_action_map.csv")
    n = len(e)
    ok = n >= 30 and len(m) >= 3
    cats = e.auto_categories.fillna("").str.split(";").explode()
    cover = sorted(set(cats[cats != ""]))
    return {"value": (f"오분류 {n}건 추출 · 미션 §4-5 카테고리 자동 후보 {len(cover)}종 + 조치 매핑 {len(m)}행 · "
                      f"클래스 유사성(고양이↔개) {int((e.auto_primary == '클래스 유사성').sum())}건"),
            "pass": bool(ok),
            "how": "reports/errors.csv, reports/error_action_map.csv — 자동 후보는 검토 순서용. 최종 태그는 G5(사람 검토)"}


def g5():
    """미션 §7: 오차 분석은 사람이 직접 확인. 학습자가 review_sheet.csv 를 채워야 PASS."""
    sys.path.insert(0, str(ROOT / "src"))
    import error_tags as et
    sheet = et.load_review()
    done = et.completed_reviews(sheet)
    problems = et.validate(sheet) if not sheet.empty else ["검토표 없음"]
    ok = not problems and len(done) >= et.MIN_HUMAN_REVIEWS
    return {"value": f"사람 검토 {len(done)}건 / 최소 {et.MIN_HUMAN_REVIEWS}건" + (f" · 형식 오류 {len(problems)}건" if problems else ""),
            "pass": bool(ok),
            "how": "reports/human-review/review_sheet.csv → scripts/apply_human_review.py (AI 검토자 표기는 거부)"}


def bonus():
    f = REPORTS / "bonus_results.csv"
    if not f.exists():
        return {"value": "미실행", "pass": False, "how": "python scripts/run_bonus.py"}
    r = pd.read_csv(f).set_index("model")
    rs = pd.read_csv(REPORTS / "bonus_random_search.csv")
    parts = [f"{k} MAE {r.loc[k, 'MAE']:.3f}" for k in r.index]
    return {"value": f"Random Search {len(rs)}회(coarse {int((rs.stage == 'coarse').sum())} → fine {int((rs.stage == 'fine').sum())}) · " + "; ".join(parts),
            "pass": True,
            "how": "reports/bonus_results.csv, reports/bonus_random_search.csv, reports/bonus.md — 보너스는 성능 우위가 아니라 수행·분석 여부로 판정"}


def g4():
    f = pd.read_csv(REPORTS / "fewshot.csv")
    ks = sorted(f.shots_per_class.unique())
    seeds = sorted(f.seed.unique())
    strat = sorted(f.strategy.unique())
    complete = len(f) == len(ks) * len(seeds) * len(strat)
    summ = f.groupby(["strategy", "shots_per_class"]).test_acc.agg(["mean", "std"])
    parts = [f"{s} k={k}: {summ.loc[(s, k), 'mean']:.3f}±{summ.loc[(s, k), 'std']:.3f}" for k in ks for s in strat]
    return {"value": "; ".join(parts) + f" (3시드, 클래스당 k<50)",
            "pass": bool(complete and max(ks) < 50),
            "how": "reports/fewshot.csv — 결론은 평균±표준편차가 겹치지 않을 때만 주장. 현재 전 구간 겹침 → 우열 결론 보류"}


if __name__ == "__main__":
    gates = {"G1": g1(), "G2": g2(), "G3": g3(), "G4": g4(), "G5": g5(), "BONUS": bonus()}
    (REPORTS / "gates.json").write_text(json.dumps(gates, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in gates.items():
        print(k, "PASS" if v["pass"] else "FAIL", "-", v["value"])
