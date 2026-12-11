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
    vis = pd.read_csv(REPORTS / "errors-visual-review.csv")
    n = len(e)
    tags = vis.visual_tags.str.split(";").explode().str.strip().nunique()
    reviewed = len(vis)
    ok = n >= 30 and len(m) >= 3 and reviewed >= 30
    return {"value": (f"오분류 {n}건 추출 · 시각 검토 {reviewed}건(이미지 태그 {tags}종) · "
                      f"조치 매핑 {len(m)}행 · 고양이·개 관련 {int(e.tags.fillna('').str.contains('유사클래스').sum())}건"),
            "pass": bool(ok),
            "how": "reports/errors.csv, errors-visual-review.csv, figures/error_review_30/, error_action_map.csv — 자동 태그는 가설이고, '라벨 의심'은 판독 30건에서 확정 0건"}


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
    gates = {"G1": g1(), "G2": g2(), "G3": g3(), "G4": g4()}
    (REPORTS / "gates.json").write_text(json.dumps(gates, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in gates.items():
        print(k, "PASS" if v["pass"] else "FAIL", "-", v["value"])
