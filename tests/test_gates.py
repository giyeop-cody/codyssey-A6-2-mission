"""A6-2 통과 게이트 테스트 — 자동 생성(hub/tools/gen_mission_repos.py).

각 함수의 docstring 이 곧 검수표다. 조건에 적힌 숫자는 학습기록 레포의 실측값이며,
판정은 **이 레포의 산출물**(reports/*.json, figures/*, *.md)에 대해 내린다.
"""
import json
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from conftest import needs  # noqa: E402

def metric(name):
    f = ROOT / 'reports' / name
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

@needs()
def test_01_G1_4종_검사가_일부러_심으면_실패해야_PASS():
    """[G1] 4종 검사가 일부러 심으면 실패해야 PASS | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G1")

@needs()
def test_02_G2_Naive_SMA_EMA_선형_모델_개선율():
    """[G2] Naive/SMA/EMA/선형 + 모델, 개선율 정의 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G2")

@needs()
def test_03_G3_태그_30건_태그_조치_매핑():
    """[G3] 태그 **≥30건** + 태그→조치 매핑 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G3")

@needs()
def test_04_G4_LP_vs_FT_few_shot_곡선():
    """[G4] LP vs FT × few-shot 곡선 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G4")


def test_05_G5_사람_검토_30건():
    """[G5] 미션 §7 Human-in-the-loop — 학습자가 review_sheet.csv 를 30건 이상 채워야 PASS.
    학습자 작업이 남아 있는 동안 기본 모드는 skip, 제출 직전 MISSION_STRICT=1 에서는 fail."""
    import os
    rec = (metric("gates.json") or {}).get("G5")
    if rec is None or not rec["pass"]:
        if os.environ.get("MISSION_STRICT") != "1":
            pytest.skip(f"사람 검토 대기: {rec['value'] if rec else 'gates.json 에 G5 없음'}")
    from conftest import gate_record
    gate_record("G5")
