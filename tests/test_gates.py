"""A6-2 통과 게이트 테스트 (G1~G4).

판정은 **이 레포의 산출물**(reports/gates.json)에 대해서만 내린다.
gates.json 의 값은 scripts/make_gates.py 가 reports/*.csv 에서 계산해 쓴다.
"""
import json
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))

# 게이트 4검사는 reports/*.csv 만 읽는다 (torch 불필요). 산출물이 없으면 skip.
needs_gate = pytest.mark.skipif(not (ROOT / "reports" / "gates.json").exists(),
                                reason="reports/gates.json 없음 — python scripts/make_gates.py 먼저")

def metric(name):
    f = ROOT / 'reports' / name
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

@needs_gate
def test_01_G1_4종_검사가_일부러_심으면_실패해야_PASS():
    """[G1] 누수 4종 검사가 정상 통과 + 위반을 심으면 실패해야 PASS."""
    from conftest import gate_record
    gate_record("G1")

@needs_gate
def test_02_G2_Naive_SMA_EMA_선형_모델_개선율():
    """[G2] 베이스라인 ≥2종이 같은 Test 구간에서 평가되고 개선율이 기록됐는가."""
    from conftest import gate_record
    gate_record("G2")

@needs_gate
def test_03_G3_태그_30건_태그_조치_매핑():
    """[G3] 오분류 ≥30건이 태그와 함께 표로 남고 태그→조치 매핑이 있는가."""
    from conftest import gate_record
    gate_record("G3")

@needs_gate
def test_04_G4_LP_vs_FT_few_shot_곡선():
    """[G4] LP vs FT × few-shot 곡선이 k<50 조건에서 측정됐는가."""
    from conftest import gate_record
    gate_record("G4")

