"""미션 §7 Human-in-the-loop 검토표 검증 규칙."""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import error_tags as et  # noqa: E402


def sheet(**over):
    row = {"review_order": "1", "test_row": "218", "image_file": "images/x.png", "true_label": "dog",
           "pred_label": "cat", "confidence": "1.0", "p_true": "0.0", "auto_primary": "클래스 유사성",
           "auto_categories": "클래스 유사성", "human_category": "클래스 유사성", "human_secondary": "",
           "human_observation": "귀가 뾰족하고 얼굴만 보임", "label_correct": "Y", "reviewer": "김학습",
           "reviewed_at": "2026-12-09"}
    row.update(over)
    return pd.DataFrame([row])


def test_사람_검토_정상행은_통과():
    assert et.validate(sheet()) == []


def test_AI_검토자는_거부():
    assert any("사람 검토자" in p for p in et.validate(sheet(reviewer="Codex visual inspection")))


def test_카테고리는_미션_5종만():
    assert et.validate(sheet(human_category="어두움"))
    assert et.validate(sheet(human_category="클래스 유사성;모델 한계"))


def test_관찰근거_없으면_거부():
    assert et.validate(sheet(human_observation=" "))


def test_미완성행은_검토건수에_안_들어감():
    assert len(et.completed_reviews(sheet(reviewer=""))) == 0


def test_검토표가_오분류_전체를_덮는다():
    s = et.load_review()
    e = pd.read_csv(ROOT / "reports" / "errors.csv")
    assert set(s.test_row.astype(int)) == set(e.test_row)
    assert all((et.REVIEW_DIR / f).exists() for f in s.image_file)
