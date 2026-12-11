"""R1 그림 재생성: few-shot 곡선 2장을 저장된 CSV 로만 다시 그린다 (학습 없음).

`scripts/run_transfer.py` 는 ResNet18 few-shot 을 다시 학습한다(수십 분).
그림만 고칠 때는 이 스크립트를 쓴다.
산출: figures/fewshot_curve.png, figures/cnn_learning_curves.png
"""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_transfer import plot_fewshot  # noqa: E402

REPORTS = ROOT / "reports"

df = pd.read_csv(REPORTS / "fewshot.csv")
curves = pd.read_csv(REPORTS / "fewshot_curves.csv")
summ = df.groupby(["strategy", "shots_per_class"]).test_acc.agg(["mean", "std"]).reset_index()
plot_fewshot(df, summ, curves, shots=tuple(sorted(df.shots_per_class.unique())))
print("saved fewshot_curve.png, cnn_learning_curves.png")
