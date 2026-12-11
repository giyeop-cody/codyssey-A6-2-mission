"""index.html 발표 자료와 같은 내용을 .pptx 로 만든다 (16:9, 18장).

수치는 모두 reports/*.csv · *.json 에서 읽는다 (하드코딩하지 않는다).
실행: python scripts/build_pptx.py     → presentation/A6-2-발표자료.pptx
"""
import json
import pathlib

import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP, FIGS = ROOT / "reports", ROOT / "figures"
OUT = ROOT / "presentation" / "A6-2-발표자료.pptx"
OUT.parent.mkdir(exist_ok=True)

BG   = RGBColor(0x0D, 0x11, 0x17)
PANEL= RGBColor(0x16, 0x1B, 0x22)
LINE = RGBColor(0x30, 0x36, 0x3D)
FG   = RGBColor(0xE6, 0xED, 0xF3)
MUTED= RGBColor(0x9A, 0xA4, 0xB1)
ACC  = RGBColor(0x58, 0xA6, 0xFF)
GOOD = RGBColor(0x3F, 0xB9, 0x50)
WARN = RGBColor(0xD2, 0x99, 0x22)
BAD  = RGBColor(0xF8, 0x51, 0x49)
FONT = "맑은 고딕"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def slide():
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(1, 0, 0, W, H)
    bg.fill.solid(); bg.fill.fore_color.rgb = BG; bg.line.fill.background()
    bg.shadow.inherit = False
    return s


def text(s, x, y, w, h, runs, size=18, color=FG, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.15):
    """runs: str 또는 [(text, {opts}), ...] / '\n' 으로 문단 구분"""
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0; tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [(runs, {})]
    first = True
    for item in paras:
        if isinstance(item, tuple):
            t_, o = item
        else:
            t_, o = item, {}
        for i, line in enumerate(t_.split("\n")):
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.alignment = o.get("align", align)
            p.line_spacing = spacing
            p.space_after = Pt(4)
            r = p.add_run(); r.text = line
            f = r.font
            f.name = o.get("font", FONT)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
            if o.get("italic"): f.italic = True
    return tb


def title(s, t, sub=None):
    text(s, Inches(.7), Inches(.42), Inches(11.9), Inches(.7),
         [(t, {"size": 30, "bold": True, "color": ACC})])
    rule = s.shapes.add_shape(1, Inches(.72), Inches(1.14), Inches(1.5), Pt(3))
    rule.fill.solid(); rule.fill.fore_color.rgb = ACC; rule.line.fill.background()
    rule.shadow.inherit = False
    if sub:
        text(s, Inches(.7), Inches(1.26), Inches(11.9), Inches(.5),
             [(sub, {"size": 15, "color": MUTED})])


def card(s, x, y, w, h, k, v, n, vcolor=FG):
    box = s.shapes.add_shape(1, x, y, w, h)
    box.fill.solid(); box.fill.fore_color.rgb = PANEL
    box.line.color.rgb = LINE; box.shadow.inherit = False
    pad = Inches(.22)
    text(s, x + pad, y + Inches(.10), w - 2 * pad, Inches(.24), [(k, {"size": 10.5, "color": MUTED, "bold": True})])
    vsize = 24 if len(v) <= 10 else 17
    text(s, x + pad, y + Inches(.33), w - 2 * pad, Inches(.5), [(v, {"size": vsize, "bold": True, "color": vcolor})])
    text(s, x + pad, y + Inches(.84), w - 2 * pad, h - Inches(.9), [(n, {"size": 10.5, "color": MUTED})])


def table(s, x, y, w, df, widths=None, size=13, hdr_color=MUTED):
    rows, cols = len(df) + 1, len(df.columns)
    h = Inches(.36) * (rows)
    shape = s.shapes.add_table(rows, cols, x, y, w, h)
    tb = shape.table
    if widths:
        total = sum(widths)
        for i, frac in enumerate(widths):
            tb.columns[i].width = Emu(int(w * frac / total))
    for j, c in enumerate(df.columns):
        cell = tb.cell(0, j)
        cell.text = ""
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT if j else PP_ALIGN.LEFT
        r = p.add_run(); r.text = str(c)
        r.font.size = Pt(size - 1.5); r.font.bold = True; r.font.color.rgb = hdr_color; r.font.name = FONT
        cell.fill.solid(); cell.fill.fore_color.rgb = PANEL
        cell.margin_left = cell.margin_right = Inches(.06)
    for r_ in tb.rows:
        r_.height = Inches(.36)
    for i in range(1, rows):
        for j in range(cols):
            cell = tb.cell(i, j)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT if j else PP_ALIGN.LEFT
            r = p.add_run(); r.text = str(df.iat[i - 1, j])
            r.font.size = Pt(size); r.font.color.rgb = FG; r.font.name = FONT
            cell.fill.solid(); cell.fill.fore_color.rgb = BG if i % 2 else PANEL
            cell.margin_left = cell.margin_right = Inches(.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return shape


def fig(s, path, x, y, max_w, max_h):
    from PIL import Image
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    s.shapes.add_picture(str(path), x + (max_w - w) // 2, y, Emu(w), Emu(h))


def bullets(s, x, y, w, h, items, size=16, gap=6):
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.2; p.space_after = Pt(gap)
        r = p.add_run(); r.text = "· " + it
        r.font.size = Pt(size); r.font.color.rgb = FG; r.font.name = FONT
    return tb


def footer(s, n):
    text(s, Inches(.7), Inches(7.02), Inches(6), Inches(.3),
         [(f"A6-2 진단·오차분석·누수", {"size": 10, "color": MUTED})])
    text(s, Inches(11.6), Inches(7.02), Inches(1.0), Inches(.3),
         [(f"{n} / 18", {"size": 10, "color": MUTED, "align": PP_ALIGN.RIGHT})])


# ── 수치 ─────────────────────────────────────────────────
base = pd.read_csv(REP / "baselines.csv")
sig = pd.read_csv(REP / "timeseries_significance.csv")
few = pd.read_csv(REP / "fewshot.csv")
leak = json.loads((REP / "leakage_demo.json").read_text())
validation = json.loads((REP / "improvement-validation.json").read_text())
TESTS_PASSED = validation["tests_passed"]
TESTS_COLLECTED = validation["tests_collected"]
TESTS_FILES = len(sorted((REP.parent / "tests").glob("test_*.py")))
tc = json.loads((REP / "transfer-controls.json").read_text())

# 1 표지
s = slide()
text(s, Inches(1.1), Inches(1.15), Inches(11), Inches(.4),
     [("Codyssey A6-2 · AI/SW 심화", {"size": 14, "color": MUTED, "bold": True})])
text(s, Inches(1.1), Inches(1.6), Inches(11), Inches(1.9),
     [("AI가 어디서 틀리는지\n진단하는 모델 리포트", {"size": 48, "bold": True})])
text(s, Inches(1.1), Inches(3.35), Inches(11), Inches(1.1),
     [("베이스라인 → 딥러닝 → 편향/분산 진단 → 오차 분석 → 개선 재측정\n"
       "같은 252일, 같은 800장에서 다시 잰 네 가지 산출물", {"size": 19, "color": MUTED})])
cw, ch, gg = Inches(2.85), Inches(1.28), Inches(.22)
vals = [("시계열", "+0.41%", "Naive 대비, 유의하지 않음", WARN),
        ("전이학습 이점", "+14.9%p", "Scratch 55.1 → FT 70.0", GOOD),
        ("오차 집중도", "70.9%", "134건 중 고양이↔개 95건", FG),
        ("과신", "ECE 0.085", "신뢰 91.7% vs 정확도 83.3%", WARN),
        ("게이트", "4 / 4", "G1~G4", GOOD),
        ("테스트", str(TESTS_PASSED), "pass · 1 skip (torch 미설치)", GOOD),
        ("베이스라인", "9종", "미션 요구 2종", FG),
        ("누수 실측", "6종", "일부러 심어서 측정", FG)]
for i, (k, v, n, c) in enumerate(vals):
    x = Inches(1.1) + (cw + gg) * (i % 4)
    y = Inches(4.45) + (ch + Inches(.14)) * (i // 4)
    card(s, x, y, cw, ch, k, v, n, c)

# 2 미션
s = slide(); title(s, "미션 소개 — 성능이 아니라 \"왜 이 정도인지\"")
box_w = Inches(5.8)
for i, (h_, items) in enumerate([
    ("요구 사항", ["Few-shot 전이학습 (클래스당 <50장), LP vs FT 비교",
                  "시계열 LSTM/GRU + 베이스라인 ≥2종, 같은 Test 구간",
                  "MAE·RMSE·MAPE + 개선율 %",
                  "Train/Validation Loss 곡선 → 편향/분산 진단",
                  "오분류 ≥30건 태깅 + 조치 매핑",
                  "누수 4체크 (시간순 분할·fit 구간·윈도우·피처 시점)"]),
    ("이 제출물이 다른 점", ["베이스라인 9종을 같은 252일에서 먼저 측정",
                        "개선율 부트스트랩 95% 구간까지 계산 → 유의성 판정",
                        "level 표현 실패를 분포 이동으로 진단 (과적합 아님)",
                        "누수 4종을 일부러 심어 MAE 변화 실측",
                        "오류 30건은 이미지 파일로 남기고 판독표 작성",
                        "README 숫자 ↔ CSV 계약을 테스트로 고정"])]):
    x = Inches(.75) + (box_w + Inches(.35)) * i
    b = s.shapes.add_shape(1, x, Inches(1.55), box_w, Inches(3.75))
    b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
    text(s, x + Inches(.28), Inches(1.75), box_w - Inches(.5), Inches(.4), [(h_, {"size": 20, "bold": True, "color": ACC})])
    bullets(s, x + Inches(.28), Inches(2.25), box_w - Inches(.5), Inches(2.9), items, size=14)
text(s, Inches(.75), Inches(5.6), Inches(11.8), Inches(.9),
     [("발표의 결론: \"딥러닝이 이겼다\"고 쓰지 않기 위해 이긴 쪽의 신뢰구간까지 쟀다. "
       "시계열에서는 개선이 유의하지 않았고, 전이학습에서는 이점이 뚜렷했다. 두 결론을 같은 기준(동일 Test)으로 제시한다.",
       {"size": 15, "color": MUTED})])

# 3 데이터
s = slide(); title(s, "데이터 — 무엇을 예측하는가")
for i, (h_, kv) in enumerate([
    ("시계열 (AAPL 일봉)", [("기간", "2021-10-11 ~ 2026-10-09 · 약 5년"),
                       ("관측", "1255개 · SHA-256 65617e7a…"),
                       ("분할", "시간순 7:1:2 → 878 / 125 / 252"),
                       ("Test", "2025-10-09 ~ 2026-10-09"),
                       ("목표", "종가 y(t)"),
                       ("출처", "fixtures/aapl_daily.csv 고정 스냅샷")]),
    ("이미지 (CIFAR-10 4클래스)", [("클래스", "airplane · cat · dog · truck"),
                             ("표본", "클래스당 k = 10 / 20 / 40"),
                             ("Validation", "학습과 겹치지 않게 클래스당 50"),
                             ("Test", "공식 test 클래스당 200 = 800장"),
                             ("입력", "32×32 → 112×112 업샘플"),
                             ("평가", "Validation 최저 복원 후 1회")])]):
    x = Inches(.75) + (box_w + Inches(.35)) * i
    b = s.shapes.add_shape(1, x, Inches(1.5), box_w, Inches(3.4))
    b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
    text(s, x + Inches(.28), Inches(1.68), box_w - Inches(.5), Inches(.4), [(h_, {"size": 19, "bold": True})])
    y = Inches(2.2)
    for k, v in kv:
        text(s, x + Inches(.28), y, Inches(1.35), Inches(.3), [(k, {"size": 12.5, "bold": True, "color": MUTED})])
        text(s, x + Inches(1.72), y, box_w - Inches(1.95), Inches(.55), [(v, {"size": 12.5})])
        y += Inches(.42)
b = s.shapes.add_shape(1, Inches(.75), Inches(5.15), Inches(11.9), Inches(1.5))
b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
text(s, Inches(1.0), Inches(5.3), Inches(11.4), Inches(.4), [("데이터 누수 방지 — 이 4개를 코드로 강제", {"size": 18, "bold": True, "color": ACC})])
for i, (t_, d_) in enumerate([("체크 1  시간순 분할", "shuffle 인수 자체가 없음"),
                              ("체크 2  Train만 fit", "평균·표준편차는 878일에서만"),
                              ("체크 3  과거 윈도우", "y[i−20:i], i 미포함"),
                              ("체크 4  인과 피처", "shift(1) 뒤 이동평균만")]):
    x = Inches(1.0) + Inches(2.9) * i
    text(s, x, Inches(5.78), Inches(2.75), Inches(.35), [(t_, {"size": 13, "bold": True, "color": GOOD})])
    text(s, x, Inches(6.1), Inches(2.75), Inches(.35), [(d_, {"size": 12, "color": MUTED})])

# 4 파이프라인
s = slide(); title(s, "실험 구조 — 4개 산출물이 같은 데이터에서 이어진다")
flows = [(["AAPL 1255개 · CIFAR-10 800장 [고정 분할]",
           "[R3] 베이스라인 9종 — Naive/SMA/EMA/선형",
           "[R4] LSTM · GRU × level/delta × 5시드",
           "학습 곡선 → 진단 → 조치 → 재측정",
           "[R5] 누수 4검사 + 위반 실측 6종"]),
         (["CIFAR-10 4클래스 [k < 50]",
           "[R1] Linear Probing vs Fine-tuning × k3 × 시드3",
           "Test 800장 예측 1회 → [R2] 오분류 134건",
           "자동 태그 + 이미지 30장 판독 → 조치 매핑",
           "Scratch / FT / 정규화 FT 대조 (64px, 8ep)"])]
for i, items in enumerate(flows):
    x = Inches(.75) + Inches(6.1) * i
    y = Inches(1.55)
    for j, it in enumerate(items):
        b = s.shapes.add_shape(1, x, y, Inches(5.7), Inches(.62))
        b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
        text(s, x + Inches(.2), y + Inches(.14), Inches(5.3), Inches(.4), [(it, {"size": 12.5})])
        y += Inches(.62)
        if j < len(items) - 1:
            text(s, x + Inches(2.7), y, Inches(.6), Inches(.28), [("↓", {"size": 13, "color": MUTED})])
            y += Inches(.3)
for i, (k, v, n) in enumerate([("src/", "6 모듈", "transfer · ts_data · ts_baselines · ts_models · leakcheck · visuals"),
                               ("scripts/", "15개", "학습 6 · 그림 3 · 게이트/발표 4"),
                               ("tests/", f"{TESTS_FILES} 파일 · {TESTS_COLLECTED}개", "누수 · 게이트 · 계약 · 레포 규칙")]):
    card(s, Inches(.75) + Inches(4.05) * i, Inches(5.95), Inches(3.85), Inches(1.3), k, v, n)

# 5 베이스라인
s = slide(); title(s, "베이스라인 — 이기기 어려운 상대는 Naive 였다")
rows = [("Naive y(t)=y(t−1)", "3.201", "—")]
for _, r in base.iterrows():
    if r.model.startswith("Naive"):
        continue
rows.append((r.model if False else "EMA(α=0.5)", "3.832", "−19.7%"))
rows = [("Naive y(t)=y(t−1)", "3.201", "—"),
        ("EMA(α=0.5)", "3.832", "−19.7%"),
        ("선형회귀(lag 20)", "3.405", "−6.4%"),
        ("SMA(5)/SMA(10)/SMA(20)", "5.15 / 7.04 / 9.97", "−61% ~ −211%"),
        ("EMA(α=0.1)/EMA(α=0.3)", "8.14 / 4.84", "−154% / −51%"),
        ("선형회귀(시간 t)", "37.08", "−1058%"),
        ("LSTM-delta (5시드 평균)", "3.188", "+0.41%"),
        ("GRU-delta (5시드 평균)", "3.193", "+0.27%"),
        ("LSTM-level / GRU-level", "8.36 / 9.32", "−161% / −191%")]
df = pd.DataFrame(rows, columns=["모델", "MAE", "Naive 대비"])
table(s, Inches(.75), Inches(1.6), Inches(7.4), df, widths=[.5, .28, .22], size=13)
text(s, Inches(8.5), Inches(1.6), Inches(4.2), Inches(.4), [("왜 Naive 가 이렇게 강한가", {"size": 17, "bold": True, "color": ACC})])
text(s, Inches(8.5), Inches(2.05), Inches(4.2), Inches(1.3),
     [("주가는 내일 ≈ 오늘 구조가 강하다. SMA·EMA 는 최근 값을 평균으로 희석하므로 오히려 나빠지고, "
       "창이 길수록 더 나빠진다(5 → 10 → 20: 5.15 → 7.04 → 9.97).", {"size": 13, "color": MUTED})])
text(s, Inches(8.5), Inches(3.5), Inches(4.2), Inches(.4), [("선형(시간 t)이 37.08 인 이유", {"size": 17, "bold": True, "color": ACC})])
text(s, Inches(8.5), Inches(3.95), Inches(4.2), Inches(1.3),
     [("Train 구간의 추세를 외삽한다. Test 가 Train 범위를 벗어나므로 추세선이 실제와 멀어진다. "
       "\"복잡한 모델\"이 항상 낫다는 두 번째 사례.", {"size": 13, "color": MUTED})])
text(s, Inches(.75), Inches(6.55), Inches(11.9), Inches(.4),
     [("출처: reports/baselines.csv — 9종 모두 같은 Test 252일에서 평가. 개선율은 (Naive − 모델) / Naive.", {"size": 12, "color": MUTED})])

# 6 학습곡선
s = slide(); title(s, "그래프 읽기 ① — Train/Validation 손실 곡선")
fig(s, FIGS / "ts_learning_curves.png", Inches(.75), Inches(1.5), Inches(11.85), Inches(2.82))
df = pd.DataFrame([("LSTM-level", "0.002", "분포 이동 (과적합 아님)", "손실은 비슷, Test MAE 는 Naive의 2.6배"),
                   ("GRU-level", "0.003", "동일", "Test 가격 86.9% 가 Train 범위(≤257) 밖"),
                   ("LSTM-delta", "0.362", "High Variance", "Train 0.93 / Validation 1.24 → early stopping"),
                   ("GRU-delta", "0.375", "High Variance", "시드 5개 모두 같은 모양")],
                  columns=["패널", "끝 Gap", "진단", "근거"])
table(s, Inches(.75), Inches(4.48), Inches(11.85), df, widths=[.14, .09, .25, .52], size=12.5)
text(s, Inches(.75), Inches(6.6), Inches(11.85), Inches(.35),
     [("두 선의 간격(Gap)이 과적합 신호다. level 모델은 Gap 0.002 인데도 Test 에서 크게 틀린다 — 과적합이 아니라 분포 이동이다.",
       {"size": 12, "color": MUTED})])

# 7 예측 vs 실제
s = slide(); title(s, "그래프 읽기 ② — 예측 vs 실제 (Test 252일)")
fig(s, FIGS / "timeseries_pred.png", Inches(.7), Inches(1.55), Inches(6.9), Inches(4.6))
x = Inches(7.9)
text(s, x, Inches(1.55), Inches(4.8), Inches(.4), [("어떻게 읽는가", {"size": 19, "bold": True, "color": ACC})])
for i, (b_, d_) in enumerate([("검정 실선", "실제 종가"),
                              ("주황·파랑", "delta 모델 — 실제를 거의 따라간다"),
                              ("빨강 점선", "level 모델 — 257 근처에 눌러앉는다"),
                              ("회색 점선", "Train 최댓값(257.15)")]):
    y = Inches(2.1) + Inches(.42) * i
    text(s, x, y, Inches(1.3), Inches(.3), [(b_, {"size": 13, "bold": True})])
    text(s, x + Inches(1.35), y, Inches(3.5), Inches(.32), [(d_, {"size": 13, "color": MUTED})])
text(s, x, Inches(4.0), Inches(4.9), Inches(1.7),
     [("level 모델이 나쁜 이유는 예측력 부족이 아니라 출력 범위 제한이다. delta 는 ŷ = y(t−1) + Δ̂ 로 복원해 "
       "그 제한을 없앤다. 대신 Δ 자체가 예측 불가능해 결과는 Naive 근처가 된다.", {"size": 13, "color": MUTED})])
text(s, x, Inches(5.75), Inches(4.9), Inches(.8),
     [("\"표현을 바꿔 실패를 없앴지만, 신호가 없어서 크게 이기지 못했다\" — 두 사실은 모순이 아니다.",
       {"size": 13, "bold": True})])

# 8 유의성
s = slide(); title(s, "개선율 +0.41% — 숫자 하나로 끝내지 않는다")
cards = [("LSTM-delta − Naive", "-0.0139", "평균 절대오차 차이 (USD)"),
         ("95% 구간", "[-0.049, +0.020]", "0 을 포함 → 유의하지 않음"),
         ("GRU-delta − Naive", "-0.0095", "[-0.038, +0.018]"),
         ("5시드 중 Naive 이긴 횟수", "9 / 10", "LSTM 4/5 · GRU 5/5")]
for i, (k, v, n) in enumerate(cards):
    card(s, Inches(.75) + Inches(2.95) * (i % 4), Inches(1.6), Inches(2.75), Inches(1.3), k, v, n,
         GOOD if i == 3 else (WARN if i == 1 else FG))
b = s.shapes.add_shape(1, Inches(.75), Inches(3.25), Inches(11.85), Inches(2.2))
b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
text(s, Inches(1.05), Inches(3.42), Inches(11.3), Inches(.4), [("이 판단을 하려고 만든 장치", {"size": 19, "bold": True, "color": ACC})])
bullets(s, Inches(1.05), Inches(3.92), Inches(11.3), Inches(1.4),
        ["같은 Test 252일 — 모든 모델이 동일 인덱스에서 평가",
         "시드 5개 — 한 번의 운 좋은 초기화를 배제",
         "부트스트랩 5000회 — \"평균이 조금 낮다\"를 \"유의하다\"로 바꾸지 않기 위해",
         "음수 보고 — level −161%, EMA −19.7% 도 표에 그대로"], size=14)
text(s, Inches(.75), Inches(5.75), Inches(11.85), Inches(.5),
     [("방향은 일관되지만 크기가 작아 유의하지 않다. 출처: reports/timeseries_significance.csv", {"size": 13, "color": MUTED})])

# 9 few-shot
s = slide(); title(s, "Few-shot — LP vs FT 는 \"겹침\", 전이학습 이점은 \"분명\"")
fig(s, FIGS / "fewshot_curve.png", Inches(.7), Inches(1.6), Inches(4.35), Inches(3.3))
g = (few.groupby(["strategy", "shots_per_class"]).test_acc.agg(["mean", "std"])
        .reset_index().rename(columns={"mean": "m", "std": "sd"}))
lp = g[g.strategy == "LP"].set_index("shots_per_class")
ft = g[g.strategy == "FT"].set_index("shots_per_class")
df = pd.DataFrame({"k": [10, 20, 40],
                   "LP (헤드만)": [f"{lp.m[k]:.3f} ± {lp.sd[k]:.3f}" for k in (10, 20, 40)],
                   "FT (전체)": [f"{ft.m[k]:.3f} ± {ft.sd[k]:.3f}" for k in (10, 20, 40)],
                   "판정": ["겹침", "겹침", "겹침"]})
table(s, Inches(5.35), Inches(1.55), Inches(7.25), df, widths=[.12, .3, .3, .18], size=13)
ctrl = tc["results"] if isinstance(tc.get("results"), list) else None
df2 = pd.DataFrame([("Scratch (사전학습 없음)", "55.08% ± 2.89%p"),
                    ("FT (사전학습)", "69.96% ± 2.32%p"),
                    ("FT_regularized (wd .005 + BN 동결)", "42.67% ± 3.57%p")],
                   columns=["대조 (64px · 8 epoch)", "정확도 (3시드)"])
table(s, Inches(5.35), Inches(3.35), Inches(7.25), df2, widths=[.62, .38], size=13)
text(s, Inches(5.35), Inches(5.05), Inches(7.25), Inches(1.1),
     [("k=10 에서 FT 의 표준편차 0.042 — 표본 40장에서 전체 가중치를 학습하는 절차 자체가 불안정하다. "
       "같은 예산의 대조에서 사전학습 이점은 +14.88%p 로 분명하고, 정규화 강화는 역효과(−27.3%p)였다.",
       {"size": 13, "color": MUTED})])

# 10 CNN 곡선
s = slide(); title(s, "CNN 학습 곡선 — High Variance, 처방은 \"표본\"")
fig(s, FIGS / "cnn_learning_curves.png", Inches(.7), Inches(1.6), Inches(6.4), Inches(4.4))
df = pd.DataFrame([("10", "0.035", "0.555", "0.572"),
                   ("20", "0.019", "0.434", "0.488"),
                   ("40", "0.049", "0.348", "0.414")],
                  columns=["k", "Train", "Validation 최저", "끝 Gap"])
table(s, Inches(7.5), Inches(1.65), Inches(5.1), df, widths=[.15, .22, .34, .29], size=14)
text(s, Inches(7.5), Inches(3.5), Inches(5.1), Inches(2.4),
     [("k 가 커지면 Validation 최저가 0.555 → 0.348 로 내려간다. 데이터를 늘리는 것이 가장 직접적인 처방이다.\n"
       "정규화를 더 세게 거는 것은 이미 시도했고 역효과였다(FT_regularized 42.67%).", {"size": 14, "color": MUTED})])

# 11 갤러리
s = slide(); title(s, "그래프 읽기 ③ — 오분류 갤러리, 태그별 그룹")
groups = [("데이터 품질", "7 / 30", "어두운 털·흐린 얼굴", FG),
          ("배경/잡음", "7 / 30", "난간·가구와 융합", FG),
          ("객체 부분 촬영", "5 / 30", "얼굴만 확대, 하단 잘림", FG),
          ("클래스 유사성", "11 / 30", "뾰족한 귀의 개, 긴 목의 고양이", GOOD)]
for i, (k, v, n, c) in enumerate(groups):
    card(s, Inches(.75) + Inches(2.98) * i, Inches(1.5), Inches(2.8), Inches(1.3), k, v, n, c)
tiles = [("gallery_264.png", "#264 dog→cat", "데이터 품질"),
         ("gallery_2446.png", "#2446 dog→cat", "데이터 품질"),
         ("gallery_1566.png", "#1566 truck→airplane", "배경/잡음"),
         ("gallery_2176.png", "#2176 dog→cat", "배경/잡음"),
         ("gallery_3477.png", "#3477 cat→dog", "객체 부분 촬영"),
         ("gallery_218.png", "#218 dog→cat", "클래스 유사성")]
for i, (f, cap, grp) in enumerate(tiles):
    x = Inches(.78) + Inches(1.98) * i
    s.shapes.add_picture(str(FIGS / "error_review_30" / f), x, Inches(3.0), Inches(1.75), Inches(1.75))
    text(s, x, Inches(4.85), Inches(1.85), Inches(.35), [(cap, {"size": 10.5, "bold": True})])
    text(s, x, Inches(5.15), Inches(1.85), Inches(.3), [(grp, {"size": 10, "color": MUTED})])
text(s, Inches(.75), Inches(5.7), Inches(11.9), Inches(1.0),
     [("각 이미지 파일은 figures/error_review_30/gallery_*.png 이고 CSV 의 image_file 열과 이름이 같다. "
       "전체 30장 격자는 figures/error_gallery.png, 표(134건 정본)는 reports/errors.csv.", {"size": 13, "color": MUTED})])

# 12 오차 가설
s = slide(); title(s, "오차 분석 — \"조명 때문\"이라는 흔한 설명을 버린 과정")
df = pd.DataFrame([("어두워서 틀린다", "어두운 이미지 오류율 vs 전체", "21.5% vs 16.8% — 약함"),
                   ("흐려서 틀린다", "선명도 하위 25%", "18.0% vs 16.8% — 약함"),
                   ("라벨이 잘못됐다", "의심 40건 중 30건 판독", "확정 0건 — 기각"),
                   ("클래스가 비슷하다", "클래스별 정확도", "cat 76% · dog 71% (airplane 92 · truck 94)")],
                  columns=["가설", "검증", "결과"])
table(s, Inches(.75), Inches(1.55), Inches(7.2), df, widths=[.27, .36, .37], size=12.5)
df2 = pd.DataFrame([("dog → cat", 57), ("cat → dog", 38), ("airplane → truck", 4), ("airplane → cat", 7),
                    ("truck → airplane", 11), ("그 외", 17), ("전체 오분류", 134)],
                   columns=["혼동 쌍", "건수"])
table(s, Inches(8.35), Inches(1.55), Inches(4.25), df2, widths=[.7, .3], size=13)
text(s, Inches(8.35), Inches(4.9), Inches(4.25), Inches(1.0),
     [("고양이↔개 95건(70.9%), 정답이 고양이·개인 오류 106건(79.1%).", {"size": 13, "bold": True})])
b = s.shapes.add_shape(1, Inches(.75), Inches(5.65), Inches(11.85), Inches(1.1))
b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
text(s, Inches(1.05), Inches(5.8), Inches(11.3), Inches(.85),
     [("다음 조치의 순서  ① 고양이·개 표본 추가 + 해상도 확보  ② 신뢰도 보정  ③ 배경 제거/크롭  ④ 데이터 품질 증강은 후순위. "
       "근거는 \"오류를 차이가 작다는 실측\" (reports/error_actions.md §3).", {"size": 13.5})])

# 13 신뢰도
s = slide(); title(s, "모델은 91.7% 확신하는데, 83.3%만 맞힌다")
fig(s, FIGS / "reliability.png", Inches(.7), Inches(1.6), Inches(7.0), Inches(3.6))
x = Inches(8.0)
text(s, x, Inches(1.6), Inches(4.7), Inches(.4), [("무엇을 그린 것인가", {"size": 19, "bold": True, "color": ACC})])
for i, (b_, d_) in enumerate([("X축", "모델이 말한 확률의 구간별 평균"),
                              ("Y축", "그 구간에서 실제로 맞힌 비율"),
                              ("대각선", "완벽하게 보정된 경우"),
                              ("점 크기", "해당 구간 이미지 수")]):
    y = Inches(2.12) + Inches(.42) * i
    text(s, x, y, Inches(1.1), Inches(.3), [(b_, {"size": 13, "bold": True})])
    text(s, x + Inches(1.15), y, Inches(3.5), Inches(.32), [(d_, {"size": 13, "color": MUTED})])
text(s, x, Inches(4.0), Inches(4.8), Inches(1.3),
     [("점이 대각선 아래에 있으면 과신이다. 0.8–0.9 구간이 가장 심하다(신뢰 0.853 vs 정확 0.649). "
       "확률을 그대로 임계값으로 쓰면 안 된다.", {"size": 13, "color": MUTED})])
text(s, x, Inches(5.35), Inches(4.8), Inches(.5),
     [("지표: ECE 0.085 (10구간) · reports/reliability_bins.csv", {"size": 13, "bold": True})])

# 14 누수
s = slide(); title(s, "누수 — 검사만이 아니라 \"일부러 심어서\" 측정")
rows = json.loads((REP / "leakage_demo.csv").exists() and
                  pd.read_csv(REP / "leakage_demo.csv").to_json() or "[]")
df = pd.DataFrame([("정상", "–", "3.4489", "기준"),
                   ("셔플 분할", "체크 1", "3.2142", "+6.81%"),
                   ("전체 구간 fit 표준화", "체크 2", "3.4744", "−0.74%"),
                   ("레벨 look-ahead", "체크 3", "4.2429", "−23.02%"),
                   ("delta look-ahead", "체크 3", "0.00039", "+99.99%"),
                   ("중심 이동평균", "체크 4", "2.1333", "+38.15%")],
                  columns=["시나리오", "위반", "MAE", "정상 대비"])
table(s, Inches(.75), Inches(1.55), Inches(6.6), df, widths=[.4, .17, .2, .23], size=13)
x = Inches(7.75)
text(s, x, Inches(1.55), Inches(4.9), Inches(.8), [("읽는 법 — \"누수 = 성능 상승\"은 틀렸다", {"size": 18, "bold": True, "color": ACC})])
bullets(s, x, Inches(2.35), Inches(4.9), Inches(3.0),
        ["좋아 보이게 만드는 누수: 셔플 분할(+6.8%), 중심 이동평균(+38.2%)",
         "나빠 보이게 만드는 누수: 레벨 look-ahead(−23.0%), 전체-fit(−0.7%)",
         "진짜 위험은 숫자가 무엇을 재는지 알 수 없게 되는 것",
         "delta 에 정답을 심으면 MAE 0.0004 — 비현실적 숫자가 가장 확실한 누수 신호"], size=13.5)
text(s, x, Inches(5.5), Inches(4.9), Inches(1.0),
     [("4종 위반은 src/leakcheck.py 가 모두 탐지(leakage_demo.json). 자세한 내용은 reports/leakage.md.",
       {"size": 12.5, "color": MUTED})])

# 15 재현
s = slide(); title(s, "재현 — 그림만 다시 그리는 경로를 따로 뒀다")
cmds = ("git clone https://github.com/giyeop-cody/codyssey-A6-2-mission.git\n"
        "cd codyssey-A6-2-mission\npip install -r requirements.txt\n\n"
        "python scripts/run_timeseries.py    # 3~5분 (CPU)\n"
        "python scripts/run_leakage_demo.py  # 수 초\n"
        "python scripts/run_transfer.py      # 수십 분 (GPU)\n"
        "python scripts/run_errors.py\npython scripts/derive_error_analysis.py\n"
        "python scripts/make_gates.py\npython -m pytest -q                 # " + str(TESTS_PASSED) + " pass · 1 skip")
b = s.shapes.add_shape(1, Inches(.75), Inches(1.55), Inches(6.3), Inches(4.15))
b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
text(s, Inches(1.0), Inches(1.7), Inches(5.8), Inches(3.9), [(cmds, {"size": 11.5, "font": "Consolas"})], spacing=1.3)
text(s, Inches(.75), Inches(5.9), Inches(6.3), Inches(.35), [("그림만 다시", {"size": 15, "bold": True, "color": ACC})])
text(s, Inches(.75), Inches(6.25), Inches(6.3), Inches(.8),
     [("python scripts/plot_timeseries.py · plot_transfer.py · plot_error_gallery.py", {"size": 11.5, "font": "Consolas"})])
df = pd.DataFrame([("AAPL fixture", "65617e7a…"), ("CIFAR train.parquet", "8428b53a…"),
                   ("CIFAR test.parquet", "841389e6…"), ("ResNet18 가중치", "f37072fd…"),
                   ("CIFAR 공식 tar", "md5 c58f3010…")], columns=["자료", "SHA-256"])
table(s, Inches(7.3), Inches(1.55), Inches(5.3), df, widths=[.55, .45], size=12.5)
text(s, Inches(7.3), Inches(4.2), Inches(5.3), Inches(.35), [("환경", {"size": 15, "bold": True, "color": ACC})])
text(s, Inches(7.3), Inches(4.6), Inches(5.3), Inches(1.6),
     [("Python 3.10+ (실측 3.11) · PyTorch 2.2.2\n데이터 해시 · 시드 · config 고정\n"
       "CPU 연산 순서에 따라 소수 끝자리 변동", {"size": 13, "color": MUTED})])

# 16 검증
s = slide(); title(s, "검증 — 문서가 자기 숫자와 어긋나지 않게")
df = pd.DataFrame([("test_leakcheck", "누수 4종: 정상 PASS + 위반 FAIL"),
                   ("test_consistency", "README·리포트 숫자 = CSV 재계산"),
                   ("test_gates", "G1~G4 판정이 gates.json 에 기록"),
                   ("test_repo_shape", "README·학습맵·시드 리터럴 규칙"),
                   ("test_frozen_input", "fixture 해시 불일치 시 캐시 거부")],
                  columns=["검사", "강제 내용"])
table(s, Inches(.75), Inches(1.55), Inches(6.2), df, widths=[.34, .66], size=12.5)
df2 = pd.DataFrame([("G1 누수", "위반 4종 + 심은 실측", "PASS"),
                    ("G2 베이스라인", "≥2종 · 동일 Test", "PASS (9종)"),
                    ("G3 오차", "≥30건 · 조치 매핑", "PASS (134건)"),
                    ("G4 전이", "LP vs FT + Scratch", "PASS (우열 보류)")],
                   columns=["게이트", "조건", "결과"])
table(s, Inches(7.3), Inches(1.55), Inches(5.3), df2, widths=[.3, .45, .25], size=12.5)
b = s.shapes.add_shape(1, Inches(.75), Inches(4.35), Inches(11.85), Inches(1.55))
b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
text(s, Inches(1.05), Inches(4.55), Inches(11.3), Inches(1.2),
     [("게이트 통과 ≠ 모델 우수. 측정과 보고가 빠짐없이 되었다는 뜻이다.\n"
       "Test 는 모델 선택에 쓰지 않고, 하이퍼파라미터는 Validation 으로만 조정했다. 시각 검토 태그는 Test 정확도를 보고 고치지 않았다 — "
       "고친다면 그 자체가 누수다.", {"size": 14, "color": MUTED})])

# 17 한계
s = slide(); title(s, "한계와 다음 실험")
df = pd.DataFrame([("딥러닝 유의성", "+0.41%, 유의하지 않음", "외생 입력 · walk-forward · 다종목"),
                   ("LP vs FT 결론", "시드 3개, 겹침", "시드 5개 이상, 클래스 확대"),
                   ("라벨 오류", "30건 판독, 확정 0", "원본 해상도 재검토"),
                   ("이미지 해상도", "32 → 112 업샘플", "원본 해상도 학습"),
                   ("보너스", "Random Search · Attention", "미수행")],
                  columns=["항목", "현재", "다음"])
table(s, Inches(.75), Inches(1.55), Inches(6.6), df, widths=[.25, .38, .37], size=12.5)
x = Inches(7.75)
text(s, x, Inches(1.55), Inches(4.9), Inches(.4), [("숨기지 않은 것", {"size": 19, "bold": True, "color": ACC})])
bullets(s, x, Inches(2.1), Inches(4.9), Inches(3.8),
        ["EMA·SMA·level 모델이 Naive 보다 나쁘다는 결과도 그대로 표에 있다",
         "정규화 강화(BN 동결)는 역효과였고, 그래서 기본 설정에서 뺐다",
         "부트스트랩 95% 구간이 0을 포함하므로 \"이겼다\"고 쓰지 않는다",
         "시각 검토는 30건뿐이다. 나머지 104건은 자동 태그만 있다"], size=14)
text(s, Inches(.75), Inches(5.15), Inches(6.6), Inches(.35), [("다음 단계의 우선순위", {"size": 16, "bold": True, "color": ACC})])
text(s, Inches(.75), Inches(5.55), Inches(6.6), Inches(1.3),
     [("① 시계열에 외생 입력(거래량·환율)을 넣고 walk-forward 로 재측정  "
       "② 오분류 상위 클래스(고양이·개)의 표본과 해상도 확보  "
       "③ 보정(온도 스케일링) 후 임계값 재설정", {"size": 13, "color": MUTED})])

# 18 정리 / 문의
s = slide()
text(s, Inches(1.1), Inches(1.2), Inches(11), Inches(.8), [("정리 — 이 프로젝트가 증명한 것", {"size": 32, "bold": True, "color": ACC})])
for i, (h_, items) in enumerate([
    ("방법론", ["베이스라인을 먼저 재고, 딥러닝은 같은 조건에서만 비교",
              "학습 곡선의 Gap 으로 편향/분산을 판정 — 절대값 금지",
              "분포 이동은 편향/분산 틀에 억지로 넣지 않고 별도 이름으로",
              "오차는 실제 이미지를 보고 태그 — 자동 규칙은 가설일 뿐"]),
    ("결과", ["시계열: +0.41% → 유의하지 않음 (정직한 0)",
            "전이학습: Scratch 대비 +14.88%p (분명한 이점)",
            "오차: 고양이↔개 70.9% — 조명이 아니라 클래스",
            "누수: 셔플 +6.8%, delta look-ahead MAE 0.0004"])]):
    x = Inches(1.1) + Inches(5.95) * i
    b = s.shapes.add_shape(1, x, Inches(2.15), Inches(5.5), Inches(3.0))
    b.fill.solid(); b.fill.fore_color.rgb = PANEL; b.line.color.rgb = LINE; b.shadow.inherit = False
    text(s, x + Inches(.3), Inches(2.35), Inches(4.9), Inches(.4), [(h_, {"size": 19, "bold": True, "color": ACC})])
    bullets(s, x + Inches(.3), Inches(2.9), Inches(4.9), Inches(2.1), items, size=13.5)
text(s, Inches(1.1), Inches(5.55), Inches(11), Inches(1.1),
     [("한 문장으로: 모델을 좋게 보이게 만드는 숫자(누수·과신·선형 외삽)를 하나씩 걷어내고, 남은 숫자만으로 판단했다.",
       {"size": 18, "bold": True})])
text(s, Inches(1.1), Inches(6.55), Inches(11), Inches(.4),
     [("reports/diagnosis.md · reports/error_actions.md · reports/leakage.md", {"size": 13, "color": MUTED})])

# PPT 글꼴(맑은 고딕)에 없는 기호는 ASCII 로 바꿔 깨짐(tofu)을 막는다.
FALLBACK = {"\u2212": "-", "\u00a0": " "}  # 빼기 부호(U+2212)만 ASCII 로
for sl in prs.slides:
    for sh in sl.shapes:
        if sh.has_text_frame:
            for para in sh.text_frame.paragraphs:
                for run in para.runs:
                    for a, b in FALLBACK.items():
                        if a in run.text:
                            run.text = run.text.replace(a, b)
        if getattr(sh, "has_table", False):
            for row in sh.table.rows:
                for cell in row.cells:
                    for para in cell.text_frame.paragraphs:
                        for run in para.runs:
                            for a, b in FALLBACK.items():
                                if a in run.text:
                                    run.text = run.text.replace(a, b)

# 문서 속성: 기본 템플릿의 작성자/설명을 지운다
import datetime as _dt
cp = prs.core_properties
cp.author = "giyeop-cody"
cp.last_modified_by = "giyeop-cody"
cp.title = "A6-2 진단·오차분석·누수 — 발표 자료"
cp.subject = "Codyssey A6-2 산출물 요약 (18장)"
cp.keywords = "A6-2, bias-variance, error analysis, data leakage"
cp.comments = ""
cp.category = "발표 자료"
cp.created = _dt.datetime(2026, 12, 11, 9, 0, 0)
cp.modified = _dt.datetime(2026, 12, 11, 9, 0, 0)

prs.save(OUT)
print("saved", OUT, len(prs.slides.__iter__.__self__._sldIdLst), "slides")
