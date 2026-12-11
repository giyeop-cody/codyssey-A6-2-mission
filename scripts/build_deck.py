"""index.html 발표 자료 생성.

슬라이드는 이 파일에 그대로 적혀 있고, CSS/JS 는 아래 상수에 들어 있다.
그림은 `figures/`, 링크는 저장소 상대 경로를 쓴다.

실행: python scripts/build_deck.py      (index.html 을 덮어쓴다)
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

# 슬라이드에 쓰는 테스트 수치는 reports/improvement-validation.json 한 곳에서 읽는다
import json as _json
_tests = _json.loads((ROOT / "reports" / "improvement-validation.json").read_text(encoding="utf-8"))
TESTS_PASSED = _tests.get("tests_passed", 0)
TESTS_COLLECTED = _tests.get("tests_collected", 0)
TESTS_FILES = len(sorted((ROOT / "tests").glob("test_*.py")))
CSS = """<style>
  :root{
    --bg:#0d1117; --panel:#161b22; --panel2:#1c2128; --line:#30363d;
    --fg:#e6edf3; --muted:#9aa4b1; --accent:#58a6ff;
    --good:#3fb950; --warn:#d29922; --bad:#f85149;
  }
  *{box-sizing:border-box; min-width:0}
  html,body{margin:0;padding:0;background:var(--bg);color:var(--fg)}
  body{
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Apple SD Gothic Neo","Malgun Gothic",sans-serif;
    line-height:1.62; -webkit-text-size-adjust:100%;
  }
  .deck{position:fixed; inset:0; overflow:hidden}
  .slide{
    position:absolute; inset:0; display:none;
    overflow-y:auto; overflow-x:hidden;
    padding:clamp(16px,3vw,40px) clamp(14px,4vw,56px) 76px;
    -webkit-overflow-scrolling:touch;
  }
  .slide.active{display:block}
  .wrap{max-width:1080px; margin:0 auto}

  h1{font-size:clamp(24px,3.2vw,44px); line-height:1.22; margin:0 0 .35em; font-weight:800; letter-spacing:-.01em}
  h2{font-size:clamp(19px,2.2vw,30px); margin:0 0 .55em; font-weight:800; color:var(--accent); line-height:1.25}
  h3{font-size:clamp(14px,1.25vw,18px); margin:0 0 .45em; font-weight:700}
  p,li{font-size:clamp(13px,1.15vw,17px); margin:.45em 0}
  ul,ol{padding-left:1.2em; margin:.5em 0}
  li{margin:.3em 0}
  .sub{color:var(--muted); font-size:clamp(12px,1.05vw,16px)}
  code{background:#21262d; padding:.1em .38em; border-radius:4px; font-size:.92em; color:#79c0ff; word-break:break-word}
  .good{color:var(--good)} .warn{color:var(--warn)} .bad{color:var(--bad)} .mute{color:var(--muted)}

  .grid{display:grid; gap:clamp(10px,1.3vw,18px)}
  .g2{grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}
  .g3{grid-template-columns:repeat(auto-fit,minmax(180px,1fr))}
  .g4{grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}
  .card{background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:clamp(10px,1.3vw,18px)}
  .card .k{font-size:clamp(10px,.9vw,12px); color:var(--muted); text-transform:uppercase; letter-spacing:.07em}
  .card .v{font-size:clamp(18px,2.2vw,32px); font-weight:800; line-height:1.15; margin:.1em 0}
  .card .n{font-size:clamp(11px,.95vw,14px); color:var(--muted)}

  /* 표: 넘침 방지 — 셀 줄바꿈 허용 + 컨테이너 스크롤 */
  .tbl{width:100%; overflow-x:auto; -webkit-overflow-scrolling:touch; margin:.5em 0}
  table{border-collapse:collapse; width:100%; font-size:clamp(11px,.95vw,14px)}
  th,td{border-bottom:1px solid var(--line); padding:.42em .55em; text-align:right; white-space:normal; word-break:keep-all}
  th{color:var(--muted); font-weight:600; border-bottom:2px solid var(--line); white-space:nowrap}
  th:first-child,td:first-child{text-align:left}
  tbody tr:hover{background:var(--panel2)}
  .hl td{background:rgba(88,166,255,.12)}

  /* 그림 */
  .figs{display:grid; gap:clamp(12px,1.6vw,20px); grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); margin:.6em 0}
  .fig{background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px; overflow:hidden}
  .fig img{display:block; width:100%; height:auto; border-radius:6px; background:#fff}
  .fig .t{font-size:clamp(11px,.95vw,13px); color:var(--accent); font-weight:700; margin:8px 0 4px}
  .fig .d{font-size:clamp(11px,.92vw,13px); color:var(--muted); line-height:1.55}

  /* 그림 해설 박스 */
  .explain{background:linear-gradient(180deg,#151b23,#12171e); border:1px solid var(--line); border-left:3px solid var(--accent); border-radius:8px; padding:clamp(10px,1.2vw,16px); margin:.6em 0}
  .explain h3{color:var(--accent); margin-bottom:.4em}
  .explain table{font-size:clamp(11px,.92vw,13.5px)}
  .explain th, .explain td{padding:.32em .5em}

  .kv{display:grid; grid-template-columns:auto 1fr; gap:.25em .8em; font-size:clamp(12px,1vw,15px)}
  .kv b{color:var(--muted); font-weight:600; white-space:nowrap}

  pre{background:#0b0f14; border:1px solid var(--line); border-radius:8px; padding:12px 14px; overflow-x:auto; margin:.5em 0}
  pre code{background:none; padding:0; color:#c9d1d9; font-size:clamp(10px,.88vw,13px); line-height:1.55; white-space:pre}

  .flow{display:flex; flex-direction:column; gap:5px; align-items:stretch; font-size:clamp(11px,.95vw,14px)}
  .flow .box{background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:.5em .8em; text-align:center}
  .flow .arrow{color:var(--muted); text-align:center; font-size:.9em}
  .row4{display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:6px}

  .tag{display:inline-block; font-size:clamp(9px,.8vw,11px); padding:.12em .5em; border-radius:99px; border:1px solid var(--line); color:var(--muted); margin-left:.4em; vertical-align:middle}
  .tag.ok{border-color:var(--good); color:var(--good)}
  .tag.no{border-color:var(--bad); color:var(--bad)}

  .center{text-align:center}

  footer{
    position:fixed; bottom:0; left:0; right:0; z-index:20;
    display:flex; justify-content:space-between; align-items:center; gap:10px;
    padding:7px clamp(10px,3vw,20px); font-size:11px; color:var(--muted);
    background:rgba(13,17,23,.94); border-top:1px solid var(--line);
    backdrop-filter:blur(6px);
  }
  footer .hint{opacity:.8}
  .prog{position:fixed; top:0; left:0; height:3px; background:var(--accent); transition:width .2s; z-index:21}

  @media (max-width:640px){
    .slide{padding-bottom:84px}
    table{font-size:11.5px}
    th,td{padding:.35em .4em}
    footer .hint{display:none}
  }
  @media print{
    html,body{background:#fff; color:#111}
    .deck{position:static; overflow:visible}
    .slide{position:static; display:block!important; overflow:visible; page-break-after:always; padding:14mm 12mm}
    .prog,footer{display:none}
    .card,.fig,.explain{background:#f7f8fa; border-color:#d0d7de}
    h2,.explain h3{color:#0b57d0}
    code{background:#eaeef2; color:#0a3069}
    pre{background:#f6f8fa}
    th,td{border-color:#d0d7de}
  }

  /* A6-2 전용: 오분류 갤러리 타일 */
  .gal{display:grid; grid-template-columns:repeat(6,1fr); gap:10px; margin:.9em 0 .3em}
  .gal figure{margin:0; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:8px; text-align:center}
  .gal img{width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:6px; image-rendering:pixelated; background:#fff; display:block}
  .gal figcaption{font-size:clamp(10px,.85vw,12px); margin-top:.35em; line-height:1.35}
  .gal figcaption .mute{display:block; font-size:.9em}
  @media (max-width:820px){ .gal{grid-template-columns:repeat(3,1fr)} }
  @media print{ .gal figure{background:#f7f8fa; border-color:#d0d7de} }
</style>"""
JS = """<script>
(function(){
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var prog = document.getElementById('prog');
  var num = document.getElementById('num');
  var i = 0;

  document.getElementById('tot').textContent = slides.length;

  function clamp(n){ return Math.max(0, Math.min(slides.length - 1, n)); }

  function show(n){
    i = clamp(n);
    for (var k = 0; k < slides.length; k++){
      if (k === i) slides[k].classList.add('active');
      else slides[k].classList.remove('active');
    }
    prog.style.width = ((i + 1) / slides.length * 100) + '%';
    num.textContent = i + 1;
    try { history.replaceState(null, '', '#' + (i + 1)); } catch(e){}
    slides[i].scrollTop = 0;
  }

  function fromHash(){
    var h = parseInt((location.hash || '').replace('#',''), 10);
    return isFinite(h) ? h - 1 : 0;
  }

  document.addEventListener('keydown', function(e){
    var k = e.key;
    if (['ArrowRight','ArrowDown','PageDown',' ','Enter'].indexOf(k) >= 0){ e.preventDefault(); show(i+1); }
    else if (['ArrowLeft','ArrowUp','PageUp','Backspace'].indexOf(k) >= 0){ e.preventDefault(); show(i-1); }
    else if (k === 'Home'){ e.preventDefault(); show(0); }
    else if (k === 'End'){ e.preventDefault(); show(slides.length-1); }
    else if (k === 'f' || k === 'F'){
      if (!document.fullscreenElement) { if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen(); }
      else if (document.exitFullscreen) document.exitFullscreen();
    }
    else if (k === 'p' || k === 'P'){ e.preventDefault(); window.print(); }
  });

  var x0 = null;
  document.addEventListener('touchstart', function(e){ x0 = e.touches[0].clientX; }, {passive:true});
  document.addEventListener('touchend', function(e){
    if (x0 === null) return;
    var dx = e.changedTouches[0].clientX - x0;
    if (Math.abs(dx) > 60) show(dx < 0 ? i + 1 : i - 1);
    x0 = null;
  }, {passive:true});

  document.addEventListener('click', function(e){
    if (e.target.closest('a,pre,table,img,.tbl,.fig')) return;
    show(e.clientX > window.innerWidth * 0.5 ? i + 1 : i - 1);
  });

  window.addEventListener('hashchange', function(){ show(fromHash()); });

  show(fromHash());
})();
</script>"""

slides = []

def S(html, active=False):
    html = html.replace("{{TESTS_PASSED}}", str(TESTS_PASSED))
    html = html.replace("{{TESTS_CARD}}", f"{TESTS_FILES} 파일 · {TESTS_COLLECTED}개")
    slides.append(f'<section class="slide{" active" if active else ""}">\n{html}\n</section>')

# ── 1. 표지 ────────────────────────────────────────────────
S('''
  <div class="wrap" style="padding-top:6vh">
    <p class="sub" style="letter-spacing:.14em;text-transform:uppercase;margin-bottom:.6em">Codyssey A6-2 · AI/SW 심화</p>
    <h1>AI가 어디서 틀리는지<br>진단하는 모델 리포트</h1>
    <p class="sub" style="font-size:clamp(15px,1.5vw,21px); margin-top:.3em">
      베이스라인 → 딥러닝 → 편향/분산 진단 → 오차 분석 → <strong style="color:var(--fg)">개선 재측정</strong><br>
      같은 252일, 같은 800장에서 다시 잰 네 가지 산출물
    </p>
    <div class="grid g4" style="margin-top:2.2em">
      <div class="card"><div class="k">시계열</div><div class="v">+0.41%</div><div class="n">Naive 대비, <span class="warn">유의하지 않음</span></div></div>
      <div class="card"><div class="k">전이학습 이점</div><div class="v good">+14.9%p</div><div class="n">Scratch 55.1 → FT 70.0</div></div>
      <div class="card"><div class="k">오차 집중도</div><div class="v">70.9%</div><div class="n">134건 중 고양이↔개 95건</div></div>
      <div class="card"><div class="k">과신</div><div class="v warn">ECE 0.085</div><div class="n">신뢰 91.7% vs 정확도 83.3%</div></div>
    </div>
    <div class="grid g4" style="margin-top:1em">
      <div class="card"><div class="k">게이트</div><div class="v good">4 / 4</div><div class="n">G1~G4</div></div>
      <div class="card"><div class="k">테스트</div><div class="v good">{{TESTS_PASSED}}</div><div class="n">통과 · 1 skip (torch 미설치)</div></div>
      <div class="card"><div class="k">베이스라인</div><div class="v">9종</div><div class="n">미션 요구 2종</div></div>
      <div class="card"><div class="k">누수 실측</div><div class="v">6종</div><div class="n">일부러 심어서 측정</div></div>
    </div>
    <p class="sub" style="margin-top:1.6em">← → 또는 Space 로 이동 · <span class="mute">F 전체화면 · P 인쇄(PDF)</span></p>
  </div>
''', active=True)

# ── 2. 미션 소개 ───────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>미션 소개 — 성능이 아니라 "왜 이 정도인지"</h2>
    <div class="grid g2">
      <div class="card">
        <h3>요구 사항</h3>
        <ul>
          <li>Few-shot 전이학습 (클래스당 &lt;50장), LP vs FT 비교</li>
          <li>시계열 LSTM/GRU + 베이스라인 <strong>≥2종</strong>, 같은 Test 구간</li>
          <li>MAE·RMSE·MAPE + <strong>개선율 %</strong></li>
          <li>Train/Validation Loss 곡선 → 편향/분산 진단</li>
          <li>오분류 <strong>≥30건</strong> 태깅 + 조치 매핑</li>
          <li>누수 4체크 (시간순 분할·fit 구간·윈도우·피처 시점)</li>
        </ul>
      </div>
      <div class="card">
        <h3>이 제출물이 다른 점</h3>
        <ul>
          <li>베이스라인 <strong>9종</strong>을 같은 252일에서 먼저 측정</li>
          <li>개선율 <strong>부트스트랩 95% 구간</strong>까지 계산 → 유의성 판정</li>
          <li>level 표현 실패를 <strong>분포 이동</strong>으로 진단 (과적합 아님)</li>
          <li>누수 4종을 <strong>일부러 심어</strong> MAE 변화 실측</li>
          <li>오류 30건은 <strong>이미지 파일</strong>로 남기고 판독표 작성</li>
          <li>README 숫자 ↔ CSV 계약을 <strong>테스트</strong>로 고정</li>
        </ul>
      </div>
    </div>
    <div class="explain" style="margin-top:.8em">
      <p class="sub" style="margin:0">발표의 결론: <strong>"딥러닝이 이겼다"고 쓰지 않기 위해 이긴 폭의 신뢰구간까지 쟀다.</strong>
      시계열에서는 개선이 유의하지 않았고, 전이학습에서는 이점이 뚜렷했다. 두 결론을 같은 기준(동일 Test)으로 제시한다.</p>
    </div>
  </div>
''')

# ── 3. 데이터와 분할 ───────────────────────────────────────
S('''
  <div class="wrap">
    <h2>데이터 — 무엇을 예측하는가</h2>
    <div class="grid g2">
      <div class="card">
        <h3>시계열 (AAPL 일봉)</h3>
        <div class="kv" style="margin-top:.4em">
          <b>기간</b><span>2021-10-11 ~ 2026-10-09 · 약 5년(요구 3년)</span>
          <b>관측</b><span><strong>1255개</strong> · SHA-256 <code>65617e7a…</code></span>
          <b>분할</b><span>시간순 7 : 1 : 2 → <strong>878 / 125 / 252</strong></span>
          <b>Test</b><span>2025-10-09 ~ 2026-10-09</span>
          <b>목표</b><span>종가 ŷ(t)</span>
        </div>
        <p class="sub" style="margin-top:.8em">실시간 yfinance 는 조정주가가 바뀔 수 있어 <strong>고정 스냅샷</strong>(fixtures/aapl_daily.csv)을 기본으로 쓴다.</p>
      </div>
      <div class="card">
        <h3>이미지 (CIFAR-10 4클래스)</h3>
        <div class="kv" style="margin-top:.4em">
          <b>클래스</b><span>airplane · cat · dog · truck</span>
          <b>표본</b><span>클래스당 <strong>k = 10 / 20 / 40</strong> (미션 &lt;50 충족)</span>
          <b>Validation</b><span>학습 표본과 겹치지 않게 클래스당 50</span>
          <b>Test</b><span>공식 test 클래스당 200 = <strong>800장</strong></span>
          <b>입력</b><span>32×32 → 112×112 업샘플, ImageNet 정규화</span>
        </div>
        <p class="sub" style="margin-top:.8em">공식 Test 는 학습·모델 선택에 쓰지 않는다. Validation 최저 체크포인트 복원 후 1회만 평가.</p>
      </div>
    </div>
    <div class="explain" style="margin-top:.9em">
      <h3>데이터 누수 방지 — 이 4개를 코드로 강제</h3>
      <div class="grid g4">
        <div><span class="tag ok">체크 1</span> <b>시간순 분할</b><div class="sub">shuffle 인수 자체가 없음</div></div>
        <div><span class="tag ok">체크 2</span> <b>Train 만 fit</b><div class="sub">평균·표준편차는 878일에서만</div></div>
        <div><span class="tag ok">체크 3</span> <b>과거 윈도우</b><div class="sub">y[i−20 : i], i 미포함</div></div>
        <div><span class="tag ok">체크 4</span> <b>인과 피처</b><div class="sub">shift(1) 뒤 이동평균만</div></div>
      </div>
    </div>
  </div>
''')

# ── 4. 파이프라인 ──────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>실험 구조 — 4개 산출물이 같은 데이터에서 이어진다</h2>
    <div class="grid g2" style="margin-top:.6em">
      <div class="flow">
        <div class="box">AAPL 1255개 · CIFAR-10 800장 <span class="tag">고정 분할</span></div>
        <div class="arrow">↓</div>
        <div class="box">[R3] 베이스라인 9종 — Naive / SMA(5,10,20) / EMA(.1,.3,.5) / 선형(t, lag20)</div>
        <div class="arrow">↓ 같은 Test 252일</div>
        <div class="box">[R4] LSTM · GRU × level/delta × 5시드</div>
        <div class="arrow">↓</div>
        <div class="box">학습 곡선 → 편향/분산/분포 이동 진단 → 조치 → 재측정</div>
        <div class="arrow">↓</div>
        <div class="box">[R5] 누수 4검사 + 위반을 심은 실측 6종</div>
      </div>
      <div class="flow">
        <div class="box">CIFAR-10 4클래스 <span class="tag">k &lt; 50</span></div>
        <div class="arrow">↓</div>
        <div class="box">[R1] Linear Probing (헤드만) vs Fine-tuning (전체) × k 3 × 시드 3</div>
        <div class="arrow">↓ Validation 최저 체크포인트</div>
        <div class="box">Test 800장 예측 1회 → [R2] 오분류 134건 추출</div>
        <div class="arrow">↓</div>
        <div class="box">자동 태그(규칙) + 이미지 30장 판독 → 조치 매핑</div>
        <div class="arrow">↓</div>
        <div class="box">Scratch / FT / 정규화 FT 대조 (64px, 8 epoch)</div>
      </div>
    </div>
    <div class="grid g3" style="margin-top:.9em">
      <div class="card"><div class="k">src/</div><div class="v" style="font-size:1em">6 모듈</div><div class="n">transfer · ts_data · ts_baselines · ts_models · leakcheck · visuals</div></div>
      <div class="card"><div class="k">scripts/</div><div class="v" style="font-size:1em">15 개</div><div class="n">학습 6 · 그림 3 · 게이트·발표 4</div></div>
      <div class="card"><div class="k">tests/</div><div class="v" style="font-size:1em">{{TESTS_CARD}}</div><div class="n">누수 · 게이트 · 계약 · 레포 규칙</div></div>
    </div>
  </div>
''')

# ── 5. 베이스라인 ──────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>베이스라인 — 이기기 어려운 상대는 Naive 였다</h2>
    <div class="grid g2">
      <div class="tbl">
        <table>
          <thead><tr><th>모델</th><th>MAE</th><th>Naive 대비</th></tr></thead>
          <tbody>
            <tr class="hl"><td>Naive y(t)=y(t−1)</td><td>3.201</td><td>–</td></tr>
            <tr><td>EMA(α=0.5)</td><td>3.832</td><td class="bad">−19.7%</td></tr>
            <tr><td>선형회귀(lag 20)</td><td>3.405</td><td class="bad">−6.4%</td></tr>
            <tr><td>SMA(5)/SMA(10)/SMA(20)</td><td>5.15 / 7.04 / 9.97</td><td class="bad">−61% ~ −211%</td></tr>
            <tr><td>EMA(α=0.1)/EMA(α=0.3)</td><td>8.14 / 4.84</td><td class="bad">−154% / −51%</td></tr>
            <tr><td>선형회귀(시간 t)</td><td>37.08</td><td class="bad">−1058%</td></tr>
            <tr><td><strong>LSTM-delta</strong> (5시드 평균)</td><td><strong>3.188</strong></td><td class="good">+0.41%</td></tr>
            <tr><td><strong>GRU-delta</strong> (5시드 평균)</td><td><strong>3.193</strong></td><td class="good">+0.27%</td></tr>
            <tr><td>LSTM-level / GRU-level</td><td>8.36 / 9.32</td><td class="bad">−161% / −191%</td></tr>
          </tbody>
        </table>
      </div>
      <div>
        <div class="explain">
          <h3>왜 Naive 가 이렇게 강한가</h3>
          <p class="sub" style="margin:.2em 0">주가는 <strong>내일 ≈ 오늘</strong> 구조가 강하다. SMA·EMA 는 최근 값을 평균으로 희석하므로 오히려 나빠지고, 창이 길수록 더 나빠진다(5 → 10 → 20: 5.15 → 7.04 → 9.97).</p>
        </div>
        <div class="explain" style="margin-top:.6em">
          <h3>선형(시간 t)이 37.08 인 이유</h3>
          <p class="sub" style="margin:.2em 0">Train 구간의 <strong>추세를 외삽</strong>한다. Test 가 Train 범위를 벗어나므로 추세선이 실제와 멀어진다. "복잡한 모델"이 항상 낫지 않다는 두 번째 사례.</p>
        </div>
      </div>
    </div>
  </div>
''')

# ── 6. 그래프 읽기 ① 학습 곡선 ─────────────────────────────
S('''
  <div class="wrap">
    <h2>그래프 읽기 ① — Train/Validation 손실 곡선</h2>
    <div class="figs">
      <div class="fig">
        <img src="figures/ts_learning_curves.png" alt="시계열 학습 곡선">
        <div class="t">figures/ts_learning_curves.png</div>
        <div class="d">굵은 선 = 5시드 평균 · 얇은 선 = 시드별 · y축 = 표준화 MSE(log)</div>
      </div>
    </div>
    <div class="explain">
      <h3>무엇을 그린 것인가</h3>
      <p class="sub" style="margin:.2em 0">에폭이 늘 때 학습 손실(Train)과 검증 손실(Validation)이 어떻게 변하는지 겹쳐 그린 곡선이다.
      두 선의 <strong>간격(Gap)</strong>이 과적합 신호의 크기다.</p>
      <div class="tbl" style="margin-top:.5em">
        <table>
          <thead><tr><th>패널</th><th>끝 Gap</th><th>진단</th><th>근거</th></tr></thead>
          <tbody>
            <tr><td>LSTM-level</td><td>0.002</td><td class="warn">분포 이동 (과적합 아님)</td><td>손실은 비슷, 그러나 Test MAE 가 Naive 의 2.6배</td></tr>
            <tr><td>GRU-level</td><td>0.003</td><td class="warn">동일</td><td>Test 가격 86.9% 가 Train 범위(≤257) 밖</td></tr>
            <tr><td>LSTM-delta</td><td>0.362</td><td class="bad">High Variance</td><td>Train 0.93 / Validation 1.24 → early stopping</td></tr>
            <tr><td>GRU-delta</td><td>0.375</td><td class="bad">High Variance</td><td>시드 5개 모두 같은 모양</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
''')

# ── 7. 그래프 읽기 ② 예측 vs 실제 ─────────────────────────
S('''
  <div class="wrap">
    <h2>그래프 읽기 ② — 예측 vs 실제 (Test 252일)</h2>
    <div class="figs">
      <div class="fig">
        <img src="figures/timeseries_pred.png" alt="예측 vs 실제">
        <div class="t">figures/timeseries_pred.png</div>
        <div class="d">실제(검정) · LSTM-delta(주황) · GRU-delta(파랑) · LSTM-level(빨강 점선)</div>
      </div>
      <div class="explain">
        <h3>어떻게 읽는가</h3>
        <div class="kv" style="margin-top:.4em">
          <b>검정 실선</b><span>실제 종가</span>
          <b>주황/파랑</b><span>delta 모델 — 실제를 거의 따라간다 (Naive 와 같은 모양)</span>
          <b>빨강 점선</b><span>level 모델 — 257 근처에 눌러앉아 300 구간을 못 따라간다</span>
          <b>회색 점선</b><span>Train 최댓값(257.15)</span>
        </div>
        <p class="sub" style="margin-top:.7em">level 이 나쁜 이유는 예측력 부족이 아니라 <strong>출력 범위 제한</strong>이다.
        delta 는 ŷ = y(t−1) + Δ̂ 로 복원해 그 제한을 없앤다. 대신 Δ 자체가 예측 불가능해 결과는 Naive 근처가 된다.</p>
        <p class="sub">이 두 사실은 모순이 아니다 — "표현을 바꿔 실패를 없앴지만, 신호가 없어서 크게 이기지 못했다".</p>
      </div>
    </div>
  </div>
''')

# ── 8. 개선율의 유의성 ────────────────────────────────────
S('''
  <div class="wrap">
    <h2>개선율 +0.41% — 숫자 하나로 끝내지 않는다</h2>
    <div class="grid g2">
      <div>
        <div class="grid g2" style="gap:10px">
          <div class="card"><div class="k">LSTM-delta − Naive</div><div class="v">−0.0139</div><div class="n">평균 절대오차 차이 (USD)</div></div>
          <div class="card"><div class="k">95% 구간</div><div class="v" style="font-size:1.3em">[−0.049, +0.020]</div><div class="n"><span class="bad">0 을 포함</span></div></div>
          <div class="card"><div class="k">GRU-delta − Naive</div><div class="v">−0.0095</div><div class="n">[−0.038, +0.018]</div></div>
          <div class="card"><div class="k">5시드 중 Naive 이긴 횟수</div><div class="v">9 / 10</div><div class="n">LSTM 4/5 · GRU 5/5</div></div>
        </div>
        <p class="sub" style="margin-top:.8em">방향은 일관되지만 <strong>크기가 작아 유의하지 않다</strong>. 부트스트랩 5000회(Test 251일).
        출처: <code>reports/timeseries_significance.csv</code></p>
      </div>
      <div class="explain">
        <h3>이 판단을 하려고 만든 장치</h3>
        <ul>
          <li><strong>같은 Test 252일</strong> — 모든 모델이 동일 인덱스에서 평가</li>
          <li><strong>시드 5개</strong> — 한 번의 운 좋은 초기화를 배제</li>
          <li><strong>부트스트랩</strong> — "평균이 조금 낮다"를 "유의하다"로 바꾸지 않기 위해</li>
          <li><strong>음수 보고</strong> — level −161%, EMA −19.7% 도 표에 그대로</li>
        </ul>
        <p class="sub">현업이라면 여기서 ①거래량·환율 입력 ②walk-forward ③다종목 순서로 다음 실험을 잡는다.</p>
      </div>
    </div>
  </div>
''')

# ── 9. Few-shot 결과 ──────────────────────────────────────
S('''
  <div class="wrap">
    <h2>Few-shot — LP vs FT 는 "겹침", 전이학습 이점은 "분명"</h2>
    <div class="fig" style="max-width:660px; margin:0 auto .2em">
      <img src="figures/fewshot_curve.png" alt="few-shot 곡선">
      <div class="t">figures/fewshot_curve.png</div>
      <div class="d">k = 10 / 20 / 40 × 3시드, 오차막대 = 시드 표준편차</div>
    </div>
    <div class="grid g2">
      <div class="tbl">
        <table>
          <thead><tr><th>k</th><th>LP (헤드만)</th><th>FT (전체)</th><th>판정</th></tr></thead>
          <tbody>
            <tr><td>10</td><td>0.811 ± 0.024</td><td>0.775 ± 0.042</td><td class="warn">겹침</td></tr>
            <tr><td>20</td><td>0.830 ± 0.005</td><td>0.823 ± 0.008</td><td class="warn">겹침</td></tr>
            <tr><td>40</td><td>0.839 ± 0.007</td><td>0.838 ± 0.014</td><td class="warn">겹침</td></tr>
          </tbody>
        </table>
        <p class="sub" style="margin-top:.5em">k=10 에서 FT 의 표준편차 0.042 — 표본 40장에서 전체 가중치를 학습하는 절차 자체가 불안정.</p>
      </div>
      <div class="tbl">
        <table>
          <thead><tr><th>대조 (64px·8 epoch)</th><th>정확도 (3시드)</th></tr></thead>
          <tbody>
            <tr><td>Scratch (사전학습 없음)</td><td>55.08% ± 2.89%p</td></tr>
            <tr class="hl"><td><strong>FT (사전학습)</strong></td><td class="good"><strong>69.96% ± 2.32%p</strong></td></tr>
            <tr><td>FT_regularized (wd .005 + BN 동결)</td><td class="bad">42.67% ± 3.57%p</td></tr>
          </tbody>
        </table>
        <p class="sub" style="margin-top:.5em">같은 예산에서 <strong>+14.88%p</strong>. 정규화 강화는 <strong>역효과</strong> → 기본 설정에서 기각.</p>
      </div>
    </div>
  </div>
''')

# ── 10. 학습 곡선 CNN ─────────────────────────────────────
S('''
  <div class="wrap">
    <h2>CNN 학습 곡선 — High Variance, 처방은 "표본"</h2>
    <div class="figs">
      <div class="fig">
        <img src="figures/cnn_learning_curves.png" alt="CNN 학습 곡선">
        <div class="t">figures/cnn_learning_curves.png</div>
        <div class="d">FT, k=40, 3시드 · Train/Validation cross-entropy</div>
      </div>
      <div class="explain">
        <h3>숫자로 읽는 과적합</h3>
        <div class="tbl">
          <table>
            <thead><tr><th>k</th><th>Train</th><th>Validation 최저</th><th>끝 Gap</th></tr></thead>
            <tbody>
              <tr><td>10</td><td>0.035</td><td>0.555</td><td>0.572</td></tr>
              <tr><td>20</td><td>0.019</td><td>0.434</td><td>0.488</td></tr>
              <tr><td>40</td><td>0.049</td><td class="good">0.348</td><td>0.414</td></tr>
            </tbody>
          </table>
        </div>
        <p class="sub" style="margin-top:.6em">k 가 커지면 Validation 최저가 <strong>0.555 → 0.348</strong> 로 내려간다.
        데이터를 늘리는 것이 가장 직접적인 처방이라는 뜻이다. 정규화를 더 세게 거는 것은 이미 시도했고 역효과였다.</p>
      </div>
    </div>
  </div>
''')

# ── 11. 오차 분석 갤러리 ──────────────────────────────────
S('''
  <div class="wrap">
    <h2>그래프 읽기 ③ — 오분류 갤러리, 태그별 그룹</h2>
    <div class="grid g4" style="gap:10px">
      <div class="card"><div class="k">데이터 품질</div><div class="v" style="font-size:1.3em">7 / 30</div><div class="n">어두운 털·흐린 얼굴</div></div>
      <div class="card"><div class="k">배경/잡음</div><div class="v" style="font-size:1.3em">7 / 30</div><div class="n">난간·가구와 융합</div></div>
      <div class="card"><div class="k">객체 부분 촬영</div><div class="v" style="font-size:1.3em">5 / 30</div><div class="n">얼굴만 확대, 하단 잘림</div></div>
      <div class="card"><div class="k">클래스 유사성</div><div class="v good" style="font-size:1.3em">11 / 30</div><div class="n">뾰족한 귀의 개, 긴 목의 고양이</div></div>
    </div>
    <div class="gal">
      <figure><img src="figures/error_review_30/gallery_264.png" alt=""><figcaption>#264 dog→cat<span class="mute">데이터 품질</span></figcaption></figure>
      <figure><img src="figures/error_review_30/gallery_2446.png" alt=""><figcaption>#2446 dog→cat<span class="mute">데이터 품질</span></figcaption></figure>
      <figure><img src="figures/error_review_30/gallery_1566.png" alt=""><figcaption>#1566 truck→airplane<span class="mute">배경/잡음</span></figcaption></figure>
      <figure><img src="figures/error_review_30/gallery_2176.png" alt=""><figcaption>#2176 dog→cat<span class="mute">배경/잡음</span></figcaption></figure>
      <figure><img src="figures/error_review_30/gallery_3477.png" alt=""><figcaption>#3477 cat→dog<span class="mute">객체 부분 촬영</span></figcaption></figure>
      <figure><img src="figures/error_review_30/gallery_218.png" alt=""><figcaption>#218 dog→cat<span class="mute">클래스 유사성</span></figcaption></figure>
    </div>
    <p class="sub" style="margin-top:.8em">각 이미지의 파일은 <code>figures/error_review_30/gallery_*.png</code> 에 있고,
    CSV 의 <code>image_file</code> 열과 이름이 같다. 표(134건 정본)는 <code>reports/errors.csv</code>.</p>
  </div>
''')

# ── 12. 오차 분석 태그 통계 ───────────────────────────────
S('''
  <div class="wrap">
    <h2>오차 분석 — "조명 때문"이라는 흔한 설명을 버린 과정</h2>
    <div class="grid g2">
      <div class="tbl">
        <table>
          <thead><tr><th>가설</th><th>검증</th><th>결과</th></tr></thead>
          <tbody>
            <tr><td>어두워서 틀린다</td><td>어두운 이미지 오류율 vs 전체</td><td class="warn">21.5% vs 16.8% → 약함</td></tr>
            <tr><td>흐려서 틀린다</td><td>선명도 하위 25%</td><td class="warn">18.0% vs 16.8% → 약함</td></tr>
            <tr><td>라벨이 잘못됐다</td><td>의심 40건 중 30건 판독</td><td class="bad">확정 0건 → 기각</td></tr>
            <tr class="hl"><td><strong>클래스가 비슷하다</strong></td><td>클래스별 정확도</td><td class="good">cat 76% · dog 71% (airplane 92 · truck 94)</td></tr>
          </tbody>
        </table>
      </div>
      <div class="tbl">
        <table>
          <thead><tr><th>혼동 쌍</th><th>건수</th></tr></thead>
          <tbody>
            <tr class="hl"><td>dog → cat</td><td>57</td></tr>
            <tr class="hl"><td>cat → dog</td><td>38</td></tr>
            <tr><td>airplane → truck</td><td>4</td></tr>
            <tr><td>airplane → cat</td><td>7</td></tr>
            <tr><td>truck → airplane</td><td>11</td></tr>
            <tr><td>그 외</td><td>17</td></tr>
            <tr><td><strong>전체 오분류</strong></td><td><strong>134</strong></td></tr>
          </tbody>
        </table>
        <p class="sub" style="margin-top:.5em">고양이↔개 <strong>95건(70.9%)</strong>, 정답이 고양이·개인 오류 <strong>106건(79.1%)</strong>.</p>
      </div>
    </div>
    <div class="explain" style="margin-top:.8em">
      <h3>다음 조치의 순서</h3>
      <p class="sub" style="margin:.2em 0">① 고양이·개 표본 추가 + 해상도 확보 → ② 신뢰도 보정(온도 스케일링) → ③ 배경 제거/크롭 →
      <strong>④ 데이터 품질 증강은 후순위</strong>. 근거는 오류율 차이가 작다는 실측(<code>reports/error_actions.md</code> §3).</p>
    </div>
  </div>
''')

# ── 13. 신뢰도 ───────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>모델은 91.7% 확신하는데, 83.3%만 맞힌다</h2>
    <div class="figs">
      <div class="fig">
        <img src="figures/reliability.png" alt="신뢰도 곡선과 클래스별 정확도">
        <div class="t">figures/reliability.png</div>
        <div class="d">왼쪽: 신뢰도(평균 확률) vs 실제 정확도 · 오른쪽: 클래스별 정확도</div>
      </div>
      <div class="explain">
        <h3>무엇을 그린 것인가</h3>
        <div class="kv" style="margin-top:.3em">
          <b>X축</b><span>모델이 말한 확률의 구간별 평균</span>
          <b>Y축</b><span>그 구간에서 실제로 맞힌 비율</span>
          <b>대각선</b><span>완벽하게 보정된 경우</span>
          <b>점 크기</b><span>해당 구간 이미지 수</span>
        </div>
        <p class="sub" style="margin-top:.6em">점이 대각선 <strong>아래</strong>에 있으면 과신이다. 0.8–0.9 구간이 가장 심하다
        (신뢰 0.853 vs 정확 0.649). 확률을 그대로 임계값으로 쓰면 안 된다.</p>
        <p class="sub">지표: <strong>ECE 0.085</strong> (10구간) · 출처 <code>reports/reliability_bins.csv</code></p>
      </div>
    </div>
  </div>
''')

# ── 14. 누수 실측 ────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>누수 — 검사만이 아니라 "일부러 심어서" 측정</h2>
    <div class="grid g2">
      <div class="tbl">
        <table>
          <thead><tr><th>시나리오</th><th>위반</th><th>MAE</th><th>정상 대비</th></tr></thead>
          <tbody>
            <tr class="hl"><td>정상</td><td>–</td><td>3.4489</td><td>기준</td></tr>
            <tr><td>셔플 분할</td><td>체크 1</td><td>3.2142</td><td class="good">+6.81%</td></tr>
            <tr><td>전체 구간 fit 표준화</td><td>체크 2</td><td>3.4744</td><td class="bad">−0.74%</td></tr>
            <tr><td>레벨 look-ahead</td><td>체크 3</td><td>4.2429</td><td class="bad">−23.02%</td></tr>
            <tr><td><strong>delta look-ahead</strong></td><td>체크 3</td><td><strong>0.00039</strong></td><td class="good">+99.99%</td></tr>
            <tr><td>중심 이동평균</td><td>체크 4</td><td>2.1333</td><td class="good">+38.15%</td></tr>
          </tbody>
        </table>
      </div>
      <div class="explain">
        <h3>읽는 법 — "누수 = 성능 상승"은 틀렸다</h3>
        <ul>
          <li><strong>좋아 보이게</strong> 만드는 누수: 셔플 분할(+6.8%), 중심 이동평균(+38.2%)</li>
          <li><strong>나빠 보이게</strong> 만드는 누수: 레벨 look-ahead(−23.0%), 전체-fit(−0.7%)</li>
          <li>진짜 위험은 <strong>숫자가 무엇을 재는지 알 수 없게 되는 것</strong></li>
          <li>delta 에 정답을 심으면 MAE 0.0004 — 비현실적 숫자가 가장 확실한 누수 신호</li>
        </ul>
        <p class="sub">4종 위반은 <code>src/leakcheck.py</code> 가 모두 탐지(<code>leakage_demo.json</code>).
        자세한 내용은 <a href="reports/leakage.md">reports/leakage.md</a>.</p>
      </div>
    </div>
  </div>
''')

# ── 15. 재현 ─────────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>재현 — 그림만 다시 그리는 경로를 따로 뒀다</h2>
    <div class="grid g2">
      <div>
        <h3 style="color:var(--accent)">실행 순서</h3>
<pre><code>git clone https://github.com/giyeop-cody/codyssey-A6-2-mission.git
cd codyssey-A6-2-mission
pip install -r requirements.txt

python scripts/run_timeseries.py    # 3~5분 (CPU)
python scripts/run_leakage_demo.py  # 수 초
python scripts/run_transfer.py      # 수십 분 (GPU)
python scripts/run_errors.py
python scripts/derive_error_analysis.py
python scripts/make_gates.py
python -m pytest -q                 # {{TESTS_PASSED}} pass · 1 skip</code></pre>
        <h3 style="color:var(--accent); margin-top:.8em">그림만 다시</h3>
<pre><code>python scripts/plot_timeseries.py
python scripts/plot_transfer.py
python scripts/plot_error_gallery.py</code></pre>
      </div>
      <div>
        <h3 style="color:var(--accent)">데이터 고정</h3>
        <div class="tbl">
          <table>
            <thead><tr><th>자료</th><th>SHA-256</th></tr></thead>
            <tbody>
              <tr><td>AAPL fixture</td><td><code>65617e7a…</code></td></tr>
              <tr><td>CIFAR train.parquet</td><td><code>8428b53a…</code></td></tr>
              <tr><td>CIFAR test.parquet</td><td><code>841389e6…</code></td></tr>
              <tr><td>ResNet18 가중치</td><td><code>f37072fd…</code></td></tr>
              <tr><td>CIFAR 공식 tar</td><td>md5 <code>c58f3010…</code></td></tr>
            </tbody>
          </table>
        </div>
        <h3 style="color:var(--accent); margin-top:1em">환경</h3>
        <div class="card">
          <div class="kv">
            <b>Python</b><span>3.10+ (실측 3.11)</span>
            <b>PyTorch</b><span>2.2.2 (실측)</span>
            <b>재현성</b><span>데이터 해시 · 시드 · config 고정</span>
            <b>주의</b><span>CPU 연산 순서에 따라 소수 끝자리 변동</span>
          </div>
        </div>
      </div>
    </div>
  </div>
''')

# ── 16. 검증 ─────────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>검증 — 문서가 자기 숫자와 어긋나지 않게</h2>
    <div class="grid g2">
      <div class="tbl">
        <table>
          <thead><tr><th>검사</th><th>강제 내용</th></tr></thead>
          <tbody>
            <tr><td><code>test_leakcheck</code></td><td>누수 4종: 정상 PASS + 위반 FAIL</td></tr>
            <tr><td><code>test_consistency</code></td><td>README·리포트 숫자 = CSV 재계산</td></tr>
            <tr><td><code>test_gates</code></td><td>G1~G4 판정이 gates.json 에 기록</td></tr>
            <tr><td><code>test_repo_shape</code></td><td>README·학습맵·시드 리터럴 규칙</td></tr>
            <tr><td><code>test_frozen_input</code></td><td>fixture 해시가 다르면 캐시를 만들지 않는다</td></tr>
          </tbody>
        </table>
      </div>
      <div class="tbl">
        <table>
          <thead><tr><th>게이트</th><th>조건</th><th>결과</th></tr></thead>
          <tbody>
            <tr><td>G1 누수</td><td>위반 4종 + 심은 실측</td><td class="good">PASS</td></tr>
            <tr><td>G2 베이스라인</td><td>≥2종 · 동일 Test</td><td class="good">PASS (9종)</td></tr>
            <tr><td>G3 오차</td><td>≥30건 · 조치 매핑</td><td class="good">PASS (134건)</td></tr>
            <tr><td>G4 전이</td><td>LP vs FT + Scratch</td><td class="good">PASS (우열 보류)</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="explain" style="margin-top:.7em">
      <h3>기준을 지키는 방법 — 게이트 통과 ≠ 모델 우수</h3>
      <p class="sub" style="margin:.2em 0">Test 는 모델 선택에 쓰지 않는다 · 하이퍼파라미터는 Validation 으로만 조기 종료 ·
      시각 검토 태그는 Test 정확도를 보고 고치지 않는다(태그를 고치면 그것이 누수다) ·
      <code>MISSION_STRICT=1</code> 로 skip 을 실패로 전환해 제출 직전에 확인.</p>
    </div>
  </div>
''')

# ── 17. 한계 ─────────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>한계와 다음 실험</h2>
    <div class="grid g2">
      <div class="tbl">
        <table>
          <thead><tr><th>항목</th><th>현재</th><th>다음</th></tr></thead>
          <tbody>
            <tr><td>딥러닝 유의한 우위</td><td>+0.41%, 유의하지 않음</td><td>외생 입력·walk-forward·다종목</td></tr>
            <tr><td>LP vs FT 결론</td><td>시드 3개, 겹침</td><td>시드 5개 이상, 클래스 확대</td></tr>
            <tr><td>라벨 오류</td><td>30건 판독, 확정 0</td><td>원본 해상도 재검토</td></tr>
            <tr><td>이미지 해상도</td><td>32 → 112 업샘플</td><td>원본 해상도 학습</td></tr>
            <tr><td>보너스</td><td>Random Search · Attention</td><td>미수행</td></tr>
          </tbody>
        </table>
      </div>
      <div class="explain">
        <h3>숨기지 않는 것</h3>
        <ul>
          <li>EMA·SMA·level 모델이 Naive 보다 <strong>나쁘다</strong>는 결과도 그대로 표에 있다.</li>
          <li>정규화 강화(BN 동결)는 <strong>역효과</strong>였고, 그래서 기본 설정에서 뺐다.</li>
          <li>부트스트랩 95% 구간이 0을 포함하므로 "이겼다"고 쓰지 않는다.</li>
          <li>시각 검토는 30건뿐이다. 나머지 104건은 자동 태그만 있다.</li>
        </ul>
      </div>
    </div>
    <div class="grid g3" style="margin-top:.9em">
      <div class="card"><div class="k">다음 ①</div><div class="n">시계열에 거래량·환율을 넣고 walk-forward 로 재측정</div></div>
      <div class="card"><div class="k">다음 ②</div><div class="n">고양이·개 표본 확대 + 원본 해상도 학습</div></div>
      <div class="card"><div class="k">다음 ③</div><div class="n">온도 스케일링으로 보정 후 임계값 재설정</div></div>
    </div>
    <p class="sub" style="margin-top:.8em">전체 기록: <a href="docs/evaluation-improvements.md">docs/evaluation-improvements.md</a> ·
    <a href="docs/learning-map.md">docs/learning-map.md</a> (계획 vs 실측)</p>
  </div>
''')

# ── 18. 정리 ─────────────────────────────────────────────
S('''
  <div class="wrap">
    <h2>정리 — 이 프로젝트가 증명한 것</h2>
    <div class="grid g2">
      <div class="card">
        <h3 style="color:var(--accent)">방법론</h3>
        <ul>
          <li>베이스라인을 <strong>먼저</strong> 재고, 딥러닝은 같은 조건에서만 비교</li>
          <li>학습 곡선의 <strong>Gap</strong>으로 편향/분산을 판정 — 절대값 금지</li>
          <li>분포 이동은 편향/분산 틀에 억지로 넣지 않고 <strong>별도 이름</strong>으로</li>
          <li>오차는 <strong>실제 이미지</strong>를 보고 태그 — 자동 규칙은 가설일 뿐</li>
          <li>누수는 검사 + <strong>위반을 심은 실측</strong>으로 둘 다</li>
        </ul>
      </div>
      <div class="card">
        <h3 style="color:var(--accent)">결과</h3>
        <ul>
          <li>시계열: +0.41% → <strong>유의하지 않음</strong> (정직한 0)</li>
          <li>전이학습: Scratch 대비 <strong>+14.88%p</strong> (분명한 이점)</li>
          <li>오차: 고양이↔개 <strong>70.9%</strong> — 조명이 아니라 클래스</li>
          <li>신뢰도: <strong>ECE 0.085</strong> 과신 — 임계값 그대로 쓰면 위험</li>
          <li>누수: 셔플 +6.8%, delta look-ahead <strong>MAE 0.0004</strong></li>
        </ul>
      </div>
    </div>
    <div class="explain" style="margin-top:.8em">
      <p style="margin:0; font-size:clamp(14px,1.25vw,18px)"><strong>한 문장으로:</strong>
      모델을 좋게 보이게 만드는 숫자(누수·과신·선형 외삽)를 하나씩 걷어내고, 남은 숫자만으로 판단했다.</p>
    </div>
  </div>
''')

# ── 19. 마무리 ───────────────────────────────────────────
S('''
  <div class="wrap center" style="padding-top:14vh">
    <h2 style="font-size:clamp(22px,2.8vw,38px); color:var(--fg)">감사합니다</h2>
    <p class="sub" style="font-size:clamp(13px,1.2vw,17px); margin-top:.4em">
      A6-2 · 진단·오차분석·누수 · Codyssey AI/SW 심화
    </p>
    <div class="grid g3" style="margin-top:1.6em; text-align:left">
      <div class="card"><div class="k">진단</div><div class="n"><a href="reports/diagnosis.md">reports/diagnosis.md</a><br>편향/분산·분포 이동과 재측정</div></div>
      <div class="card"><div class="k">오차</div><div class="n"><a href="reports/error_actions.md">reports/error_actions.md</a><br>134건 정본 + 30건 판독</div></div>
      <div class="card"><div class="k">누수</div><div class="n"><a href="reports/leakage.md">reports/leakage.md</a><br>4체크 + 위반 실측 6종</div></div>
    </div>
    <p class="sub" style="margin-top:1.6em">발표 자료 키: <span class="mute">← → Space 이동 · F 전체화면 · P 인쇄(PDF)</span></p>
  </div>
''')

html = f'''<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>A6-2 진단·오차분석·누수 — 발표 자료</title>
{CSS}
</head>
<body>
<div class="prog" id="prog"></div>
<div class="deck" id="deck">

{chr(10).join(slides)}

</div>

<footer>
  <span>A6-2 진단·오차분석·누수</span>
  <span class="hint">← → Space 이동 · F 전체화면 · P 인쇄(PDF) · 터치 스와이프</span>
  <span><span id="num">1</span> / <span id="tot">{len(slides)}</span></span>
</footer>

{JS}
</body>
</html>
'''
(ROOT / "index.html").write_text(html, encoding="utf-8")
print("slides:", len(slides), "bytes:", len(html))
