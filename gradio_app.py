"""KUAgent Gradio monitoring replay, deployed independently of Colab."""
import os
import time
from functools import lru_cache
from threading import Lock

import gradio as gr
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

from model import fetch_original, make_session, predict_sample

COLORS = {
    "Reference": "#2563eb",
    "Ridge": "#f59e0b",
    "Random Forest": "#16a34a",
    "Lasso": "#dc2626",
}
load_lock = Lock()


@lru_cache(maxsize=1)
def load_data_and_models():
    # Same model / training data configuration as the existing Streamlit app.
    # Download only when an authorized user starts the demo.
    return make_session(fetch_original())


def live_monitor(dataset, gas, target, interval, allowed):
    if not allowed:
        raise gr.Error("데이터 사용 및 공개 시연 권한을 확인한 후 실행하세요.")
    yield "데이터 확인 및 모델 준비 중...", None, None, None
    try:
        with load_lock:
            models, test, test_o2 = load_data_and_models()
    except Exception as exc:
        raise gr.Error("원본 데이터 다운로드 또는 모델 학습 실패: " + str(exc)) from exc
    data = test if dataset == "Normal Test" else test_o2[test_o2[56] == float(gas)]
    data = data.head(30).reset_index(drop=True)
    if data.empty:
        raise gr.Error("선택된 조건의 시험 데이터가 없습니다.")
    history = {"Reference": [], **{name: [] for name in models}}
    total = len(data)
    for i in range(total):
        sample = data.iloc[[i]]
        rows = predict_sample(models, sample, target)
        history["Reference"].append(float(rows["Reference (K)"].iloc[0]))
        for name, prediction in zip(rows["Model"], rows["Prediction (K)"]):
            history[name].append(float(prediction))

        fig = Figure(figsize=(10, 4), layout="tight")
        ax = fig.subplots()
        for name, values in history.items():
            ax.plot(range(1, len(values) + 1), values,
                    color=COLORS[name], label=name, linewidth=2, marker=".")
        # Matplotlib automatically fits the y-axis to the temperature data.
        ax.set_xlabel("Sample sequence")
        ax.set_ylabel("Temperature (K)")
        ax.set_title(target + " Monitoring Replay")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)

        spectrum = Figure(figsize=(8, 3), layout="tight")
        sx = spectrum.subplots()
        sx.plot(range(1, 52), sample.iloc[0, :51].to_numpy(), color="#2563eb")
        sx.set_xlabel("Spectral channel")
        sx.set_ylabel("Normalized intensity")
        sx.set_title("Current OES Spectrum")
        sx.grid(alpha=0.3)

        status = (f"재생 중: {i+1}/{total} | {target}" if i+1 < total
                  else f"재생 완료: {total}/{total} | {target}")
        yield status, fig, spectrum, rows.round(3)
        if i+1 < total:
            time.sleep(float(interval))


with gr.Blocks(title="KUAgent AI Monitor") as monitor:
    gr.Markdown("""
# KUAgent AI Monitoring System
플라즈마 데이터를 활용한 AI 모델 성능 검증

공개 실험 데이터를 순차적으로 재생하는 모니터링 모사 시스템입니다.
실제 장비와 연결되어 있지 않습니다. 표의 예측 시간은 이 서버에서 측정합니다.

[원본 연구 데이터](https://github.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics) |
[논문 DOI](https://doi.org/10.1109/TRPMS.2019.2910220)
""")
    allowed = gr.Checkbox(label="연구 데이터 사용 및 공개 시연 허용 범위를 확인했습니다.", value=False)
    with gr.Row():
        dataset = gr.Radio(["Normal Test", "O2 Test"], value="O2 Test", label="시험 데이터")
        gas = gr.Dropdown(["0.0","0.5","1.0","1.5","2.0","2.5"], value="2.5", label="산소 농도 (%)")
        target = gr.Radio(["Trot","Tvib"], value="Tvib", label="예측 대상")
        interval = gr.Slider(0.5, 2.0, value=1.0, step=0.5, label="재생 간격 (초)")
    with gr.Row():
        start_btn = gr.Button("모니터링 시작", variant="primary")
        stop_btn = gr.Button("중지")
    status = gr.Markdown()
    trend = gr.Plot(label="모델별 온도 예측 추이 (확대 축)")
    oes_plot = gr.Plot(label="현재 OES 스펙트럼")
    result_table = gr.Dataframe(
        headers=["Model", "Reference (K)", "Prediction (K)", "Absolute Error (K)", "Latency (ms)"],
        interactive=False, label="실시간 모델별 예측 결과"
    )
    event = start_btn.click(
        fn=live_monitor,
        inputs=[dataset, gas, target, interval, allowed],
        outputs=[status, trend, oes_plot, result_table],
        concurrency_limit=1,
        api_name=False,
    )
    stop_btn.click(fn=None, cancels=[event], queue=False)


if __name__ == "__main__":
    monitor.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000)),
        share=False,
    )
