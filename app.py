import time
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st
from model import FILES, MODELS, make_session, fetch_original, predict_sample

MODEL_COLORS = {
    "Reference": "#2563eb",
    "Ridge": "#d97706",
    "Random Forest": "#16a34a",
    "Lasso": "#dc2626",
    "Mean Baseline": "#64748b",
}
MODEL_ORDER = ["Reference", "Ridge", "Random Forest", "Lasso", "Mean Baseline"]


def model_color():
    return alt.Color(
        "Model:N",
        scale=alt.Scale(domain=MODEL_ORDER, range=[MODEL_COLORS[n] for n in MODEL_ORDER]),
        legend=alt.Legend(title="Model", orient="top", columns=3),
    )


def model_line(data, x_field, y_field, x_title, y_title, zero=True, height=320):
    """Consistent model colors, markers, zoomed temperature axis and precise tooltips."""
    chart = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=46), strokeWidth=2.5).encode(
        x=alt.X(f"{x_field}:Q", title=x_title, axis=alt.Axis(tickMinStep=1 if x_field == "Sample" else 0.5)),
        y=alt.Y(f"{y_field}:Q", title=y_title, scale=alt.Scale(zero=zero)),
        color=model_color(),
        strokeDash=alt.StrokeDash("Model:N", scale=alt.Scale(domain=MODEL_ORDER, range=[[7, 4], [1, 0], [1, 0], [1, 0], [3, 3]]), legend=None),
        tooltip=[alt.Tooltip(f"{x_field}:Q", title=x_title), alt.Tooltip("Model:N"), alt.Tooltip(f"{y_field}:Q", title=y_title, format=".3f")],
    ).properties(height=height)
    return chart


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="KUAgent Plasma AI", page_icon="🔬", layout="wide")

@st.cache_data
def saved(name):
    return pd.read_csv(ROOT / f"{name}.csv")

final, oxygen, speed, matched = [saved(n) for n in ("final", "oxygen", "speed", "matched")]

st.title("KUAgent | Plasma AI")
st.caption("플라즈마 상태 진단 및 공정환경 변화에 따른 AI 예측 신뢰성 분석")
st.info("연구 데이터 기반 시연입니다. 실제 장비와 연동되지 않으며, 공정 제어 기능은 없습니다.")

page = st.sidebar.radio("메뉴", ["연구 소개", "AI 성능 분석", "모니터링"])
st.sidebar.markdown("[연구 데이터 출처](https://github.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics)")
st.sidebar.markdown("[원본 논문 DOI](https://doi.org/10.1109/TRPMS.2019.2910220)")
st.sidebar.caption("T-SUM 2026-2 | KUAgent")

if page != "모니터링":
    if "replay" in st.session_state:
        st.session_state.replay["running"] = False

if page == "연구 소개":
    a,b,c = st.columns(3)
    a.metric("학습 샘플", "1,258")
    b.metric("시험 샘플", "435")
    c.metric("입력 스펙트럼 채널", "51")
    st.subheader("왜 플라즈마 상태를 진단할까?")
    st.write("플라즈마는 기체가 에너지를 받아 전자와 이온 등을 포함하게 된 상태입니다. 플라즈마가 내는 빛의 강도를 파장에 따라 측정하는 OES(광방출 분광법)는 상태 정보를 추정하는 데 이용할 수 있습니다.")
    st.write("이 프로젝트는 공개 저온 대기압 플라즈마 실험 데이터의 51개 스펙트럼 채널에서 회전온도(Trot)와 진동온도(Tvib)를 예측합니다. 기준 온도는 원 연구에서 스펙트럼 피팅으로 얻은 값입니다.")
    st.subheader("연구 흐름")
    st.graphviz_chart('digraph {rankdir=LR; node [shape=box,style=rounded]; "OES 51개 채널" -> "모델 학습" -> "Trot / Tvib" -> "성능·속도 비교" -> "모니터링 모사";}')
    st.subheader("연구 질문")
    st.markdown("1. 기존 환경에서 정확한 모델이 새로운 시험 환경에서도 정확할까?\n2. 가스 조성별 오차는 어떻게 달라질까?\n3. 정확도와 계산 속도를 동시에 고려하면 어떤 모델이 적합할까?")
    st.subheader("모델 비교")
    st.markdown("- **Ridge**: 계수에 제약을 두는 선형 회귀.\n- **Random Forest**: 여러 결정 트리의 예측을 평균하는 비선형 회귀.\n- **Lasso**: 일부 계수를 0으로 만들 수 있는 회귀. 본 실험은 각 입력 채널의 1~4제곱 특성을 사용합니다.")
    st.subheader("연구 범위와 한계")
    st.write("선행 Lasso 연구를 근사 재현하고 세 모델 및 평균값 기준 모델을 비교했습니다. 별도 산업 장비에서 검증한 결과가 아니며 산소 농도만의 인과 효과를 입증하지 않았습니다. 예측 속도는 Colab에서 측정한 단일 샘플 모델 호출 시간입니다.")

elif page == "AI 성능 분석":
    st.caption("아래 수치는 저장된 Colab 실험 결과입니다. 현재 웹 서버에서 새롭게 측정한 값이 아닙니다.")
    target = st.radio("예측 대상", ["Trot", "Tvib"], horizontal=True)
    metric = st.radio("평가 지표", ["MAE (K)", "RMSE (K)", "R2"], horizontal=True)
    data = final[final.Target == target]
    st.subheader("환경별 예측 성능")
    st.bar_chart(data.pivot(index="Model", columns="Dataset", values=metric))
    st.caption("MAE·RMSE는 낮을수록 좋고, R²는 높을수록 좋습니다. 음수 R²는 해당 시험 정답 평균을 쓰는 상수 예측보다 제곱오차가 크다는 뜻입니다.")
    st.dataframe(data, hide_index=True, use_container_width=True)
    st.subheader("산소 농도별 MAE")
    sub = oxygen[oxygen.Target == target]
    st.altair_chart(model_line(sub.rename(columns={"O2 (%)": "Oxygen", "MAE (K)": "Error"}), "Oxygen", "Error", "O2 concentration (%)", "MAE (K)"), use_container_width=True)
    st.dataframe(sub, hide_index=True, use_container_width=True)
    st.subheader("동일 명목 공정 조건 비교")
    cond = matched[(matched.Target == target) & matched.Condition.isin(["Matched Normal", "O2 0.0%"])]
    st.bar_chart(cond.pivot(index="Model", columns="Condition", values="MAE (K)"))
    st.dataframe(cond, hide_index=True, use_container_width=True)
    st.caption("기본 데이터 중 Power=2.0, Gas Flow=1.5, Substrate=1인 14개와 산소 시험의 0% 그룹 24개 비교. 측정된 조건이 같더라도 표본 및 다른 요인이 다를 수 있습니다.")
    st.subheader("예측 속도와 모델 선택")
    st.bar_chart(speed.set_index("Model")[["Median Time (ms)", "P95 Time (ms)"]])
    st.dataframe(speed, hide_index=True, use_container_width=True)
    limit = st.slider("가상 P95 시간 요구 조건 (ms)", 1.0, 100.0, 10.0, step=0.5)
    eligible = data.merge(speed, on="Model")
    eligible = eligible[eligible["P95 Time (ms)"] <= limit]
    for ds in ("Normal Test", "O2 Test"):
        choices = eligible[eligible.Dataset == ds].sort_values("MAE (K)")
        if choices.empty:
            st.warning(ds + ": 조건 충족 모델 없음")
        else:
            best = choices.iloc[0]
            st.success(f"{ds}: {best.Model} | MAE {best['MAE (K)']:.3f} K | P95 {best['P95 Time (ms)']:.3f} ms")
    st.caption("비교 기준은 MAE 최소화이며 10ms는 예시일 뿐 실제 공정 사양이 아닙니다. 시험 결과 기반 탐색적 선택으로 독립 검증이 필요합니다.")

else:
    st.subheader("실시간 모니터링 모사")
    st.write("원본 실험 CSV를 불러와 Colab과 같은 세 모델을 학습한 뒤, 저장된 시험 샘플을 순차 재생합니다.")
    if "model_session" not in st.session_state:
        st.warning("원본 데이터 및 사용 권한이 확인된 경우에만 데이터를 불러오세요. 기본 배포 파일에는 원본 CSV가 포함되지 않습니다.")
        method = st.radio("데이터 준비", ["원본 저장소에서 가져오기", "CSV 직접 선택"])
        allowed = st.checkbox("연구 데이터의 사용 권한과 공개 시연 허용 범위를 확인했습니다.")
        uploads = []
        if method == "CSV 직접 선택":
            uploads = [st.file_uploader(name, type="csv", key=name) for name in FILES]
        if st.button("데이터 불러오기 및 모델 학습", disabled=not allowed or (method=="CSV 직접 선택" and not all(uploads))):
            try:
                with st.spinner("데이터 확인 및 모델 학습 중..."):
                    payloads = fetch_original() if method.startswith("원본") else [f.getvalue() for f in uploads]
                    st.session_state.model_session = make_session(payloads)
                st.rerun()
            except Exception as exc:
                st.error(f"데이터 또는 모델 학습 오류: {exc}")
        st.stop()

    models, test, o2 = st.session_state.model_session
    if st.button("데이터 초기화"):
        st.session_state.pop("model_session", None)
        st.session_state.pop("replay", None)
        st.rerun()
    st.caption(f"현재 메모리 데이터: Normal {len(test)}개, O₂ {len(o2)}개. 아래 예측 시간은 현재 웹 서버의 측정값입니다.")
    a,b,c,d = st.columns(4)
    dataset = a.selectbox("시험 데이터", ["O2 Test", "Normal Test"])
    gas = b.selectbox("산소 농도 (%)", sorted(o2[56].unique()), disabled=dataset=="Normal Test")
    target = c.selectbox("예측 대상", ["Tvib", "Trot"])
    interval = d.select_slider("재생 간격 (초)", options=[0.5, 1.0, 1.5, 2.0], value=1.0)
    zoom_temp = st.checkbox("온도 그래프 Y축 자동 확대 (0 K 제외)", value=True, key="zoom_temp")
    selected = test if dataset == "Normal Test" else o2[o2[56] == gas]
    selected = selected.head(30).reset_index(drop=True)
    if selected.empty:
        st.warning("선택된 샘플이 없습니다.")
        st.stop()
    fingerprint = (dataset, float(gas), target)
    if "replay" not in st.session_state or st.session_state.replay["key"] != fingerprint:
        st.session_state.replay = dict(key=fingerprint, cursor=0, history=[], running=False, last=None, rows=None)
    replay = st.session_state.replay
    a,b,c = st.columns(3)
    if a.button("모니터링 시작", type="primary", use_container_width=True):
        replay.update(cursor=0, history=[], running=True, last=None, rows=None)
    if b.button("중지", use_container_width=True):
        replay["running"] = False
    if c.button("다음 샘플", disabled=replay["running"] or replay["cursor"] >= len(selected), use_container_width=True):
        replay["last"] = None
        rows = predict_sample(models, selected.iloc[[replay["cursor"]]], target)
        replay["history"].append({"Sample": replay["cursor"]+1, "Reference": rows["Reference (K)"].iloc[0],
                                  **dict(zip(rows.Model, rows["Prediction (K)"]))})
        replay["rows"] = rows
        replay["cursor"] += 1

    @st.fragment(run_every=interval if replay["running"] else None)
    def display_monitor():
        state = st.session_state.replay
        if state["running"] and state["cursor"] < len(selected):
            if state["last"] is None or time.monotonic() - state["last"] >= interval * 0.9:
                ix = state["cursor"]
                rows = predict_sample(models, selected.iloc[[ix]], target)
                state["history"].append({"Sample": ix+1, "Reference": rows["Reference (K)"].iloc[0],
                                        **dict(zip(rows.Model, rows["Prediction (K)"]))})
                state.update(rows=rows, cursor=ix+1, last=time.monotonic())
        if state["running"] and state["cursor"] >= len(selected):
            state["running"] = False
            st.rerun()
        status = "재생 중" if state["running"] else ("재생 완료" if state["cursor"] == len(selected) else "대기 / 중지")
        st.progress(state["cursor"]/len(selected), text=f"{status}: {state['cursor']}/{len(selected)}")
        if state["rows"] is None:
            st.info("모니터링 시작 또는 다음 샘플을 선택하세요.")
            return
        rows = state["rows"]
        cols = st.columns(4)
        cols[0].metric("Reference (K)", f"{rows['Reference (K)'].iloc[0]:.2f}")
        for col, (_, row) in zip(cols[1:], rows.iterrows()):
            col.metric(row.Model, f"{row['Prediction (K)']:.2f} K", f"오차 {row['Absolute Error (K)']:.2f} K", delta_color="off")
        st.subheader("모델별 온도 예측 추이 (K)")
        history = pd.DataFrame(state["history"])
        series = history.melt(id_vars="Sample", var_name="Model", value_name="Temperature")
        st.altair_chart(model_line(series, "Sample", "Temperature", "Sample sequence", "Temperature (K)", zero=not zoom_temp, height=360), use_container_width=True)
        st.caption("파란 점선은 기준값(Reference)입니다. 자동 확대 시 Y축은 0 K부터 시작하지 않습니다. 비교할 때 축의 범위를 함께 확인하세요.")

        st.subheader("모델별 절대 오차 추이 (K)")
        errors = history[["Sample", *MODELS]].copy()
        for name in MODELS:
            errors[name] = (errors[name] - history["Reference"]).abs()
        error_series = errors.melt(id_vars="Sample", var_name="Model", value_name="Error")
        st.altair_chart(model_line(error_series, "Sample", "Error", "Sample sequence", "Absolute error (K)", height=270), use_container_width=True)

        left, right = st.columns([3, 2])
        with left:
            st.subheader("현재 OES 스펙트럼")
            x = selected.iloc[state["cursor"]-1, :51].to_numpy()
            spectrum = pd.DataFrame({"Channel": range(1,52), "Intensity": x})
            st.altair_chart(alt.Chart(spectrum).mark_line(color="#2563eb", strokeWidth=2.5).encode(
                x=alt.X("Channel:Q", title="Spectral channel"),
                y=alt.Y("Intensity:Q", title="Normalized intensity", scale=alt.Scale(zero=True)),
                tooltip=["Channel:Q", alt.Tooltip("Intensity:Q", format=".4f")],
            ).properties(height=280), use_container_width=True)
        with right:
            st.subheader("현재 샘플 오차 (K)")
            bar_data = rows[["Model", "Absolute Error (K)"]].rename(columns={"Absolute Error (K)": "Error"})
            bar = alt.Chart(bar_data).mark_bar(size=28).encode(
                x=alt.X("Error:Q", title="Absolute error (K)", scale=alt.Scale(zero=True)),
                y=alt.Y("Model:N", title=None, sort=list(MODELS)),
                color=model_color(),
                tooltip=["Model:N", alt.Tooltip("Error:Q", format=".3f")],
            )
            labels = bar.mark_text(align="left", dx=4, color="#64748b").encode(text=alt.Text("Error:Q", format=".2f"), color=alt.value("#64748b"))
            st.altair_chart((bar + labels).properties(height=230), use_container_width=True)
        st.dataframe(rows.round(3), hide_index=True, use_container_width=True)
        st.caption("가로축은 저장된 샘플 순번이며 실제 시간 측정 기록이 아닙니다. 지연 시간은 모델 호출만 포함합니다.")
    display_monitor()
