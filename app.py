import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

SOFTWARE_NAME = "老年髋部骨折后二次脆性骨折风险预测与评估软件"
VERSION = "V1.0"

st.set_page_config(page_title=f"{SOFTWARE_NAME} {VERSION}", page_icon="🦴", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 3rem;}
.hero {background:linear-gradient(115deg,#123b4b,#1b6170);color:white;padding:30px 34px;
       border-radius:18px;margin-bottom:22px;}
.hero h1 {color:white!important;font-size:1.85rem;margin:0 0 12px;}
.hero p {color:#e4f3f5;margin:0;line-height:1.8;}
.section-head {font-size:1.15rem;font-weight:700;color:#14536a;
               border-left:4px solid #1b8591;padding-left:12px;margin:22px 0 12px;}
[data-testid="stMetric"] {background:#edf7f8;border:1px solid #cde4e8;
                         padding:22px;border-radius:14px;}
[data-testid="stMetricValue"] {color:#126575;}
</style>
""", unsafe_allow_html=True)
st.markdown(
    f'<div class="hero"><h1>🦴 {SOFTWARE_NAME}</h1>'
    f'<p>{VERSION}　|　Fine-Gray竞争风险模型　|　Landmark动态风险预测</p></div>',
    unsafe_allow_html=True,
)
st.info("本系统用于预测模型研究及风险评估。结果为统计模型估计值，仅作为临床诊疗决策的参考。")

model_path = Path(__file__).with_name("finegray_model.json")
if not model_path.is_file():
    st.error("未找到finegray_model.json。请先运行R模型参数导出程序，并将生成的JSON文件放在app.py所在目录。")
    st.stop()

try:
    with model_path.open("r", encoding="utf-8") as f:
        model = json.load(f)
except (OSError, ValueError) as exc:
    st.error(f"无法读取模型参数文件：{exc}")
    st.stop()

landmarks = model.get("landmarks")
if not isinstance(landmarks, dict) or not all(str(k) in landmarks for k in (1, 3)):
    st.error("模型文件缺少术后1个月或3个月Landmark模型参数。")
    st.stop()

st.markdown('<div class="section-head">01 · 评估时间节点</div>', unsafe_allow_html=True)
landmark = st.radio(
    "评估时间点", [1, 3],
    format_func=lambda v: f"术后{v}个月",
    horizontal=True,
)
st.info(f"适用条件：在术后{landmark}个月评估时，患者仍处于随访中、存活，且尚未发生研究定义的二次脆性骨折。")

st.markdown('<div class="section-head">02 · 患者基本信息与功能恢复评估</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("**患者基本信息**")
    age = st.number_input("年龄（岁）", min_value=65, max_value=110, value=79, step=1)
    female = st.selectbox("性别", ["女", "男"])
    cci = st.number_input("Charlson合并症指数（CCI）", min_value=0, max_value=20, value=2, step=1)
    prior = st.selectbox("既往脆性骨折史", ["无", "有"])
with c2:
    st.markdown("**功能状态评分**")
    bi_pre = st.number_input("骨折前BI评分（0–100）", min_value=0, max_value=100, value=90, step=5)
    fim_pre = st.number_input("骨折前FIM-L评分（2–14）", min_value=2, max_value=14, value=12, step=1)
    bi_now = st.number_input(f"术后{landmark}个月BI评分（0–100）", min_value=0, max_value=100, value=70, step=5)
    fim_now = st.number_input(f"术后{landmark}个月FIM-L评分（2–14）", min_value=2, max_value=14, value=9, step=1)

features = {
    "age_years": float(age),
    "female_1_yes": float(female == "女"),
    "CCI": float(cci),
    "prior_fragility_fracture_1_yes": float(prior == "有"),
    "barthel_prefracture_0_100": float(bi_pre),
    "fim_l_prefracture_2_14": float(fim_pre),
    "bi_recovery": (float(bi_now) - float(bi_pre)) / 10.0,
    "fim_recovery": float(fim_now) - float(fim_pre),
}

m = landmarks[str(landmark)]
if not isinstance(m, dict) or not isinstance(m.get("predictors"), dict):
    st.error("当前时间点的模型系数格式不正确。")
    st.stop()

coefficients = m["predictors"]
if not coefficients:
    st.error("模型系数为空，无法预测。")
    st.stop()

missing = set(coefficients) - set(features)
if missing:
    st.error(f"模型包含尚未实现的预测变量：{sorted(missing)}")
    st.stop()

try:
    beta = {k: float(v) for k, v in coefficients.items()}
    h0 = float(m["baseline_cum_subhazard"])
    if not all(math.isfinite(v) for v in beta.values()):
        raise ValueError("模型系数包含非有限数值")
    if not math.isfinite(h0) or h0 < 0:
        raise ValueError("基线累积亚分布风险必须是有限非负数")
    eta = sum(beta[k] * features[k] for k in beta)
    if not math.isfinite(eta):
        raise ValueError("线性预测值不是有限数值")
    # 数值稳定计算：极高线性预测值对应接近100%的累计发生概率。
    if h0 == 0:
        risk = 0.0
    elif math.log(h0) + eta > 35:
        risk = 1.0
    else:
        risk = -math.expm1(-math.exp(math.log(h0) + eta))
    risk = min(max(risk, 0.0), 1.0)
except (KeyError, TypeError, ValueError, OverflowError) as exc:
    st.error(f"模型参数或风险计算异常：{exc}")
    st.stop()

st.divider()
st.markdown('<div class="section-head">03 · 个体化风险预测结果</div>', unsafe_allow_html=True)
st.metric("预测至术后12个月的二次脆性骨折累积发生概率", f"{risk * 100:.1f}%")
st.progress(risk)
st.caption(f"预测区间：术后{landmark}个月至术后12个月；死亡作为竞争事件处理。")
st.caption("上述结果为模型估计概率，不代表个体实际结局。模型适用范围和验证状态应以对应研究报告为准。")

st.markdown('<div class="section-head">04 · 模型说明与计算明细</div>', unsafe_allow_html=True)
with st.expander("查看模型计算明细"):
    st.write(f"BI评分变化：{bi_now - bi_pre:+.0f}分；BI恢复变量：{features['bi_recovery']:+.2f}（每10分）")
    st.write(f"FIM-L评分变化：{fim_now - fim_pre:+.0f}分")
    st.write(f"线性预测值：{eta:.8f}；基线累积亚分布风险：{h0:.8f}")
    st.latex(r"F_1(t\\mid x)=1-\\exp\\{-H_{10}(t)\\exp(\\beta^\\top x)\\}")
    st.dataframe(
        pd.DataFrame([
            {"预测变量": k, "变量值": features[k], "模型系数": beta[k]}
            for k in beta
        ]),
        hide_index=True,
        use_container_width=True,
    )

st.divider()
st.caption(f"{SOFTWARE_NAME} {VERSION} · 请结合模型适用条件及验证结果审慎解读。")


st.divider()

st.markdown("""
<div style="
    text-align: center;
    color: #526779;
    font-size: 14px;
    line-height: 2;
    padding: 15px 0 25px 0;
">
    <strong>开发单位：</strong>河北省骨科医院<br>
    <strong>开发人员：</strong>任家辰、李秀婷、朱燕宾、刘梦圆<br>
    <strong>联系方式：</strong>
    <a href="mailto:37400525@hebmu.edu.cn"
       style="color: #16788A; text-decoration: none;">
       37400525@hebmu.edu.cn
    </a>
</div>
""", unsafe_allow_html=True)
