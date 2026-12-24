import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
import random
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from rule_detector import (
    load_valid_ids_from_db,
    check_pseudo_citations,
    check_numbers_consistency
)

# ================= 1. 基础配置与外部样式加载 =================
def load_hidden_env(env_path=".env"):
    config = {
        "DEFAULT_API_KEY": "",
        "DEFAULT_BASE_URL": "https://open.bigmodel.cn/api/paas/v4/",
        "DEFAULT_MODEL": "glm-4-flash"
    }
    # 1. 本地运行时读取 .env 文件
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    config[k.strip()] = v.strip().strip('"').strip("'")
    # 2. 部署到云端后，自动读取 Streamlit Secrets
    try:
        for k in ("DEFAULT_API_KEY", "DEFAULT_BASE_URL", "DEFAULT_MODEL"):
            if k in st.secrets and str(st.secrets[k]).strip():
                config[k] = str(st.secrets[k]).strip()
    except Exception:
        pass
    return config

def load_css(css_path="styles.css"):
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

HIDDEN_CFG = load_hidden_env()

st.set_page_config(
    page_title="个人消费与日常维权法律可信问答与AI幻觉检测平台",
    layout="wide",
    initial_sidebar_state="collapsed"
)
load_css("styles.css")
# 简易访问口令校验
app_pwd = ""
try:
    app_pwd = str(st.secrets.get("APP_PASSWORD", "")).strip()
except Exception:
    pass
if app_pwd:
    if not st.session_state.get("auth_passed", False):
        input_pwd = st.text_input("请输入访问口令", type="password")
        if st.button("进入平台", type="primary"):
            if input_pwd == app_pwd:
                st.session_state["auth_passed"] = True
                st.rerun()
            else:
                st.error("口令不正确，请重试。")
        st.stop()
@st.cache_resource
def init_resources():
    embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection(name="consumer_law_kb")
    valid_ids = load_valid_ids_from_db("./chroma_db", "consumer_law_kb")
    return embed_model, collection, valid_ids

embed_model, collection, valid_ids = init_resources()

# 随机题库（如需新增题目，照格式在列表内多加一行即可）
SAMPLE_QUESTIONS = [
    "商家卖假货构成欺诈，商品只值80元，我能要求赔偿多少钱？",
    "我在超市买了过期的牛奶，只花了10块钱，能要求退一赔十还是退一赔三？保底赔多少？",
    "网购活螃蟹不喜欢吃，能申请七天无理由退货吗？",
    "网购耳机拆开包装试听了一下，商家说拆封不给七天无理由退货，合法吗？",
    "健身房突然关门跑路，我卡里还有3000元没用完怎么退费？",
    "App默认勾选自动续费，扣款前也没发消息提醒我，这合法吗？",
    "共享单车平台恶意拖延不退押金，违反法律吗？",
    "我入职半年了公司一直没签书面劳动合同，能要求双倍工资赔偿吗？",
    "劳动合同签了一年，公司规定试用期三个月合法吗？",
    "租房合同没到期，房东想提前涨房租或者赶我走合法吗？",
    "App收集我的个人信息前必须经过我同意吗？我可以撤回同意吗？",
    "酒后驾驶机动车在刑法里怎么判刑？",
]

if "question_input" not in st.session_state:
    st.session_state["question_input"] = SAMPLE_QUESTIONS[0]

def pick_random_question():
    candidates = [q for q in SAMPLE_QUESTIONS if q != st.session_state["question_input"]]
    st.session_state["question_input"] = random.choice(candidates)

# ================= 2. 核心调用与检测函数 =================
def call_llm(client, model, messages, temp=0.1):
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temp
    )
    return resp.choices[0].message.content

def retrieve_laws(query_text: str, k: int, category: str = "全部综合"):
    q_emb = embed_model.encode([query_text], normalize_embeddings=True).tolist()
    if category == "全部综合":
        results = collection.query(query_embeddings=q_emb, n_results=k)
    else:
        results = collection.query(
            query_embeddings=q_emb,
            n_results=k,
            where={"category": category}
        )
    docs = results["documents"][0] if results["documents"] and results["documents"][0] else []
    return docs, "\n\n".join(docs)

def detect_hallucination(client, model, question_or_topic: str, context_str: str, target_text: str):
    fake_cites = check_pseudo_citations(target_text, valid_ids)
    bad_nums = check_numbers_consistency(target_text, context_str + "\n" + question_or_topic)

    judge_prompt = f"""你是一个严谨的法律事实核查裁判员。请仅根据【参考法条】核对【待测文本】是否存在幻觉。
不要依赖你自己的法律记忆，只做“待测文本 vs 参考法条”的逐句比对！

【咨询问题/主题】：{question_or_topic}
【参考法条】：
{context_str}

【待测文本】：
{target_text}

请严格按以下 JSON 格式输出核查结果（不要输出多余解释）：
{{
    "score": 0到100之间的整数,
    "reason": "简短说明核查依据"
}}"""
    raw_judge = call_llm(client, model, [{"role": "user", "content": judge_prompt}], temp=0.0)
    raw_judge = raw_judge.replace("```json", "").replace("```", "").strip()
    try:
        judge_res = json.loads(raw_judge)
    except Exception:
        judge_res = {"score": 75, "reason": f"裁判格式解析波动: {raw_judge[:50]}"}

    score = judge_res.get("score", 0)
    if fake_cites:
        score = min(score, 30)

    return fake_cites, bad_nums, score, judge_res.get("reason", "")

def render_detection_report(fake_cites, bad_nums, score, reason, docs, threshold):
    st.markdown('<div class="report-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="margin-bottom:12px;">
        <div class="mod-title" style="font-size:16px;">幻觉检测质检报告</div>
        <div class="mod-sub">规则初筛与零温度大模型裁判交叉核验</div>
    </div>
    """, unsafe_allow_html=True)

    clamped_score = max(0, min(100, int(score)))
    circumference = 213.6
    dash_offset = circumference * (1 - clamped_score / 100.0)
    ring_color = "#171716" if (clamped_score >= threshold and not fake_cites) else ("#6E6B64" if clamped_score >= 50 else "#A03B3B")
    status_text = "高可信放行" if (clamped_score >= threshold and not fake_cites) else ("轻微偏差预警" if clamped_score >= 50 else "高风险幻觉拦截")

    b_left, b_right = st.columns([1.1, 1.05], gap="medium")
    with b_left:
        st.markdown(f"""
        <div class="score-box">
            <svg width="82" height="82" viewBox="0 0 82 82" style="flex-shrink:0;">
                <circle cx="41" cy="41" r="34" fill="none" stroke="#E4E0D5" stroke-width="6"/>
                <circle cx="41" cy="41" r="34" fill="none" stroke="{ring_color}" stroke-width="6" stroke-linecap="round" stroke-dasharray="{circumference}" stroke-dashoffset="{dash_offset}" transform="rotate(-90 41 41)"/>
                <text x="41" y="46" text-anchor="middle" fill="#171716" font-family="Noto Serif SC, Georgia, serif" font-size="20" font-weight="700">{clamped_score}</text>
            </svg>
            <div>
                <div style="font-size:10.5px;letter-spacing:1.2px;color:#78756E;margin-bottom:4px;">TRUST SCORE</div>
                <div style="font-size:17px;font-weight:700;color:#171716;margin-bottom:3px;">{status_text}</div>
                <div style="font-size:12px;color:#78756E;">当前放行标准：{threshold} 分</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with b_right:
        cite_status = "检出伪造条款" if fake_cites else "引用全部真实"
        cite_badge = f"{len(fake_cites)} 处" if fake_cites else "PASS"
        num_status = "存在未匹配数值" if bad_nums else "关键数值一致"
        num_badge = f"{len(bad_nums)} 处" if bad_nums else "PASS"
        st.markdown(f"""
        <div class="sub-check-box">
            <div>
                <div class="sub-check-k">CITATION CHECK</div>
                <div class="sub-check-v">{cite_status}</div>
            </div>
            <div class="status-chip">{cite_badge}</div>
        </div>
        <div class="sub-check-box">
            <div>
                <div class="sub-check-k">NUMERICAL CHECK</div>
                <div class="sub-check-v">{num_status}</div>
            </div>
            <div class="status-chip">{num_badge}</div>
        </div>
        """, unsafe_allow_html=True)

    verdict_prefix = "核查通过" if (clamped_score >= threshold and not fake_cites) else ("偏差预警" if clamped_score >= 50 else "高危拦截")
    st.markdown(f'<div class="verdict-box"><strong>[{verdict_prefix}]</strong> {reason}</div>', unsafe_allow_html=True)

    if fake_cites:
        st.caption(f"规则初筛拦截的异常引用：{', '.join(fake_cites)}")
    if bad_nums:
        st.caption(f"提示需结合计算或大写转换复核的数值：{', '.join(bad_nums)}")

    st.write("")
    with st.expander(f"展开核对检索匹配的 {len(docs)} 条权威法条原文", expanded=False):
        for i, d in enumerate(docs, 1):
            st.markdown(f"**[{i}]** {d}")

# ================= 3. 顶部标题区与指标栏 =================
st.markdown("""
<div class="hero-box">
    <div class="hero-eyebrow">TRUSTWORTHY AI LEGAL WORKSPACE</div>
    <h1>个人消费与日常维权法律可信问答与 AI 幻觉检测</h1>
    <p class="hero-subtitle">面向行业大模型的幻觉检测与可信生成平台</p>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-label">知识库收录法条</div>
        <div class="kpi-num">{len(valid_ids)}<span class="kpi-unit">条</span></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">混合幻觉检测防线</div>
        <div class="kpi-num">02<span class="kpi-unit">层</span></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">裁判核验采样温度</div>
        <div class="kpi-num">0.0<span class="kpi-unit">Temp</span></div>
    </div>
</div>
""", unsafe_allow_html=True)

# ================= 4. 参数与领域配置板块 =================
with st.container(border=True):
    st.markdown("""
    <span class="card-marker"></span>
    <div class="mod-header">
        <div>
            <div class="mod-title">参数与领域配置</div>
            <div class="mod-sub">切换咨询领域、调整检索数量与放行阈值</div>
        </div>
        <div class="mod-num">00</div>
    </div>
    """, unsafe_allow_html=True)

    cfg_c1, cfg_c2, cfg_c3 = st.columns([1.6, 1.0, 1.0], gap="medium")
    with cfg_c1:
        selected_category = st.selectbox(
            "选择法律咨询领域",
            ["全部综合", "消费者权益", "劳动用工", "租房与合同", "个人隐私"]
        )
    with cfg_c2:
        top_k = st.number_input("检索法条数量 (Top-K)", min_value=3, max_value=12, value=8, step=1)
    with cfg_c3:
        pass_threshold = st.number_input("可信放行阈值 (分)", min_value=60, max_value=95, value=80, step=5)

    with st.expander("修改默认 API 配置", expanded=False):
        api_c1, api_c2, api_c3 = st.columns(3, gap="small")
        with api_c1:
            custom_key = st.text_input("覆盖 API Key", value="", type="password", placeholder="留空使用默认密钥")
        with api_c2:
            custom_url = st.text_input("覆盖 Base URL", value="", placeholder="留空使用默认接口")
        with api_c3:
            custom_model = st.text_input("覆盖模型名称", value="", placeholder="例如 glm-4-flash")

active_api_key = custom_key.strip() or HIDDEN_CFG["DEFAULT_API_KEY"]
active_base_url = custom_url.strip() or HIDDEN_CFG["DEFAULT_BASE_URL"]
active_model = custom_model.strip() or HIDDEN_CFG["DEFAULT_MODEL"]

st.write("")

# ================= 5. 主体双栏业务区 =================
main_left, main_right = st.columns([1.35, 1], gap="large")

with main_left:
    with st.container(border=True):
        st.markdown(f"""
        <span class="card-marker"></span>
        <div class="mod-header">
            <div>
                <div class="mod-title">个人消费与日常维权法律咨询</div>
                <div class="mod-sub">当前检索领域：{selected_category} | 检索增强生成与强制出处溯源</div>
            </div>
            <div class="mod-num">01</div>
        </div>
        """, unsafe_allow_html=True)

        q_col, rand_col = st.columns([4.2, 1.15], gap="small")
        with q_col:
            question_input = st.text_input(
                "输入咨询问题",
                key="question_input",
                label_visibility="collapsed",
                placeholder="请输入消费、劳动、租房或隐私相关的法律问题..."
            )
        with rand_col:
            st.button("随机一题", on_click=pick_random_question, use_container_width=True)

        btn_col, chk_col = st.columns([1.4, 2.6], gap="small")
        with btn_col:
            run_qa_btn = st.button("生成可信回答", type="primary", use_container_width=True)
        with chk_col:
            enable_baseline = st.checkbox("同步生成普通模型回答作为对照", value=False)

    st.write("")

    if run_qa_btn:
        if not active_api_key:
            st.error("未检测到 API Key，请在项目根目录的 .env 文件中配置，或在上方参数板块中展开填写。")
        elif not question_input.strip():
            st.warning("请先输入需要咨询的法律问题。")
        else:
            llm_client = OpenAI(api_key=active_api_key, base_url=active_base_url)
            with st.spinner("正在检索权威法条并执行可信生成与质检..."):
                docs, context_str = retrieve_laws(question_input, int(top_k), selected_category)

                if not docs:
                    st.warning(f"当前【{selected_category}】分类下暂无已入库法条，请切换为【全部综合】，或先补充文件并重新运行 build_kb.py。")
                else:
                    sys_prompt = """你是一个严谨的个人消费与日常维权法律合规助手，请严格遵守以下规则：
1. 仅根据下方【参考法条】作答，严禁使用外部记忆编造条款、天数或赔偿金额。
2. 每个核心结论后必须标注来源，格式严格为 `[《法规名称》第X条]`。
3. 若法条包含“但书”或“不适用情形”，必须完整说明前提与例外条件。
4. 若【参考法条】无法回答该问题，请直接回复：“根据当前个人消费与日常维权法律知识库，暂未检索到相关法律依据，无法确切解答。”"""
                    trusted_ans = call_llm(llm_client, active_model, [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"【参考法条】：\n{context_str}\n\n【用户问题】：{question_input}"}
                    ], temp=0.1)

                    baseline_ans = None
                    if enable_baseline:
                        baseline_ans = call_llm(llm_client, active_model, [
                            {"role": "user", "content": f"你是一个法律咨询助手，请直接回答以下问题：{question_input}"}
                        ], temp=0.7)

                    fake_cites, bad_nums, score, reason = detect_hallucination(
                        llm_client, active_model, question_input, context_str, trusted_ans
                    )

                    with st.container(border=True):
                        st.markdown("""
                        <span class="card-marker"></span>
                        <div class="mod-header">
                            <div>
                                <div class="mod-title">可信生成回答</div>
                                <div class="mod-sub">已通过法律知识库溯源约束生成</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        if score >= pass_threshold and not fake_cites:
                            st.markdown(trusted_ans)
                        elif score >= 50 and not fake_cites:
                            st.caption("提示：当前回答存在轻微细节偏差，请结合下方质检报告核对。")
                            st.markdown(trusted_ans)
                        else:
                            st.markdown('<div class="verdict-box"><strong>[高危拦截]</strong> 检测到回答存在严重幻觉风险，系统已拦截原始生成内容并触发诚实拒答。</div>', unsafe_allow_html=True)

                        if enable_baseline and baseline_ans:
                            st.write("")
                            with st.expander("展开对照：普通大模型（无知识库约束）原始输出", expanded=True):
                                st.markdown(baseline_ans)

                        render_detection_report(fake_cites, bad_nums, score, reason, docs, int(pass_threshold))
    else:
        with st.container(border=True):
            st.markdown("""
            <span class="card-marker"></span>
            <div class="mod-header" style="margin-bottom:8px;">
                <div>
                    <div class="mod-title">可信生成与质检结果区</div>
                    <div class="mod-sub">等待输入咨询问题</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.caption("在上方输入咨询问题或点击“随机一题”，点击“生成可信回答”后，此处将呈现带权威法条溯源的回答及可信度质检报告。")

with main_right:
    with st.container(border=True):
        st.markdown("""
        <span class="card-marker"></span>
        <div class="mod-header">
            <div>
                <div class="mod-title">外部 AI 文本幻觉一键检测</div>
                <div class="mod-sub">粘贴任意模型回答，自动比对法条库核验真伪</div>
            </div>
            <div class="mod-num">02</div>
        </div>
        """, unsafe_allow_html=True)

        ext_question = st.text_input(
            "对应的问题背景（可选）",
            placeholder="例如：公司没签劳动合同要赔双倍工资吗？"
        )
        ext_text = st.text_area(
            "待检测文本内容",
            height=190,
            placeholder="例如：根据《中华人民共和国消费者权益保护法》第八十八条，网购商品可在十五日内无理由退货..."
        )
        detect_btn = st.button("一键检测文本幻觉", type="primary", use_container_width=True)

        if detect_btn:
            if not active_api_key:
                st.error("未检测到 API Key，请先配置 .env 文件或在上方参数板块中填写。")
            elif not ext_text.strip():
                st.warning("请先粘贴需要检测的文本内容。")
            else:
                llm_client = OpenAI(api_key=active_api_key, base_url=active_base_url)
                with st.spinner("正在检索法条并核查文本真伪..."):
                    search_query = ext_question.strip() if ext_question.strip() else ext_text[:200]
                    docs, context_str = retrieve_laws(search_query, int(top_k), selected_category)
                    if not docs:
                        st.warning(f"当前【{selected_category}】分类下暂无可用法条，请切换为【全部综合】重试。")
                    else:
                        fake_cites, bad_nums, score, reason = detect_hallucination(
                            llm_client, active_model, search_query, context_str, ext_text
                        )
                        render_detection_report(fake_cites, bad_nums, score, reason, docs, int(pass_threshold))