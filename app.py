"""MAR - Multi-Agent Research Studio.  Run: streamlit run app.py --theme.base dark --theme.primaryColor '#E50914'"""
import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv


load_dotenv(override=True)

MODEL = "gemini-3.8-flash"  # keep the same as in agents.py
SAMPLES = [
    "Latest breakthroughs in solid-state batteries",
    "How AI agents are changing workflow automation",
    "India's semiconductor manufacturing roadmap",
]
STEPS = ["🔍 Step 1: Search Agent", "📖 Step 2: Reader Agent",
         "✍️ Step 3: Writer Chain", "⚖️ Step 4: Critic Chain"]

st.set_page_config(page_title="MAR Research Studio", page_icon="🔬", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&family=JetBrains+Mono:wght@400;600&display=swap');
.stApp{background:#000000;color:#FFFFFF}
.stApp, .stApp input, .stApp button, .stApp p, .stApp li{font-family:'Inter',sans-serif}
code,pre,.mono{font-family:'JetBrains Mono',monospace!important}
h1,h2,h3,h4,p,li,label{color:#FFFFFF}
#MainMenu,footer,[data-testid="stToolbarActions"],[data-testid="stAppDeployButton"],[data-testid="stDecoration"]{display:none}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1100px;padding-top:2.5rem}
section[data-testid="stSidebar"]{background:#0A0A0A;border-right:1px solid rgba(255,255,255,.14)}
.hero h1{font-size:clamp(1.8rem,4vw,2.8rem);font-weight:800;letter-spacing:-.03em;margin:0;
 color:#FFFFFF;border-left:6px solid #E50914;padding:0 0 0 .8rem}
.hero p{color:#BFBFBF;margin:.2rem 0 1.2rem}
[data-testid="stForm"],[data-testid="stExpander"],.src,.scorebox,
.st-key-report,.st-key-strengths,.st-key-improve,.st-key-verdict,.st-key-scraped{
 background:#0F0F0F;border:1px solid rgba(255,255,255,.14);border-radius:14px;backdrop-filter:blur(12px)}
.st-key-report,.st-key-strengths,.st-key-improve,.st-key-verdict,.st-key-scraped{padding:1.3rem 1.5rem}
.st-key-strengths{border-top:3px solid #FFFFFF}.st-key-improve{border-top:3px solid #FF3B3B}
.st-key-verdict{border-top:3px solid #E50914}
.stTextInput input{background:#000000;color:#FFFFFF}
.stButton button,.stDownloadButton button,.stFormSubmitButton button{
 background:#111111;color:#FFFFFF;border:1px solid rgba(255,255,255,.12);border-radius:10px}
.stFormSubmitButton button,.stDownloadButton button{
 background:#E50914;color:#FFFFFF;border:0;font-weight:600}
.stFormSubmitButton button p,.stDownloadButton button p{color:#FFFFFF;font-weight:600}
button:focus-visible{outline:2px solid #FF3B3B!important}
[data-baseweb="tab-highlight"]{background:#FF3B3B}
.pill{display:flex;align-items:center;gap:.5rem;padding:.45rem .8rem;margin-bottom:.5rem;border-radius:99px;
 border:1px solid;font-size:.8rem}
.ok{color:#FFFFFF;border-color:rgba(255,255,255,.4);background:rgba(255,255,255,.06)}
.bad{color:#FF3B3B;border-color:rgba(229,9,20,.6);background:rgba(229,9,20,.15)}
.src{padding:1rem 1.2rem;margin-bottom:.7rem;overflow-wrap:anywhere}
.src a{color:#FF3B3B;font-size:.8rem}.src div{color:#BFBFBF;font-size:.85rem;margin-top:.3rem}
.scorebox{padding:1.2rem 1.5rem;margin-bottom:1rem}
.track{height:12px;background:#000000;border-radius:99px;overflow:hidden;margin-top:.8rem}
.fill{height:100%;background:#E50914}
.badge{padding:.25rem .8rem;border-radius:99px;font-size:.8rem;margin-left:.8rem;border:1px solid}
.steps{list-style:none;padding:0!important;margin:0 0 1.2rem!important;border:1px solid rgba(255,255,255,.14);border-radius:14px;background:#0F0F0F}
.steps li{display:flex;align-items:center;gap:.9rem;margin:0!important;padding:.85rem 1.1rem;border-bottom:1px solid rgba(255,255,255,.1)}
.steps li:last-child{border-bottom:0}
.mark{width:26px;height:26px;flex:none;border-radius:50%;border:2px solid #555;display:grid;place-items:center;font-weight:800;color:#FFF}
.done .mark,.failed .mark{background:#E50914;border-color:#E50914}
.running .mark{border-color:#FFF;border-top-color:#E50914;animation:spin .8s linear infinite}
.waiting{opacity:.5}.steps .time{margin-left:auto;font-size:.8rem;color:#BFBFBF}
@keyframes spin{to{transform:rotate(360deg)}}
@media (prefers-reduced-motion:reduce){.running .mark{animation:none}}
</style>""", unsafe_allow_html=True)


# ---------- helpers ----------
def as_text(msg) -> str:
    """Plain text from a LangChain message, content-block list, or string."""
    content = getattr(msg, "content", msg)
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def tool_output(result: dict) -> str:
    return "\n\n".join(as_text(m) for m in result["messages"] if getattr(m, "type", "") == "tool")


def parse_sources(raw: str) -> list:
    sources, seen, title = [], set(), ""
    lines = raw.splitlines()
    for i, line in enumerate(lines):
        m = re.search(r"title\s*[:=]\s*(.+)", line, re.I)
        if m:
            title = m.group(1).strip(" *'\",")
        for url in re.findall(r"https?://[^\s<>\"'\]]+", line):
            url = url.rstrip(".,;:*")
            while url.endswith(")") and url.count(")") > url.count("("):
                url = url[:-1]
            if url in seen:
                continue
            seen.add(url)
            snippet = ""
            for nxt in lines[i + 1:i + 4]:
                s = re.search(r"(?:snippet|content)\s*[:=]\s*(.+)", nxt, re.I)
                if s:
                    snippet = s.group(1)[:260]
                    break
            sources.append({"url": url, "title": title or url.split("/")[2], "snippet": snippet})
            title = ""
    return sources


def parse_critique(text: str):
    m = re.search(r"score\W*?(\d+(?:\.\d+)?)\s*/\s*10", text, re.I)
    score = min(float(m.group(1)), 10.0) if m else None
    parts, current = {"strengths": [], "improve": [], "verdict": []}, None
    head = re.compile(r"^(strengths?|areas? (?:to|for) improve(?:ment)?|(?:one[- ]line )?verdict|score)"
                      r"\s*\**\s*(?::|$)\s*\**\s*(.*)$", re.I)
    for line in text.splitlines():
        h = head.match(line.strip().lstrip("#*_ "))
        if h:
            name = h.group(1).lower()
            current = ("strengths" if name.startswith("strength") else
                       "improve" if name.startswith("area") else
                       "verdict" if "verdict" in name else None)
            line = h.group(2)
        if current and line.strip():
            parts[current].append(line)
    return score, {k: "\n".join(v) for k, v in parts.items()}


def draw_steps(slot, states, times):
    marks = {"done": "✓", "failed": "✕"}
    rows = "".join(
        f'<li class="{state}"><span class="mark">{marks.get(state, "")}</span>{name}'
        f'<span class="time mono">{f"{t:.1f}s" if t is not None else state}</span></li>'
        for name, state, t in zip(STEPS, states, times))
    slot.markdown(f'<ul class="steps">{rows}</ul>', unsafe_allow_html=True)


def research(topic: str):
    slot = st.empty()
    states, times = ["waiting"] * 4, [None] * 4
    draw_steps(slot, states, times)

    def run_step(i, fn):
        """Run fn in a worker thread so the timer keeps ticking."""
        states[i], start = "running", time.time()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(fn)
            while not future.done():
                times[i] = time.time() - start
                draw_steps(slot, states, times)
                time.sleep(0.25)
            result = future.result()
        states[i], times[i] = "done", time.time() - start
        draw_steps(slot, states, times)
        return result

    try:
        from agents import build_reader_agent, build_search_agent, critic_chain, writer_chain

        search = run_step(0, lambda: build_search_agent().invoke({"messages": [
            ("user", f"Find recent, reliable and detailed information about: {topic}")]}))
        search_text = as_text(search["messages"][-1])

        reader = run_step(1, lambda: build_reader_agent().invoke({"messages": [(
            "user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{search_text}")]}))
        scraped = as_text(reader["messages"][-1])

        combined = (f"SEARCH RESULTS : \n {search_text} \n\n"
                    f"DETAILED SCRAPED CONTENT : \n {scraped}")
        report = as_text(run_step(2, lambda: writer_chain.invoke(
            {"topic": topic, "research": combined})))

        feedback = as_text(run_step(3, lambda: critic_chain.invoke({"report": report})))
    except Exception as exc:
        failed = next((i for i, state in enumerate(states) if state != "done"), 3)
        states[failed] = "failed"
        draw_steps(slot, states, times)
        st.error(f"{type(exc).__name__}: {exc}\n\nCheck your Gemini and Tavily keys, model name and quota.")
        return None

    return {"topic": topic, "time": datetime.now().strftime("%H:%M"), "report": report,
            "feedback": feedback, "summary": scraped, "raw": tool_output(reader),
            "search_text": search_text, "times": times,
            "sources": parse_sources(tool_output(search) + "\n" + search_text)}


# ---------- state and sidebar ----------
st.session_state.setdefault("history", [])
st.session_state.setdefault("active", None)
st.session_state.setdefault("topic", "")


def set_topic(value):
    st.session_state.topic = value


def open_report(i):
    st.session_state.active = i


with st.sidebar:
    st.markdown("### System status")
    gemini = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    keyed = bool(os.getenv("TAVILY_API_KEY"))
    for good, yes, no in [(gemini, f"Gemini key loaded ({MODEL})", "GOOGLE_API_KEY missing"),
                          (keyed, "Tavily key loaded", "TAVILY_API_KEY missing")]:
        st.markdown(f'<div class="pill {"ok" if good else "bad"}">● {yes if good else no}</div>',
                    unsafe_allow_html=True)
    st.markdown("### Try a topic")
    for sample in SAMPLES:
        st.button(sample, on_click=set_topic, args=(sample,), use_container_width=True)
    st.markdown("### Past reports")
    if not st.session_state.history:
        st.caption("Your reports from this session appear here.")
    for i in reversed(range(len(st.session_state.history))):
        item = st.session_state.history[i]
        st.button(f"{item['time']} · {item['topic'][:38]}", key=f"hist_{i}",
                  on_click=open_report, args=(i,), use_container_width=True)

# ---------- hero and search ----------
st.markdown('<div class="hero"><h1>MAR • Multi-Agent Research Studio</h1>'
            '<p>Four Gemini agents search, read, write and critique your research.</p></div>',
            unsafe_allow_html=True)
with st.form("search"):
    left, right = st.columns([5, 1.3])
    left.text_input("Research topic", key="topic", label_visibility="collapsed",
                    placeholder="What do you want to research?")
    launch = right.form_submit_button("Launch Research", use_container_width=True)

if launch:
    topic = st.session_state.topic.strip()
    if not topic:
        st.warning("Enter a research topic first.")
    else:
        result = research(topic)
        if result:
            st.session_state.history.append(result)
            st.session_state.active = len(st.session_state.history) - 1
            st.rerun()
        st.stop()

# ---------- workspace ----------
if st.session_state.active is None:
    st.info("Enter a topic or pick a sample from the sidebar to begin.")
    st.stop()

data = st.session_state.history[st.session_state.active]
st.subheader(data["topic"])
draw_steps(st.empty(), ["done"] * 4, data["times"])
t1, t2, t3, t4 = st.tabs(["📄 Final Report", "⚖️ Critic Scorecard",
                          "🌐 Search Sources", "🔬 Scraped Deep-Dive"])

with t1:
    with st.container(key="report"):
        st.markdown(data["report"])
    slug = re.sub(r"[^a-z0-9]+", "-", data["topic"].lower()).strip("-")[:60] or "report"
    st.download_button("Download .md", data["report"], f"{slug}.md", "text/markdown")

with t2:
    score, parts = parse_critique(data["feedback"])
    if score is None:
        st.warning("No 'Score: X/10' found, so here is the critic's full response below.")
    else:
        label, color = (("Strong", "#FFFFFF") if score >= 8 else
                        ("Solid", "#FF3B3B") if score >= 6 else ("Needs work", "#FF3B3B"))
        st.markdown(
            f'<div class="scorebox"><span class="mono" style="font-size:2rem">{score:g}/10</span>'
            f'<span class="badge" style="color:{color};border-color:{color}">{label}</span>'
            f'<div class="track"><div class="fill" style="width:{score * 10}%"></div></div></div>',
            unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    for col, key, title in [(col1, "strengths", "Strengths"), (col2, "improve", "Areas to Improve"),
                            (st, "verdict", "Verdict")]:
        with col.container(key=key):
            st.markdown(f"#### {title}")
            st.markdown(parts[key] or "_Not found in the critic's response._")
    with st.expander("Full critic response", expanded=score is None):
        st.markdown(data["feedback"])

with t3:
    for s in data["sources"]:
        url = html.escape(s["url"], quote=True)
        st.markdown(
            f'<div class="src"><b>{html.escape(s["title"])}</b><br>'
            f'<a href="{url}" target="_blank" rel="noopener">{url}</a>'
            f'<div>{html.escape(s["snippet"])}</div></div>', unsafe_allow_html=True)
    if not data["sources"]:
        st.info("No URLs found in the search output.")
    with st.expander("Search Agent summary"):
        st.markdown(data["search_text"])

with t4:
    with st.container(key="scraped"):
        st.markdown(data["summary"])
    if data["raw"]:
        with st.expander("Raw scraped text"):
            with st.container(height=420):
                st.text(data["raw"])