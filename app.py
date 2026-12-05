"""FaultSense demo for Qarar Claims Services (fictional case).

One accident case through four steps:
  1. Intake            - chat and checklist, no AI
  2. Evidence          - rule-based extraction, no AI
  3. Fault recommendation - REAL supervised model (calibrated gradient boosting)
  4. Draft report      - MOCKED LLM (template), approver can accept or edit

Run locally:  streamlit run app.py
"""
import re
from datetime import datetime

import pandas as pd
import streamlit as st

import model as M
from i18n import TXT

st.set_page_config(page_title="FaultSense Demo | Mizan AI", page_icon="⚖️", layout="wide")

MODEL_VERSION = "fault-split-gb 0.3 (demo)"
TEAL, DEEP, NIGHT, AQUA, AMBER, TINT, INK, MUTED, RUST = "#0F4C5C", "#0B3C49", "#062A33", "#5FB8C4", "#E3A33B", "#E6EFF1", "#1F2933", "#5E6B73", "#B5652A"


# ---------------- model (trained once, cached) ----------------
@st.cache_resource(show_spinner="Training the model on synthetic cases...")
def get_model():
    df = M.make_dataset()
    mdl, metrics = M.train(df)
    return df, mdl, metrics


DF, MODEL, METRICS = get_model()

# ---------------- state ----------------
if "lang" not in st.session_state:
    st.session_state.lang = "en"
L = TXT[st.session_state.lang]


def reset():
    for k in list(st.session_state.keys()):
        if k != "lang":
            del st.session_state[k]


# ---------------- style ----------------
RTL_CSS = """
.stApp, [data-testid='stAppViewContainer'], [data-testid='stMain'], [data-testid='stSidebar'] { direction: rtl; }
[data-testid='stMain'] *, [data-testid='stSidebar'] * { text-align: right; }
[data-testid='stMain'] [style*='text-align:center'], .fs-bar-val, .fs-chip, button, button * { text-align: center !important; }
textarea, input { direction: rtl; text-align: right; }
[data-testid='stSidebar'] { border-left: 1px solid #D6E2E5; }
[data-testid='stChatMessage'] { direction: rtl; }
[data-testid='stMetric'] { direction: rtl; }
[data-baseweb='select'] { direction: rtl; }
[data-baseweb='tab-list'] { direction: rtl; }
"""

rtl = st.session_state.lang == "ar"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Readex+Pro:wght@300;400;500;600;700&display=swap');
*:not([data-testid="stIconMaterial"]):not([class*="material-symbols"]):not([class*="material-icons"]) {{ font-family: 'Readex Pro', sans-serif !important; }}
{RTL_CSS if rtl else ""}
.block-container {{ padding-top: 3.4rem; }}
.fs-hero {{ background: linear-gradient(120deg, {NIGHT}, {TEAL}); color: white; border-radius: 14px; padding: 18px 24px; margin-bottom: 14px; }}
.fs-hero h1 {{ color: white; font-size: 1.65rem; margin: 0 0 4px 0; padding: 0; }}
.fs-hero p {{ color: #CFE3E7; margin: 0; font-size: .95rem; }}
.fs-badge {{ display: inline-block; background: {AMBER}; color: {NIGHT}; font-weight: 600; border-radius: 20px; padding: 3px 12px; font-size: .8rem; margin-top: 8px; }}
.fs-chip {{ display: inline-block; border-radius: 20px; padding: 3px 12px; font-size: .78rem; font-weight: 600; margin: 2px 0 10px 0; }}
.chip-none {{ background: {TINT}; color: {TEAL}; }}
.chip-model {{ background: {TEAL}; color: white; }}
.chip-mock {{ background: {AMBER}; color: {NIGHT}; }}
.fs-card {{ background: white; border: 1px solid #D6E2E5; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; }}
.fs-dark {{ background: {DEEP}; color: white; border-radius: 12px; padding: 16px 18px; margin-bottom: 10px; }}
.fs-dark .big {{ font-size: 2.1rem; font-weight: 700; color: white; line-height: 1.1; }}
.fs-dark .lbl {{ color: #9FBFC5; font-size: .8rem; }}
.fs-check {{ display: flex; justify-content: space-between; gap: 18px; padding: 6px 2px; border-bottom: 1px solid #EEF3F4; font-size: .92rem; }}
.fs-check b {{ text-align: end !important; }}
.fs-table {{ width: 100%; border-collapse: collapse; background: white; border: 1px solid #D6E2E5; border-radius: 10px; overflow: hidden; font-size: .86rem; }}
.fs-table th {{ background: {DEEP}; color: white; padding: 8px 10px; font-weight: 600; text-align: start !important; }}
.fs-table td {{ padding: 7px 10px; border-top: 1px solid #EEF3F4; vertical-align: top; text-align: start !important; }}
.fs-table tr:nth-child(even) td {{ background: #F7FAFB; }}
.fs-table td.num, .fs-table th.num {{ text-align: center !important; }}
.ok {{ color: {TEAL}; font-weight: 600; }} .miss {{ color: {RUST}; font-weight: 600; }}
.fs-bar-row {{ display: flex; align-items: center; gap: 10px; margin: 5px 0; font-size: .88rem; }}
.fs-bar-lab {{ width: 175px; flex: none; }}
.fs-bar-bg {{ flex: 1; background: #EEF3F4; border-radius: 6px; height: 16px; overflow: hidden; }}
.fs-bar {{ height: 16px; border-radius: 6px; }}
.fs-bar-val {{ width: 48px; flex: none; text-align: center; font-weight: 600; }}
.fs-mock {{ background: #FBF1DE; border: 2px dashed {AMBER}; color: #8A5A12; border-radius: 10px; padding: 10px 14px; font-weight: 600; margin-bottom: 10px; }}
.fs-route-high {{ background: #E3F1EC; border-left: 5px solid {TEAL}; padding: 10px 14px; border-radius: 8px; }}
.fs-route-medium {{ background: #FBF1DE; border-left: 5px solid {AMBER}; padding: 10px 14px; border-radius: 8px; }}
.fs-route-low {{ background: #F7E4DA; border-left: 5px solid {RUST}; padding: 10px 14px; border-radius: 8px; }}
div.stButton > button[kind="primary"] {{ background: {TEAL}; border-color: {TEAL}; }}
.fs-src {{ color: {MUTED}; font-size: .8rem; }}
</style>
""", unsafe_allow_html=True)


# ---------------- helpers ----------------
def chip(text, kind):
    return f'<span class="fs-chip chip-{kind}">{text}</span>'


def vlabel(f, v):
    return L["values"][f].get(v, v)


def split_parts(split):
    a, b = split.split("/")
    return int(a), int(b)


def bars(items, color_fn):
    html = ""
    for lab, val, txt in items:
        html += f'<div class="fs-bar-row"><div class="fs-bar-lab">{lab}</div><div class="fs-bar-bg"><div class="fs-bar" style="width:{max(2, val * 100):.0f}%;background:{color_fn(lab)}"></div></div><div class="fs-bar-val">{txt}</div></div>'
    return html


def html_table(cols, rows, num_cols=()):
    head = "".join(f'<th class="{"num" if i in num_cols else ""}">{c}</th>' for i, c in enumerate(cols))
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{v}</td>' for i, v in enumerate(r)) + "</tr>" for r in rows)
    return f'<table class="fs-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


# ---------------- rule-based extraction (step 2, no AI) ----------------
KW = {
    "front_hit": ["i hit the car", "i crashed into", "i hit the vehicle", "صدمت السيارة اللي قدامي", "صدمت اللي قدامي"],
    "rear": ["from behind", "behind me", "hit my rear", "rear-ended", "rear bumper", "من الخلف", "ورايا", "الصدام الخلفي"],
    "lane": ["changed lane", "cut in", "cut me off", "changed into my lane", "غير المسار", "غيّر المسار", "دخل علي", "غيرت المسار"],
    "lane_a": ["i changed lane", "غيرت المسار"],
    "junction": ["junction", "intersection", "تقاطع"],
    "reversing": ["reversing", "backing", "reversed", "يرجع", "رجع ورا", "رجوع"],
    "parked": ["parked", "مركونة", "مصفوفة"],
    "head_on": ["head-on", "oncoming", "wrong way", "عكس السير", "وجها لوجه", "وجهاً لوجه"],
    "stopped": ["stopped", "waiting", "standing still", "واقف", "متوقف", "وقفت"],
    "driving": ["i was driving", "i was moving", "كنت ماشي", "كنت سايق", "أسوق"],
    "red": ["red light", "red signal", "light was red", "الحمراء", "أحمر", "حمرا"],
    "green": ["green light", "green signal", "light was green", "الخضراء", "أخضر", "خضرا"],
    "speed": ["speeding", "too fast", "very fast", "مسرع", "بسرعة عالية", "سرعة"],
    "speed_a": ["i was speeding", "i was going fast", "كنت مسرع"],
}


def find(stmt, key):
    low = stmt.lower()
    for w in KW[key]:
        if w in low:
            for sent in re.split(r"(?<=[.!?،؟])\s+|\n", stmt):
                if w in sent.lower():
                    return sent.strip()
            return w
    return None


def extract(stmt):
    """Return {feature: (value, source_type, source_text)}."""
    out = {f: ("unknown", "none", L["not_found"]) for f in M.FEATURE_NAMES}
    q = {k: find(stmt, k) for k in KW}
    coll = None
    if q["front_hit"]:
        coll = ("rear_end", q["front_hit"])
    elif q["rear"]:
        coll = ("rear_end", q["rear"])
    elif q["lane"]:
        coll = ("lane_change", q["lane"])
    elif q["junction"]:
        coll = ("junction", q["junction"])
    elif q["reversing"]:
        coll = ("reversing", q["reversing"])
    elif q["parked"]:
        coll = ("parked", q["parked"])
    elif q["head_on"]:
        coll = ("head_on", q["head_on"])
    if coll:
        out["collision_type"] = (coll[0], "statement", coll[1])
    # impact point: statement, confirmed by the photos (photo check is hardcoded in the demo)
    if q["front_hit"]:
        out["impact_point_a"] = ("front", "statement", q["front_hit"])
    elif q["rear"]:
        out["impact_point_a"] = ("rear", "statement+photo", q["rear"])
    else:
        out["impact_point_a"] = ("rear", "photo", L["src_photo"])
    if q["stopped"]:
        out["a_moving"] = ("no", "statement", q["stopped"])
    elif q["driving"] or q["front_hit"]:
        out["a_moving"] = ("yes", "statement", q["driving"] or q["front_hit"])
    if q["rear"] and not q["front_hit"]:
        out["b_moving"] = ("yes", "inferred", L["inf_b_moving"])
    if q["red"]:
        out["signal_a"] = ("red", "statement", q["red"])
    elif q["green"]:
        out["signal_a"] = ("green", "statement", q["green"])
    if coll and coll[0] == "rear_end" and out["signal_a"][0] != "unknown" and out["a_moving"][0] == "no":
        out["signal_b"] = (out["signal_a"][0], "inferred", L["inf_signal_b"])
    if q["lane"]:
        out["lane_change_by"] = ("a" if q["lane_a"] else "b", "statement", q["lane"])
    elif coll:
        out["lane_change_by"] = ("none", "inferred", L["inf_lane"])
    if q["speed"]:
        out["speeding_by"] = ("a" if q["speed_a"] else "b", "statement", q["speed"])
    elif coll:
        out["speeding_by"] = ("none", "inferred", L["inf_speed"])
    return out


def conflicts(case):
    c = []
    if case["collision_type"] == "rear_end" and case["impact_point_a"] == "front" and case["a_moving"] == "no":
        c.append(L["conflicts"]["front_stopped"])
    if case["lane_change_by"] == "a" and case["a_moving"] == "no":
        c.append(L["conflicts"]["lane_stopped"])
    if case["a_moving"] == "no" and case["b_moving"] == "no":
        c.append(L["conflicts"]["rear_ab_stopped"])
    return c


def recommend(case):
    best, conf, probs = M.predict(MODEL, case)
    drv = M.drivers(MODEL, case, best)
    return best, conf, probs, drv, M.band(conf), conflicts(case)


def route_box(bd, confl):
    if confl:
        return f'<div class="fs-route-low">⚠️ {L["route_conflict"]}</div>'
    icon = {"high": "✅", "medium": "🔎", "low": "↗️"}[bd]
    return f'<div class="fs-route-{bd}">{icon} {L["route"][bd]}</div>'


def show_recommendation(case, key):
    best, conf, probs, drv, bd, confl = recommend(case)
    a, b = split_parts(best)
    c1, c2 = st.columns([1.05, 1])
    with c1:
        st.markdown(f"""<div class="fs-dark"><div class="lbl">{L['split_label']}</div>
        <div style="display:flex;gap:28px;margin:8px 0 4px 0">
          <div><div class="big">{a}%</div><div class="lbl">{L['party_a']}</div></div>
          <div><div class="big" style="color:{AMBER}">{b}%</div><div class="lbl">{L['party_b']}</div></div>
        </div>
        <div class="lbl" style="margin-top:10px">{L['confidence']}</div>
        <div style="display:flex;align-items:center;gap:10px"><div style="flex:1;background:#174C59;border-radius:6px;height:14px"><div style="width:{conf*100:.0f}%;background:{AQUA if bd=='high' else AMBER if bd=='medium' else RUST};height:14px;border-radius:6px"></div></div>
        <div style="font-weight:700;font-size:1.2rem">{conf:.2f}</div><div class="fs-chip" style="background:#174C59;color:white;margin:0">{L['band'][bd]}</div></div></div>""", unsafe_allow_html=True)
        st.markdown(route_box(bd, confl), unsafe_allow_html=True)
        st.caption(L["conf_meaning"].format(p=round(conf * 100)))
        if confl:
            st.markdown(f"**{L['conflict_h']}**")
            for x in confl:
                st.markdown(f"- {x}")
    with c2:
        st.markdown(f"**{L['probs_h']}**")
        pa, pb = ("أ", "ب") if rtl else ("A", "B")
        items = [(f"{pa} {s.split('/')[0]}% / {pb} {s.split('/')[1]}%", probs[s], f"{probs[s]:.2f}") for s in M.SPLITS]
        st.markdown(bars(items, lambda lab: TEAL if lab.startswith(f"{pa} {a}% ") else "#9FC6CD"), unsafe_allow_html=True)
        st.markdown(f"**{L['drivers_h']}**")
        top = [(f, d) for f, d in drv if d > 0.005][:4]
        if top:
            mx = max(d for _, d in top)
            items = [(f"{L['fields'][f]}: {vlabel(f, case[f])}", d / mx, f"+{d:.2f}") for f, d in top]
            st.markdown(bars(items, lambda lab: AMBER), unsafe_allow_html=True)
            st.caption(L["drivers_note"])
        else:
            st.caption(L["no_drivers"])
    return best, conf, bd, confl


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown(f"### ⚖️ Mizan AI")
    st.caption(L["brand_line"])
    choice = st.radio(L["lang"], ["English", "العربية"], index=0 if st.session_state.lang == "en" else 1, horizontal=True)
    new_lang = "en" if choice == "English" else "ar"
    if new_lang != st.session_state.lang:
        st.session_state.lang = new_lang
        for k in ["statement", "audit", "draft_text", "wi_case"]:
            st.session_state.pop(k, None)
        st.rerun()
    st.divider()
    st.markdown(f"**{L['legend']}**")
    for kind, col, txt in (("none", TINT, L["legend_rules"]), ("model", TEAL, L["legend_real"]), ("mock", AMBER, L["legend_mock"])):
        st.markdown(f'<div dir="{"rtl" if rtl else "ltr"}" style="display:flex;gap:8px;align-items:flex-start;margin:6px 0;font-size:.88rem"><span style="flex:none;width:12px;height:12px;border-radius:6px;margin-top:5px;background:{col};border:1px solid {TEAL}"></span><span>{txt}</span></div>', unsafe_allow_html=True)
    st.divider()
    st.button(L["reset"], on_click=reset, use_container_width=True)
    st.caption(L["fictional"])
    st.caption(f"Model: {MODEL_VERSION}")

# ---------------- header ----------------
st.markdown(f"""<div class="fs-hero"><h1>{L['app_title']}</h1><p>{L['app_sub']}</p><span class="fs-badge">{L['case_badge']}</span></div>""", unsafe_allow_html=True)

if "statement" not in st.session_state:
    st.session_state.statement = L["default_statement"]
if "contact" not in st.session_state:
    st.session_state.contact = False

tabs = st.tabs(L["tabs"])

# ---------------- step 1: intake ----------------
with tabs[0]:
    st.subheader(L["intake_h"])
    st.markdown(chip(L["ai_none"], "none"), unsafe_allow_html=True)
    st.caption(L["intake_sub"])
    c1, c2 = st.columns([1.15, 1])
    with c1:
        for who, msg in L["chat"]:
            if msg == "STATEMENT":
                msg = st.session_state.statement
            if who == "driver" and st.session_state.contact and msg == L["chat"][9][1]:
                msg = "+966 5x xxx xxxx"
            with st.chat_message("assistant" if who == "agent" else "user", avatar="🎧" if who == "agent" else "🚗"):
                st.markdown(f"**{L['agent'] if who == 'agent' else L['you']}:** {msg}")
    with c2:
        st.markdown(f"**{L['form_h']}**")
        st.markdown(f"""<div class="fs-card">
        <div class="fs-check"><span>{L['f_location']}</span><b>{L['v_location']}</b></div>
        <div class="fs-check"><span>{L['f_time']}</span><b>{L['v_time']}</b></div>
        <div class="fs-check"><span>{L['f_vehicle']}</span><b>{L['v_vehicle']}</b></div>
        <div class="fs-check"><span>{L['f_plate']}</span><b>{L['v_plate']}</b></div></div>""", unsafe_allow_html=True)
        st.text_area(L["f_statement"], key="statement", height=110)
        st.toggle(L["contact_toggle"], key="contact")
        st.markdown(f"**{L['photos_h']}**")
        p1, p2 = st.columns(2)
        p1.image("assets/photo1.png", use_container_width=True)
        p2.image("assets/photo2.png", use_container_width=True)
    st.markdown(f"**{L['checklist_h']}**")
    have = [True, True, bool(st.session_state.statement.strip()), True, True, True, st.session_state.contact]
    rows = "".join(f'<div class="fs-check"><span>{"✅" if h else "⭕"}  {name}</span><span class="{"ok" if h else "miss"}">{L["chk_done"] if h else L["chk_missing"]}</span></div>' for name, h in zip(L["chk"], have))
    st.markdown(f'<div class="fs-card">{rows}</div>', unsafe_allow_html=True)
    if all(have):
        st.success(L["complete"])
    else:
        st.warning(L["callback"])

EXT = extract(st.session_state.statement)
CASE = {f: EXT[f][0] for f in M.FEATURE_NAMES}

# ---------------- step 2: evidence ----------------
with tabs[1]:
    st.subheader(L["ev_h"])
    st.markdown(chip(L["ai_rules"], "none"), unsafe_allow_html=True)
    st.caption(L["ev_sub"])
    c1, c2 = st.columns([1.6, 1])
    with c1:
        src_name = {"statement": L["src_statement"], "statement+photo": L["src_statement"] + " + " + L["src_photo"], "photo": L["src_photo"], "inferred": L["src_inferred"], "none": "—"}
        rows = []
        for f in M.FEATURE_NAMES:
            v, stype, stext = EXT[f]
            rows.append({L["ev_field"]: L["fields"][f], L["ev_value"]: ("⭕ " if v == "unknown" else "✅ ") + vlabel(f, v), L["ev_source"]: f"{src_name[stype]}: “{stext}”" if stype in ("statement", "statement+photo") else f"{src_name[stype]}: {stext}" if stype == "inferred" else stext})
        cols3 = [L["ev_field"], L["ev_value"], L["ev_source"]]
        st.markdown(html_table(cols3, [[r[c] for c in cols3] for r in rows]), unsafe_allow_html=True)
        st.write("")
        if any(CASE[f] == "unknown" for f in M.FEATURE_NAMES):
            st.warning(L["unknown_warn"])
        cf = conflicts(CASE)
        if cf:
            st.error(L["conflict_h"] + ": " + " ".join(cf))
    with c2:
        st.markdown(f"**{L['photo_checks_h']}**")
        st.image("assets/photo1.png", use_container_width=True)
        st.markdown('<div class="fs-card">' + "".join(f'<div class="fs-check"><span>✅ {x}</span></div>' for x in L["photo_checks"]) + "</div>", unsafe_allow_html=True)

# ---------------- step 3: recommendation ----------------
with tabs[2]:
    st.subheader(L["rec_h"])
    st.markdown(chip(L["ai_model"], "model"), unsafe_allow_html=True)
    st.caption(L["rec_sub"])
    BEST, CONF, BAND, CONFL = show_recommendation(CASE, "main")

# ---------------- step 4: draft report ----------------
def build_draft(case, best, conf, bd):
    t = L["tmpl"]
    a, b = split_parts(best)
    art_t, art_x = L["articles"][case["collision_type"]]
    srcs = {"statement": L["src_statement"], "statement+photo": L["src_statement"] + " + " + L["src_photo"], "photo": L["src_photo"], "inferred": L["src_inferred"] + ": " + "{x}", "none": L["not_found"]}
    facts = [f"- {L['fields'][f]}: {vlabel(f, case[f])}  [{srcs[EXT[f][1]].format(x=EXT[f][2])}]" for f in M.FEATURE_NAMES if case[f] != "unknown"]
    if case["collision_type"] == "rear_end" and case["impact_point_a"] == "rear" and a == 0:
        why = t["why_rear_b"]
    else:
        known = [f"{L['fields'][f]}: {vlabel(f, case[f])}" for f, _ in M.drivers(MODEL, case, best)[:3]]
        why = t["why_generic"].format(facts=", ".join(known) if known else "—")
    coll = vlabel("collision_type", case["collision_type"])
    if rtl:
        coll = "حادث من نوع غير معروف" if case["collision_type"] == "unknown" else f"حادث {coll}"
    else:
        coll = "a collision of unknown type" if case["collision_type"] == "unknown" else f"a {coll.lower()} collision"
    return "\n".join([
        f"{t['title']}",
        "",
        t["summary"].format(time=L["v_time"], location=L["v_location"], coll=coll, vehicle=L["v_vehicle"], plate=L["v_plate"]),
        "",
        f"{t['facts']}:",
        *(facts or ["- —"]),
        "",
        t["rec"].format(a=a, b=b, conf=f"{conf:.2f}", band=L["band"][bd]),
        "",
        f"{t['why']}: {why}",
        "",
        f"{t['article']}: {art_t}. {art_x}",
        "",
        f"{t['open']}: {t['open_contact'] if not st.session_state.contact else t['open_none']}",
        "",
        t["foot"],
    ])


with tabs[3]:
    st.subheader(L["rep_h"])
    st.markdown(chip(L["ai_mock"], "mock"), unsafe_allow_html=True)
    st.caption(L["rep_sub"])
    st.markdown(f'<div class="fs-mock">🧪 {L["mock_banner"]}</div>', unsafe_allow_html=True)
    draft = build_draft(CASE, BEST, CONF, BAND)
    sig = (st.session_state.statement, st.session_state.contact, st.session_state.lang)
    if st.session_state.get("draft_sig") != sig:
        st.session_state.draft_sig = sig
        st.session_state.draft_text = draft
        st.session_state.setdefault("audit", [])
        st.session_state.audit.append({"t": datetime.now().strftime("%H:%M:%S"), "u": "FaultSense", "a": "act_created", "s": BEST, "c": f"{CONF:.2f}"})
    c1, c2 = st.columns([1.5, 1])
    with c1:
        st.markdown(f"**{L['draft_h']}**  ·  {L['approver']}")
        st.markdown(route_box(BAND, CONFL), unsafe_allow_html=True)
        st.text_area(L["draft_h"], key="draft_text", height=430, label_visibility="collapsed")
        reason = st.text_input(L["reject_reason"], key="reason")
        b1, b2, b3, b4 = st.columns(4)

        def log(action):
            st.session_state.audit.append({"t": datetime.now().strftime("%H:%M:%S"), "u": "Sara (approver)" if not rtl else "سارة (معتمِدة)", "a": action, "s": BEST, "c": f"{CONF:.2f}"})

        blocked = BAND == "low" or bool(CONFL)
        if b1.button(L["btn_approve"], type="primary", use_container_width=True, disabled=blocked):
            log("act_approve")
        if b2.button(L["btn_save"], use_container_width=True):
            log("act_save")
        if b3.button(L["btn_reject"], use_container_width=True):
            log("act_reject") if reason.strip() else st.warning(L["need_reason"])
        if b4.button(L["btn_escalate"], use_container_width=True):
            log("act_escalate") if reason.strip() else st.warning(L["need_reason"])
        if blocked:
            st.info(L["approve_blocked"])
    with c2:
        st.markdown(f"**{L['audit_h']}**")
        cols = L["audit_cols"]
        arows = [[r["t"], r["u"], L[r["a"]], r["s"], r["c"]] for r in st.session_state.get("audit", [])][::-1]
        st.markdown(html_table(cols[:5], arows, num_cols=(0, 3, 4)), unsafe_allow_html=True)
        st.caption(f"{cols[5]}: {MODEL_VERSION}")
        with st.expander(L["real_h"], expanded=True):
            for p in L["real_points"]:
                st.markdown(f"- {p}")

# ---------------- what-if ----------------
with tabs[4]:
    st.subheader(L["wi_h"])
    st.markdown(chip(L["ai_model"], "model"), unsafe_allow_html=True)
    st.caption(L["wi_sub"])
    if "wi_case" not in st.session_state:
        st.session_state.wi_case = dict(CASE)
    st.session_state.setdefault("wi_ver", 0)
    b1, b2, _ = st.columns([1, 1.4, 2])
    if b1.button(L["wi_load"], use_container_width=True):
        st.session_state.wi_case = {"collision_type": "rear_end", "impact_point_a": "rear", "signal_a": "red", "signal_b": "red", "a_moving": "no", "b_moving": "yes", "lane_change_by": "none", "speeding_by": "none"}
        st.session_state.wi_ver += 1
    if b2.button(L["wi_vague"], use_container_width=True):
        st.session_state.wi_case = {f: "unknown" for f in M.FEATURE_NAMES}
        st.session_state.wi_case["impact_point_a"] = "rear"
        st.session_state.wi_ver += 1
    cols = st.columns(4)
    wc = {}
    for i, f in enumerate(M.FEATURE_NAMES):
        opts = M.FEATURES[f]
        cur = st.session_state.wi_case.get(f, "unknown")
        wc[f] = cols[i % 4].selectbox(L["fields"][f], opts, index=opts.index(cur), format_func=lambda v, f=f: vlabel(f, v), key=f"wi_{f}_{st.session_state.lang}_{st.session_state.wi_ver}")
    st.session_state.wi_case = wc
    st.markdown(f"#### {L['wi_result']}")
    show_recommendation(wc, "wi")

# ---------------- model card ----------------
with tabs[5]:
    st.subheader(L["mc_h"])
    st.markdown(chip(L["ai_model"], "model"), unsafe_allow_html=True)
    m = METRICS
    k = st.columns(5)
    k[0].metric(L["mc_acc"], f"{m['accuracy']:.0%}")
    k[1].metric(L["mc_f1"], f"{m['macro_f1']:.2f}")
    k[2].metric(L["mc_one"], f"{m['within_one_step']:.0%}")
    k[3].metric(L["mc_hi"], f"{m['high_band_share']:.0%}")
    k[4].metric(L["mc_hiacc"], f"{m['high_band_accuracy']:.0%}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{L['mc_data']}**")
        st.write(L["mc_data_txt"].format(n=m["rows"], noise=round(M.NOISE_RATE * 100), vague=round(M.VAGUE_RATE * 100), tr=m["train_rows"], te=m["test_rows"]))
        st.markdown(f"**{L['mc_algo']}**")
        st.write(L["mc_algo_txt"])
        st.markdown(f"**{L['mc_cm']}**")
        cm_rows = [[f"<b>{s}</b>"] + [str(v) for v in row] for s, row in zip(M.SPLITS, m["confusion"])]
        st.markdown(html_table([""] + M.SPLITS, cm_rows, num_cols=tuple(range(6))), unsafe_allow_html=True)
        st.write("")
        st.download_button(L["mc_download"], DF.to_csv(index=False).encode(), "synthetic_cases.csv", "text/csv")
    with c2:
        st.markdown(f"**{L['mc_feat']}**")
        for a, b in L["mc_feat_rows"]:
            st.markdown(f"- **{a}:** {b}")
        st.markdown(f"**{L['mc_limits']}**")
        for x in L["mc_limits_txt"]:
            st.markdown(f"- {x}")
