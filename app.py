"""InspectIQ - Intelligent CAD-to-Real Quality Inspection (Streamlit dashboard)."""
import os, sys, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.loader import load_case
from src.pipeline import run_inspection, STATUS_COLOR
from src.detect import PRESENT_T, MISSING_T

st.set_page_config(page_title="InspectIQ", page_icon="🛡️", layout="wide")

CYAN, NAVY, CARD, BORDER = "#22D3EE", "#0B1220", "#111B30", "#1E2D4A"
HEX = {"PRESENT": "#34D399", "MISSING": "#F43F5E", "REVIEW": "#F59E0B"}
VERDICT_HEX = {"PASS": "#34D399", "FAIL": "#F43F5E", "REVIEW": "#F59E0B"}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', 'Segoe UI', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, #11264a 0%, {NAVY} 55%); }}
.block-container {{ padding-top: 1.4rem; max-width: 1500px; }}
section[data-testid="stSidebar"] {{ background: #0A1020; border-right: 1px solid {BORDER}; }}
.brand {{ display:flex; align-items:center; justify-content:space-between; gap:16px;
         padding: 18px 24px; border-radius: 18px; background: linear-gradient(120deg,#0F1D38,#0B1426);
         border: 1px solid {BORDER}; margin-bottom: 18px; }}
.brand h1 {{ margin:0; font-size: 30px; font-weight: 800; letter-spacing: .3px; }}
.brand h1 span {{ color:{CYAN}; }}
.brand p {{ margin:2px 0 0 0; color:#8FA3C4; font-size:14px; }}
.pill {{ padding: 10px 22px; border-radius: 999px; font-weight:800; letter-spacing:1px; font-size:16px; border:1.5px solid; }}
.kpi {{ background:{CARD}; border:1px solid {BORDER}; border-radius:16px; padding:16px 18px; height:100%; }}
.kpi .l {{ color:#8FA3C4; font-size:12px; text-transform:uppercase; letter-spacing:1px; }}
.kpi .v {{ font-size:34px; font-weight:800; margin-top:4px; line-height:1.1; }}
.kpi .s {{ color:#6F84A8; font-size:12px; margin-top:2px; }}
.panel {{ background:{CARD}; border:1px solid {BORDER}; border-radius:16px; padding:14px 18px; margin-bottom:6px; }}
.sec {{ font-size:13px; letter-spacing:1.4px; text-transform:uppercase; color:{CYAN}; font-weight:700; margin:22px 0 8px 2px; }}
.chip {{ display:inline-block; padding:3px 12px; border-radius:999px; font-size:12px; font-weight:600; margin-right:8px; border:1px solid; }}
.bar {{ height:14px; border-radius:99px; background:#0A1426; border:1px solid {BORDER}; overflow:hidden; }}
.bar > div {{ height:100%; border-radius:99px; background: linear-gradient(90deg,#0891B2,{CYAN}); }}
.stButton > button {{ background: linear-gradient(90deg,#0891B2,{CYAN}); color:#04121F; font-weight:700; border:0; border-radius:12px; }}
.stButton > button:hover {{ filter: brightness(1.1); color:#04121F; }}
.small {{ color:#8FA3C4; font-size:12.5px; }}
</style>
""", unsafe_allow_html=True)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


# ---------------------------------------------------------------- helpers
def list_cases():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(DATA_DIR, "*", "Mask_*.bmp")))


def real_options(case_name):
    return [os.path.basename(p) for p in sorted(glob.glob(os.path.join(DATA_DIR, case_name, "BG_*.png")))]


def save_uploads(real, cad, mask, js):
    folder = os.path.join(OUT_DIR, "uploaded_case")
    os.makedirs(folder, exist_ok=True)
    for old in glob.glob(os.path.join(folder, "*")):
        os.remove(old)
    for up, name in ((real, "BG_upload.png"), (cad, "FG_upload.png")):
        im = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(os.path.join(folder, name), im)
    open(os.path.join(folder, "Mask_upload.bmp"), "wb").write(mask.getvalue())
    open(os.path.join(folder, "upload.json"), "wb").write(js.getvalue())
    return folder


@st.cache_resource(max_entries=3, show_spinner=False)
def get_result(folder, real_file, present_t, missing_t, stamp):
    return run_inspection(load_case(folder, real_file), present_t, missing_t)


def rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def object_crop(res):
    ys, xs = np.where(res.align.mask > 0)
    H, W = res.align.mask.shape
    px, py = int(0.10 * W), int(0.04 * H)       # extra room left/right so labels are not clipped
    return max(xs.min() - px, 0), max(ys.min() - py, 0), min(xs.max() + px, W), min(ys.max() + py, H)


def crop(im, box):
    x0, y0, x1, y1 = box
    return im[y0:y1, x0:x1]


def small(im, w=1300):
    s = w / im.shape[1]
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im


def kpi(col, label, value, sub="", color="#E6EDF7"):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v" style="color:{color}">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def encode(im, ext=".jpg"):
    ok, buf = cv2.imencode(ext, im, [cv2.IMWRITE_JPEG_QUALITY, 92] if ext == ".jpg" else [])
    return buf.tobytes()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"### <span style='color:{CYAN}'>InspectIQ</span> controls", unsafe_allow_html=True)
    mode = st.radio("Input source", ["Sample dataset", "Upload files"], horizontal=True)
    folder, real_file, label = None, None, ""
    if mode == "Sample dataset":
        cases = list_cases()
        if not cases:
            st.error("No cases found in the data/ folder.")
        else:
            case_name = st.selectbox("Dataset", cases)
            opts = real_options(case_name)
            real_file = st.selectbox("Real image", opts)
            folder, label = os.path.join(DATA_DIR, case_name), f"{case_name} / {real_file}"
    else:
        up_real = st.file_uploader("Real photo", type=["png", "jpg", "jpeg"])
        up_cad = st.file_uploader("CAD render", type=["png", "jpg", "jpeg"])
        up_mask = st.file_uploader("Component mask (.bmp/.png)", type=["bmp", "png"])
        up_json = st.file_uploader("Part-name JSON", type=["json"])
        ready = all([up_real, up_cad, up_mask, up_json])
        if ready:
            label = "uploaded files"
    st.markdown("---")
    st.markdown("**Decision thresholds**")
    present_t = st.slider("PRESENT at or above", 0.50, 0.95, float(PRESENT_T), 0.01,
                          help="Similarity score at or above this = PRESENT (green).")
    missing_t = st.slider("MISSING below", 0.20, 0.90, float(MISSING_T), 0.01,
                          help="Similarity score below this = MISSING (red). In between = REVIEW (amber).")
    if missing_t >= present_t:
        st.warning("MISSING threshold must be below the PRESENT threshold.")
    st.caption("Defaults were set from the provided samples. They are a documented calibration, not an accuracy claim.")
    run = st.button("Run Inspection", width="stretch", type="primary")

# ---------------------------------------------------------------- run
if run and missing_t < present_t:
    try:
        if mode == "Upload files":
            if not ready:
                st.sidebar.error("Please upload all four files.")
                st.stop()
            folder, real_file = save_uploads(up_real, up_cad, up_mask, up_json), None
        t0 = time.time()
        with st.spinner("Aligning CAD to the photo and inspecting components..."):
            stamp = max(os.path.getmtime(p) for p in glob.glob(os.path.join(folder, "*")))
            res = get_result(folder, real_file, round(present_t, 3), round(missing_t, 3), stamp)
        st.session_state["res"] = res
        st.session_state["meta"] = dict(label=label, seconds=time.time() - t0, tag=label.replace(" / ", "_").replace(".png", "").replace(" ", "_"))
        st.session_state.pop("enc", None)
    except Exception as e:           # show a readable error instead of a stack trace
        st.error(f"Inspection failed: {e}")
        st.stop()

res = st.session_state.get("res")
meta = st.session_state.get("meta", {})

# ---------------------------------------------------------------- header
verdict = res.verdict if res else "READY"
vcol = VERDICT_HEX.get(verdict, CYAN)
st.markdown(f"""
<div class="brand">
  <div><h1>Inspect<span>IQ</span></h1><p>Intelligent Industrial Quality Inspection</p></div>
  <div style="text-align:right">
    <div class="small" style="margin-bottom:6px">{('Overall verdict · ' + meta.get('label','')) if res else 'Select a dataset and press Run Inspection'}</div>
    <span class="pill" style="color:{vcol}; border-color:{vcol}; background:{vcol}1A">{verdict}</span>
  </div>
</div>""", unsafe_allow_html=True)

if not res:
    st.markdown(f"""<div class="panel"><b>How it works</b><br><span class="small">
    1. Parts are extracted from the mask + JSON. &nbsp; 2. The CAD render is registered to the photo (edge-based ECC).
    &nbsp; 3. Each visible part is scored with three complementary signals (outline, internal detail, edge energy).
    &nbsp; 4. Scores become PRESENT / REVIEW / MISSING with a written reason and visual evidence.</span></div>""",
                unsafe_allow_html=True)
    st.stop()

k, tbl = res.kpis, res.table
# ---------------------------------------------------------------- KPIs
c = st.columns(5)
kpi(c[0], "Expected components", k["total"], f"{k['hidden']} hidden in this view (excluded)", CYAN)
kpi(c[1], "Present", k["present"], "green · verified", HEX["PRESENT"])
kpi(c[2], "Missing", k["missing"], "red · expected but absent", HEX["MISSING"])
kpi(c[3], "Uncertain", k["review"], "amber · manual review", HEX["REVIEW"])
kpi(c[4], "Assembly completeness", f"{k['completeness']}%", "present / expected", CYAN)

# ---------------------------------------------------------------- visual panel
st.markdown('<div class="sec">Visual inspection</div>', unsafe_allow_html=True)
st.markdown("".join(f'<span class="chip" style="color:{HEX[s]};border-color:{HEX[s]}">{s.title()}</span>'
                    for s in ("PRESENT", "MISSING", "REVIEW")), unsafe_allow_html=True)
box = object_crop(res)
t1, t2, t3 = st.tabs(["Annotated", "Original", "Aligned overlay"])
with t1:
    a, b = st.columns(2)
    a.image(rgb(small(crop(res.ann_cad, box))), caption="CAD model · inspected parts coloured by status", width="stretch")
    b.image(rgb(small(crop(res.ann_real, box))), caption="Real photo · missing parts marked at expected location", width="stretch")
with t2:
    a, b = st.columns(2)
    a.image(rgb(small(crop(res.case.cad, box))), caption="CAD render (original)", width="stretch")
    b.image(rgb(small(crop(res.case.real, box))), caption="Real photograph (original)", width="stretch")
with t3:
    blend = cv2.addWeighted(res.case.real, 0.5, res.align.cad, 0.5, 0)
    st.image(rgb(small(crop(blend, box), 1500)), width="stretch",
             caption=f"50/50 blend after alignment · {res.align.note} · edge correlation {res.align.zncc_before:.2f} → {res.align.zncc_after:.2f}")

# ---------------------------------------------------------------- analytics
st.markdown('<div class="sec">Analytics</div>', unsafe_allow_html=True)
a1, a2, a3 = st.columns([1, 1, 1.5])
with a1:
    st.markdown(f"""<div class="panel"><div class="small">ASSEMBLY COMPLETENESS</div>
    <div style="font-size:40px;font-weight:800;color:{CYAN}">{k['completeness']}%</div>
    <div class="bar"><div style="width:{k['completeness']}%"></div></div>
    <div class="small" style="margin-top:10px">{k['present']} of {k['total']} visible components verified present.</div></div>""",
                unsafe_allow_html=True)
with a2:
    counts = tbl.status.value_counts()
    fig = go.Figure(go.Pie(labels=list(counts.index), values=list(counts.values), hole=0.62,
                           marker=dict(colors=[HEX[s] for s in counts.index], line=dict(color=NAVY, width=3)),
                           textinfo="value", sort=False))
    fig.update_layout(height=250, margin=dict(l=0, r=0, t=26, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      title=dict(text="Component status", font=dict(size=13, color="#8FA3C4")),
                      legend=dict(font=dict(color="#C9D6EC")), font=dict(color="#E6EDF7"))
    st.plotly_chart(fig, width="stretch")
with a3:
    d = tbl.sort_values("match_score")
    fig = go.Figure(go.Bar(x=d.match_score, y=d.display_name, orientation="h",
                           marker_color=[HEX[s] for s in d.status], texttemplate="%{x:.2f}", textposition="outside"))
    fig.add_vline(x=present_t, line=dict(color=HEX["PRESENT"], dash="dot", width=1))
    fig.add_vline(x=missing_t, line=dict(color=HEX["MISSING"], dash="dot", width=1))
    fig.update_layout(height=250 + 8 * max(0, len(d) - 8), margin=dict(l=0, r=30, t=26, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      title=dict(text="Match score per component (similarity, not probability)", font=dict(size=13, color="#8FA3C4")),
                      xaxis=dict(range=[0, 1.15], gridcolor=BORDER), yaxis=dict(tickfont=dict(size=10)), font=dict(color="#E6EDF7"))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- table
st.markdown('<div class="sec">Detailed inspection report</div>', unsafe_allow_html=True)
show = tbl[["id", "display_name", "kind", "match_score", "status", "reason"]].rename(columns={
    "id": "ID", "display_name": "Component", "kind": "Type", "match_score": "Match score", "status": "Status", "reason": "Reason"})


def _color(v):
    return f"color:{HEX.get(v, '#E6EDF7')};font-weight:700"


st.dataframe(show.style.map(_color, subset=["Status"]), hide_index=True, width="stretch",
             height=min(38 * (len(show) + 1) + 4, 620),
             column_config={"Match score": st.column_config.ProgressColumn("Match score", min_value=0.0, max_value=1.0, format="%.2f"),
                            "Reason": st.column_config.TextColumn("Reason", width="large")})
if res.hidden:
    with st.expander(f"{len(res.hidden)} parts not visible from this camera angle (excluded, not counted as missing)"):
        st.write(", ".join(f"{i}: {n}" for i, n in res.hidden))

# ---------------------------------------------------------------- component inspector
st.markdown('<div class="sec">Interactive component inspection</div>', unsafe_allow_html=True)
opts = {f"{r.id} · {r.display_name} · {r.status}": r.id for r in tbl.itertuples()}
_flag = tbl[(tbl.status != "PRESENT") & (tbl.kind != "body")]
_default = (_flag if len(_flag) else tbl[tbl.kind != "body"]).iloc[0].id
sel = st.selectbox("Select a component", list(opts.keys()), index=list(opts.values()).index(_default))
row = tbl[tbl.id == opts[sel]].iloc[0]
comp = next(cc for cc in res.comps_real if cc.id == row.id)
x, y, w, h = comp.bbox
pad = int(0.45 * max(w, h)) + 20
H, W = res.case.real.shape[:2]
bx = (max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H))
cad_c, real_c = crop(res.align.cad, bx), crop(res.case.real, bx).copy()
cnts, _ = cv2.findContours(comp.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
ov = real_c.copy()
cv2.drawContours(ov, cnts, -1, STATUS_COLOR[row.status], max(2, W // 900), offset=(x - bx[0], y - bx[1]))
i1, i2, i3 = st.columns(3)
i1.image(rgb(small(cad_c, 520)), caption="CAD reference", width="stretch")
i2.image(rgb(small(real_c, 520)), caption="Real-image region (same location)", width="stretch")
i3.image(rgb(small(ov, 520)), caption="Expected CAD outline on real image", width="stretch")
e = st.columns(4)
kpi(e[0], "Status", row.status, row.kind, HEX[row.status])
kpi(e[1], "Match score", f"{row.match_score:.2f}", "similarity 0–1, not a probability")
kpi(e[2], "Outline coverage", f"{row.contour:.0%}", "CAD outline found on real edges")
kpi(e[3], "Edge energy", f"{row.energy:.1f}×", "vs flat-panel noise floor")
st.markdown(f'<div class="panel" style="margin-top:10px"><b>Evidence</b><br><span class="small">{row.reason}'
            f'<br>Internal-detail agreement (two-way edge match): {0 if pd.isna(row.detail) else row.detail:.2f} · '
            f'reliability: {row.reliability}</span></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- export
st.markdown('<div class="sec">Export</div>', unsafe_allow_html=True)
if "enc" not in st.session_state:
    st.session_state["enc"] = dict(real=encode(res.ann_real), cad=encode(res.ann_cad))
tag = meta.get("tag", "inspection")
cols = ["id", "display_name", "name", "kind", "match_score", "status", "contour", "detail", "energy", "reliability", "reason"]
csv = tbl[cols].round(3).to_csv(index=False).encode()
x1, x2, x3, x4 = st.columns(4)
x1.download_button("Download report (CSV)", csv, file_name=f"inspectiq_report_{tag}.csv", mime="text/csv", width="stretch")
x2.download_button("Annotated real image", st.session_state["enc"]["real"], file_name=f"annotated_real_{tag}.jpg", mime="image/jpeg", width="stretch")
x3.download_button("Annotated CAD image", st.session_state["enc"]["cad"], file_name=f"annotated_cad_{tag}.jpg", mime="image/jpeg", width="stretch")
if x4.button("Save all to outputs/", width="stretch"):
    os.makedirs(OUT_DIR, exist_ok=True)
    open(os.path.join(OUT_DIR, f"inspectiq_report_{tag}.csv"), "wb").write(csv)
    cv2.imwrite(os.path.join(OUT_DIR, f"annotated_real_{tag}.png"), res.ann_real)
    cv2.imwrite(os.path.join(OUT_DIR, f"annotated_cad_{tag}.png"), res.ann_cad)
    st.success(f"Saved to the outputs/ folder as *_{tag}.*")

with st.expander("Method and limitations"):
    st.markdown("""
- **Match score** is a similarity (0–1) built from three signals — outline coverage, internal-detail agreement and edge energy — each compared with same-type peers in the same image. It is **not** a probability or statistical confidence.
- **Thresholds** come from the provided sample images. That is a documented calibration, not a measured accuracy.
- **Hidden parts** (occluded in this camera view) are excluded rather than reported missing.
- **Known limits:** a bolt that is present but displaced or rotated, or a head scribbled over, may not be flagged; thin slivers on the object edge go to REVIEW. Peer comparison assumes most parts of a type are present.
""")
st.caption("InspectIQ · classical computer vision (OpenCV) · no training, no external APIs")