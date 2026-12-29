
from pathlib import Path
import streamlit as st

# ============================================================
# SEISMIC ATLAS - UNIFIED APPLICATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Seismic Atlas | Unified Earthquake AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# APPLICATION STYLE
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(
                ellipse at 75% -15%,
                rgba(18, 75, 116, .25),
                transparent 42%
            ),
            #070d18;
        color: #e8f0fa;
    }

    [data-testid="stSidebar"] {
        background: #0b1422;
        border-right: 1px solid #1b2a3d;
    }

    .portal-title {
        font-size: 36px;
        font-weight: 850;
        color: #f3f7fc;
        letter-spacing: -1px;
    }

    .portal-subtitle {
        color: #93a9c2;
        font-size: 14px;
        margin-bottom: 20px;
    }

    .portal-section {
        color: #67c8ff;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
    }

    .portal-notice {
        border: 1px solid #6b5124;
        background: rgba(110, 78, 20, .16);
        color: #f4d99c;
        padding: 12px 15px;
        border-radius: 10px;
        font-size: 12px;
        line-height: 1.6;
    }

    div[data-testid="stMetric"] {
        background: #101f32;
        border: 1px solid #20364e;
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# PAGE REGISTRY
# ============================================================

PAGE_GROUPS = {
    "GLOBAL MONITORING": [
        {
            "title": "Live Earthquake Globe",
            "file": "app.py",
            "icon": "🌍",
            "description": "Live USGS observations and interactive 3D Earth.",
            "default": True,
        },
        {
            "title": "Live AI Screening",
            "file": "live_prediction.py",
            "icon": "🤖",
            "description": "Global model rankings across 2,592 grid cells.",
        },
    ],

    "EARTHQUAKE EXPLORATION": [
        {
            "title": "Historical Earthquake Replay",
            "file": "history_animation.py",
            "icon": "⏳",
            "description": "Explore historical seismic activity over time.",
        },
        {
            "title": "AI Historical Explorer",
            "file": "ai_history_explorer.py",
            "icon": "🧠",
            "description": "Compare historical observations with AI screening.",
        },
    ],

    "MODEL RESEARCH": [
        {
            "title": "Model Performance",
            "file": "model_performance.py",
            "icon": "📊",
            "description": "Evaluate classification and ranking performance.",
        },
        {
            "title": "Calibration Diagnostics",
            "file": "calibration_diagnostics.py",
            "icon": "📈",
            "description": "Examine score calibration and reliability.",
        },
        {
            "title": "Spatial Generalization",
            "file": "spatial_generalization_map.py",
            "icon": "🗺️",
            "description": "Evaluate performance on unseen geographic areas.",
        },
    ],
}

# ============================================================
# BUILD AVAILABLE NAVIGATION
# ============================================================

navigation = {}
available_pages = []
missing_pages = []

for group_name, page_definitions in PAGE_GROUPS.items():

    group_pages = []

    for page in page_definitions:

        page_path = DASHBOARD_DIR / page["file"]

        if not page_path.exists():

            missing_pages.append(page["file"])
            continue

        page_object = st.Page(
            str(page_path),
            title=page["title"],
            icon=page["icon"],
            default=page.get("default", False),
        )

        group_pages.append(page_object)

        available_pages.append(page)

    if group_pages:
        navigation[group_name] = group_pages

if not navigation:

    st.error("No dashboard pages were found.")
    st.stop()

# ============================================================
# CREATE STREAMLIT NAVIGATION
# ============================================================

selected_page = st.navigation(
    navigation,
    position="sidebar",
)

# Sidebar branding
st.sidebar.markdown(
    """
    <div style="
        font-size:23px;
        font-weight:850;
        color:#f3f7fc;
        padding:12px 0 2px 0;
    ">
        🌍 SEISMIC ATLAS
    </div>
    <div style="
        color:#7da2c4;
        font-size:10px;
        letter-spacing:2px;
        margin-bottom:12px;
    ">
        UNIFIED MONITORING CONSOLE
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.divider()

st.sidebar.caption(
    f"{len(available_pages)} dashboard modules available"
)

st.sidebar.caption(
    "Earthquake data: USGS"
)

st.sidebar.caption(
    "Research model: Five-year Random Forest"
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    <div style="
        color:#f0d79f;
        font-size:11px;
        line-height:1.6;
    ">
    Research prototype only.<br>
    Not an earthquake early-warning system.
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# MAIN PORTAL INFORMATION
# Only shown when the portal itself is selected.
# Individual page scripts render their own interfaces.
# ============================================================

selected_page.run()