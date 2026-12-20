"""ShapeVision AI: interactive dashboard for the ECCE4216 Case Study 6 object-localisation project.

    streamlit run dashboard/app.py          (or double-click launch_dashboard.bat on Windows)

Runs offline on a CPU. Predictions come from the trained ONNX models; every chart of research results reads the
recorded values in dashboard/data/ (compiled by tools/build_app_data.py).
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

# a local icon: Streamlit loads Material page icons from the internet, and this app must stay offline
ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'icon.png')
st.set_page_config(page_title='ShapeVision AI', page_icon=ICON, layout='wide',
                   initial_sidebar_state='auto')

PAGES = [
    st.Page('views/overview.py', title='Overview', icon=':material/home:', default=True),
    st.Page('views/inference_lab.py', title='Inference lab', icon=':material/center_focus_strong:'),
    st.Page('views/dataset_explorer.py', title='Dataset explorer', icon=':material/grid_view:'),
    st.Page('views/experiment_explorer.py', title='Experiment explorer', icon=':material/science:'),
    st.Page('views/model_comparison.py', title='Model comparison', icon=':material/leaderboard:'),
    st.Page('views/classification.py', title='Classification metrics', icon=':material/fact_check:'),
    st.Page('views/architecture.py', title='CNN architecture', icon=':material/account_tree:'),
    st.Page('views/robustness_lab.py', title='Robustness lab', icon=':material/tune:'),
    st.Page('views/research.py', title='Research & references', icon=':material/menu_book:'),
]
nav = st.navigation(PAGES)

st.logo(ICON, size='large')
# Page width, and columns that stack on small windows: rows that hold charts become one column, rows of 4 or 5 small
# items become two per line (Streamlit itself only stacks columns on phones).
st.html('''<style>
.stMainBlockContainer {padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1480px;}
@media (max-width: 1150px) {
  .stMainBlockContainer {padding-left: 2rem; padding-right: 2rem;}
  [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]) {flex-wrap: wrap;}
  [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]) > [data-testid="stColumn"] {flex: 1 1 100%; min-width: 100%;}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4)):not(:has(> [data-testid="stColumn"]:nth-child(6))) {flex-wrap: wrap;}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4)):not(:has(> [data-testid="stColumn"]:nth-child(6)))
    > [data-testid="stColumn"] {flex: 1 1 calc(50% - 1rem); min-width: calc(50% - 1rem);}
}
@media (max-width: 640px) {.stMainBlockContainer {padding-left: 1rem; padding-right: 1rem;}}
</style>''')

with st.sidebar:
    st.markdown('**ShapeVision AI**  \nObject localisation on 64 × 64 synthetic images')
    status = common.model_status()
    if '__registry__' in status:
        st.error(f"Model registry unavailable: {status['__registry__']}")
    else:
        ok = [n for n in common.MODEL_ORDER if status.get(n) == 'ok']
        st.caption(f':material/memory: {len(ok)} of {len(status)} models ready  \n:material/wifi_off: runs offline on the CPU')
        for n in common.MODEL_ORDER:
            if n in status and status[n] != 'ok':
                st.warning(f'{common.SHORT.get(n, n)}: {status[n]}', icon=':material/error:')

nav.run()
