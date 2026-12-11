"""Run the CourtPredict Streamlit dashboard."""
import os

import streamlit as st

from src.court.app import render_app
from src.phase2.config import ServiceSettings

st.set_page_config(page_title="CourtPredict", page_icon="🏀", layout="wide", initial_sidebar_state="auto")
render_app(ServiceSettings.load(os.environ.get("COURTPREDICT_CONFIG", "phase1.toml"), os.environ.get("COURTPREDICT_ROOT")))
