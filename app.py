"""Run the CourtPredict Streamlit dashboard."""
import streamlit as st

from src.court.app import render_app

st.set_page_config(page_title="CourtPredict", page_icon="🏀", layout="wide", initial_sidebar_state="auto")
render_app()
