"""
Shared Streamlit theme, status badges, cached model resource, and browser audio helpers.
"""

from __future__ import annotations

import base64
from typing import Dict

import streamlit as st
import streamlit.components.v1 as components

import config
from src.alert_system import generate_alarm_wav_bytes
from src.model_loader import LoadedModels, load_models


CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B1120;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1E293B;
    }
    .dg-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    .dg-status-banner {
        border-radius: 12px;
        padding: 1rem 1.25rem;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
        letter-spacing: 0.03em;
        margin-bottom: 0.9rem;
    }
    .dg-awake { background: rgba(34, 197, 94, 0.16); border: 1px solid #22C55E; color: #4ADE80; }
    .dg-closed { background: rgba(250, 204, 21, 0.16); border: 1px solid #FACC15; color: #FDE047; }
    .dg-drowsy { background: rgba(239, 68, 68, 0.22); border: 2px solid #EF4444; color: #FCA5A5; }
    .dg-neutral { background: rgba(148, 163, 184, 0.14); border: 1px solid #64748B; color: #CBD5E1; }
    .dg-uncertain { background: rgba(245, 158, 11, 0.16); border: 1px solid #F59E0B; color: #FCD34D; }
    .dg-init { background: rgba(37, 99, 235, 0.16); border: 1px solid #3B82F6; color: #93C5FD; }
    .dg-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #1E293B;
        color: #93C5FD;
        border: 1px solid #334155;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
</style>
"""


STATUS_CSS_MAP: Dict[str, str] = {
    config.STATE_AWAKE: "dg-awake",
    config.STATE_EYES_CLOSED: "dg-closed",
    config.STATE_DROWSY: "dg-drowsy",
    config.STATE_NO_FACE: "dg-neutral",
    config.STATE_UNCERTAIN: "dg-uncertain",
    config.STATE_INITIALIZING: "dg-init",
}


def apply_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_status_banner(status: str) -> None:
    css_cls = STATUS_CSS_MAP.get(status, "dg-neutral")
    st.markdown(f'<div class="dg-status-banner {css_cls}">{status}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading YOLOv8n-Pose and Eye-State CNN models...")
def get_cached_models() -> LoadedModels:
    """Load models once per Streamlit server process."""
    return load_models(allow_yolo_download=True)


@st.cache_data
def get_alarm_wav_base64() -> str:
    wav_bytes = generate_alarm_wav_bytes()
    return base64.b64encode(wav_bytes).decode("ascii")


def play_browser_alarm_html(trigger_key: int) -> None:
    """
    Play the 440 Hz, 0.7s WAV alarm in the browser via HTML5 Audio.
    Note: Modern browsers require at least one prior user click/gesture on the page
    (such as clicking 'Start' or 'Test Alarm') to allow subsequent audio playback.
    """
    b64 = get_alarm_wav_base64()
    html = f"""
    <audio id="dg-alarm-{trigger_key}" autoplay>
        <source src="data:audio/wav;base64,{b64}" type="audio/wav">
    </audio>
    <script>
        (function() {{
            var el = document.getElementById("dg-alarm-{trigger_key}");
            if (el) {{
                el.volume = 0.85;
                var p = el.play();
                if (p !== undefined) {{
                    p.catch(function(err) {{ console.debug("Audio autoplay blocked until user gesture:", err); }});
                }}
            }}
        }})();
    </script>
    """
    components.html(html, height=0, width=0)
