from __future__ import annotations
import streamlit as st
def inject_theme() -> None:
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

    :root {
        --bg-0: #0b0f1a;
        --bg-1: #0f1629;
        --bg-2: #121b2f;
        --panel: #121927;
        --panel-2: #0f1522;
        --text: #e6edf6;
        --muted: #9fb0c7;
        --teal: #20f1c6;
        --amber: #f3b43f;
        --red: #ff5d5d;
        --green: #26d07c;
        --line: rgba(255,255,255,0.08);
        --glow: 0 0 18px rgba(32, 241, 198, 0.2);
    }

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
        color: var(--text);
    }

    .stApp {
        background:
            radial-gradient(1200px 800px at 10% -10%, rgba(32, 241, 198, 0.15), transparent 60%),
            radial-gradient(900px 600px at 90% -20%, rgba(243, 180, 63, 0.12), transparent 60%),
            linear-gradient(135deg, var(--bg-0), var(--bg-1) 60%, var(--bg-2));
    }

    header, footer,
    [data-testid="stToolbar"],
    [data-testid="stStatusWidget"],
    [data-testid="stAppDeployButton"],
    [data-testid="stHeader"],
    [data-testid="stAppToolbar"],
    [data-testid="stDecoration"],
    div[data-testid="stToolbar"] {
        display: none;
        visibility: hidden;
        height: 0;
    }

    .lc-header {
        background: linear-gradient(120deg, rgba(32,241,198,0.15), rgba(255,255,255,0.02));
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 24px;
        margin-bottom: 16px;
        box-shadow: var(--glow);
        animation: fadeIn 0.8s ease-in-out;
    }

    .lc-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 28px;
        font-weight: 700;
        margin: 0;
        letter-spacing: 0.8px;
    }

    .lc-subtitle {
        color: var(--muted);
        margin-top: 4px;
        font-size: 14px;
    }

    .lc-card {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        animation: slideUp 0.6s ease;
    }

    .lc-card h4 {
        margin: 0 0 6px 0;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 14px;
        letter-spacing: 0.6px;
        color: var(--muted);
        text-transform: uppercase;
    }

    .lc-card .value {
        font-size: 18px;
        font-weight: 600;
    }

    .lc-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: rgba(32,241,198,0.15);
        color: var(--teal);
        border: 1px solid rgba(32,241,198,0.4);
    }

    .lc-pill.red {
        background: rgba(255,93,93,0.15);
        color: var(--red);
        border-color: rgba(255,93,93,0.5);
    }

    .lc-pill.amber {
        background: rgba(243,180,63,0.15);
        color: var(--amber);
        border-color: rgba(243,180,63,0.5);
    }

    .lc-banner {
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 12px;
        border: 1px solid rgba(255,93,93,0.5);
        background: linear-gradient(120deg, rgba(255,93,93,0.25), rgba(255,93,93,0.05));
        box-shadow: 0 0 22px rgba(255,93,93,0.25);
        animation: pulse 1.8s ease-in-out infinite;
    }

    @keyframes pulse {
        0% { transform: translateY(0); opacity: 0.9; }
        50% { transform: translateY(-2px); opacity: 1; }
        100% { transform: translateY(0); opacity: 0.9; }
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes slideUp {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_header(title: str, subtitle: str, status_label: str, status_class: str = "") -> None:
    pill_class = f"lc-pill {status_class}".strip()
    st.markdown(
        f"""
        <div class="lc-header">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <div class="lc-title">{title}</div>
                    <div class="lc-subtitle">{subtitle}</div>
                </div>
                <div class="{pill_class}">{status_label}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, value: str, subtitle: str = "") -> None:
    subtitle_html = f"<div class=\"lc-subtitle\">{subtitle}</div>" if subtitle else ""
    st.markdown(
        f"""
        <div class="lc-card">
            <h4>{title}</h4>
            <div class="value">{value}</div>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def banner(message: str) -> None:
    st.markdown(
        f"""
        <div class="lc-banner">{message}</div>
        """,
        unsafe_allow_html=True,
    )