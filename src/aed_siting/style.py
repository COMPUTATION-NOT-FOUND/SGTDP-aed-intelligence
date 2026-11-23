"""Presentation layer for the Streamlit app.

Colours, type and radii come from `.streamlit/config.toml`. This module adds the
few things the theme cannot express: card surfaces for metrics, a compact safety
banner, calmer tabs and a page header. It changes looks only, never content.
"""

from __future__ import annotations

from html import escape

import streamlit as st

_CSS = """
<style>
:root {
  --canvas: #F4F7FB; --surface: #FFFFFF; --primary: #2F5BC2; --primary-soft: #E8F0FF;
  --ink: #1A2230; --muted: #565E6C; --faint: #808693;
  --border: #CCD1DB; --hairline: #E2E6EE;
  --bad: #BA362E; --bad-soft: #FFEAE7;
  --shadow-rest: 0 1px 2px rgb(26 34 48 / .06);
  --shadow-float: 0 1px 2px rgb(26 34 48 / .06), 0 8px 24px rgb(26 34 48 / .12);
}

/* Page frame */
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem; max-width: 1280px; }
p, li { line-height: 1.45; }

/* Header */
.aed-head { margin: 0 0 1.25rem; }
.aed-eyebrow { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center;
  font-size: 13px; color: var(--muted); margin-bottom: .5rem; }
.aed-chip { display: inline-flex; align-items: center; gap: .35rem; padding: 2px 10px;
  border-radius: 999px; background: var(--primary-soft); color: var(--primary);
  font-weight: 600; font-size: 12px; }
.aed-head h1 { font-size: 28px; line-height: 1.2; font-weight: 700; margin: 0 0 .5rem;
  padding: 0; letter-spacing: -0.01em; color: var(--ink); }
.aed-summary { font-size: 16px; color: var(--muted); max-width: 72ch; margin: 0; }
.aed-summary strong { color: var(--ink); font-weight: 600; }
.aed-summary .up { color: var(--primary); }

/* Callouts, including the safety banner: present on every tab, sized as a notice */
[data-testid="stAlertContainer"] { padding: .65rem .9rem; border-radius: 10px; }
[data-testid="stAlertContent"] p { font-size: 14px; line-height: 1.45; }

/* Metrics as cards */
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--hairline);
  border-radius: 12px; padding: 14px 16px; box-shadow: var(--shadow-rest); min-height: 124px; }
[data-testid="stMetricLabel"] p { font-size: 13px; color: var(--muted); font-weight: 500; }
[data-testid="stMetricValue"] { font-size: 26px; font-weight: 700; color: var(--ink);
  font-variant-numeric: tabular-nums; }

/* Tabs: underline style with a clear active state */
[data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--hairline); }
button[data-baseweb="tab"] { padding: .55rem .9rem; border-radius: 8px 8px 0 0; }
button[data-baseweb="tab"] p { font-size: 14px; font-weight: 500; color: var(--muted); }
button[data-baseweb="tab"]:hover p { color: var(--ink); }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--primary); font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: var(--primary); height: 2px; }
[data-baseweb="tab-border"] { display: none; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1rem; }

/* Cards for expanders, tables, charts and maps */
[data-testid="stExpander"] details { background: var(--surface); border-color: var(--hairline);
  border-radius: 12px; }
[data-testid="stExpander"] summary p { font-weight: 500; }
[data-testid="stDataFrame"], [data-testid="stDeckGlJsonChart"] {
  border: 1px solid var(--hairline); border-radius: 12px; overflow: hidden; }
[data-testid="stVegaLiteChart"] { background: var(--surface); border-radius: 12px; }

/* Sidebar: numbered steps read as section headings */
[data-testid="stSidebar"] { border-right: 1px solid var(--hairline); }
[data-testid="stSidebar"] h3 { font-size: 14px; font-weight: 600; color: var(--ink);
  margin-top: .75rem; }
[data-testid="stSidebar"] [data-testid="stExpander"] details { border-radius: 10px; }

/* Site editor: status pills and the selected-site card. Pill colours match the
   map markers (viz.PROPOSED / PINNED / VETOED) so the panel and map read as one. */
.aed-tag { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 12px;
  font-weight: 600; line-height: 1.6; vertical-align: 1px; white-space: nowrap; }
.aed-tag.plan { background: #FBE7E6; color: #A8322F; }
.aed-tag.pin { background: #E2F4EC; color: #1E7A52; }
.aed-tag.veto { background: #ECECEF; color: #4A4A52; }
.aed-tag.idle { background: var(--primary-soft); color: var(--primary); }
.aed-site { margin: .25rem 0 .5rem; }
.aed-site-name { font-size: 16px; font-weight: 600; color: var(--ink); line-height: 1.3; }
.aed-site-meta { font-size: 13px; color: var(--muted); margin-top: .2rem;
  font-variant-numeric: tabular-nums; }
.aed-site-line { font-size: 14px; color: var(--muted); margin: .45rem 0 0; }
/* Keep the site editor in view while the queue below the map is scrolled. */
@media (min-width: 901px) {
  [data-testid="stLayoutWrapper"]:has(> .st-key-plan_side) { position: sticky; top: 4rem; }
}
.aed-change { font-size: 14px; color: var(--ink); }
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--surface); border-radius: 12px; }

/* Footer caption */
.aed-foot { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--hairline);
  font-size: 12px; color: var(--faint); }

@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-left: 16px; padding-right: 16px; }
  .aed-head h1 { font-size: 22px; }
  .aed-summary { font-size: 15px; }
}
</style>
"""


def apply() -> None:
    """Inject the style layer. Call once per run, before any content."""
    st.markdown(_CSS, unsafe_allow_html=True)


def header(
    town: str, existing: int, baseline: float, minutes: float, budget: int, after: float
) -> None:
    """Page header: context line, question, and the one-sentence answer."""
    gain = after - baseline
    st.markdown(
        f"""
<div class="aed-head">
  <div class="aed-eyebrow"><span class="aed-chip">Planning prototype</span>
    <span>Public AED siting · Singapore</span></div>
  <h1>Where should the next AEDs go?</h1>
  <p class="aed-summary"><strong>{escape(town)}</strong> has <strong>{existing} public AEDs</strong>
  (heart defibrillators). <strong>{baseline:.0%}</strong> of people (modelled) are within a
  {minutes:.0f}-minute round trip on foot of one. Funding <strong>{budget} more</strong> in the
  best places would raise that to <strong class="up">{after:.0%}</strong>
  (+{gain * 100:.1f} points). New here? Open <strong>Start here</strong>.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def footer(text: str) -> None:
    """Quiet provenance line under the tabs."""
    st.markdown(f'<div class="aed-foot">{escape(text)}</div>', unsafe_allow_html=True)
