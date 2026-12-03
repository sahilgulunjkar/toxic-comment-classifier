"""HTML and CSS UI component renderers for the Streamlit dashboard."""

import html
from pathlib import Path

import streamlit as st

from src.constants import CATEGORY_META, LABELS


def inject_custom_css(css_path: Path) -> None:
  """Load and inject the external stylesheet into the Streamlit page."""
  css = css_path.read_text(encoding="utf-8")
  st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_hero() -> None:
  """Render the top hero banner."""
  st.markdown(
      """
      <div class="tcc-hero">
        <div class="tcc-hero-badge">🛡️ Multi-Label Content Moderation</div>
        <h1 class="tcc-hero-title">Toxic Comment Classifier</h1>
        <p class="tcc-hero-sub">
          Real-time risk scoring across six toxicity categories with live threshold tuning,
          token-level model explainability, and batch moderation.
        </p>
      </div>
      """,
      unsafe_allow_html=True,
  )


def render_sidebar_model_card() -> None:
  """Render the model architecture summary card in the sidebar."""
  st.markdown(
      """
      <div class="tcc-side-card">
        <strong>Engine:</strong> Jigsaw Toxicity v1<br>
        <strong>Cleaner:</strong> URL/IP strip + spaCy lemma<br>
        <strong>Vectorizer:</strong> TF-IDF (1–2 n-grams, 25k)<br>
        <strong>Classifier:</strong> 6× One-vs-Rest LogReg
      </div>
      """,
      unsafe_allow_html=True,
  )


def render_verdict_banner(evaluation: dict) -> None:
  """Render the overall moderation verdict banner and triggered category pills."""
  verdict_key = evaluation["verdict_key"]
  tag_labels = evaluation["flagged_labels"] or evaluation["review_labels"]
  if tag_labels:
    tags_html = "".join(
        f"<span class='tcc-tag'>{CATEGORY_META[lbl]['icon']} "
        f"{html.escape(CATEGORY_META[lbl]['title'])}</span>"
        for lbl in tag_labels
    )
  else:
    tags_html = "<span class='tcc-tag'>All 6 Categories Clear</span>"

  st.markdown(
      f"""
      <div class="tcc-verdict tcc-verdict-{verdict_key}">
        <div class="tcc-verdict-left">
          <div class="tcc-verdict-icon">{evaluation['verdict_icon']}</div>
          <div>
            <div class="tcc-verdict-heading">{html.escape(evaluation['verdict_title'])}</div>
            <div class="tcc-verdict-desc">{html.escape(evaluation['verdict_desc'])}</div>
          </div>
        </div>
        <div class="tcc-verdict-tags">{tags_html}</div>
      </div>
      """,
      unsafe_allow_html=True,
  )


def render_kpi_grid(analysis: dict, evaluation: dict) -> None:
  """Render the 4-card summary KPI strip."""
  verdict_key = evaluation["verdict_key"]
  verdict_short = (
      "Flagged"
      if verdict_key == "flagged"
      else "Review"
      if verdict_key == "review"
      else "Safe"
  )
  peak_meta = CATEGORY_META[evaluation["peak_label"]]

  st.markdown(
      f"""
      <div class="tcc-kpi-grid">
        <div class="tcc-kpi-card">
          <div class="tcc-kpi-label">Moderation Verdict</div>
          <div class="tcc-kpi-value">{evaluation['verdict_icon']} {verdict_short}</div>
          <div class="tcc-kpi-sub">Active threshold policy</div>
        </div>
        <div class="tcc-kpi-card">
          <div class="tcc-kpi-label">Peak Risk Score</div>
          <div class="tcc-kpi-value">{evaluation['peak_score'] * 100:.1f}%</div>
          <div class="tcc-kpi-sub">{peak_meta['icon']} {html.escape(peak_meta['title'])}</div>
        </div>
        <div class="tcc-kpi-card">
          <div class="tcc-kpi-label">Flagged Categories</div>
          <div class="tcc-kpi-value">{len(evaluation['flagged_labels'])} / {len(LABELS)}</div>
          <div class="tcc-kpi-sub">{len(evaluation['review_labels'])} in review band</div>
        </div>
        <div class="tcc-kpi-card">
          <div class="tcc-kpi-label">Inference Speed</div>
          <div class="tcc-kpi-value">{analysis['latency_ms']:.1f} ms</div>
          <div class="tcc-kpi-sub">{analysis['matched_features']} vocab n-grams matched</div>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )


def render_category_card(row: dict) -> None:
  """Render a single category probability card with threshold marker."""
  meta = CATEGORY_META[row["label"]]
  pct = row["score"] * 100
  thr_pct = row["flag_threshold"] * 100
  status_key = row["status_key"]

  card_cls = "tcc-cat-card"
  badge_cls = "tcc-badge-safe"
  badge_prefix = "✅"
  if status_key == "flagged":
    card_cls += " tcc-cat-card-flagged"
    badge_cls = "tcc-badge-flagged"
    badge_prefix = "🚨"
  elif status_key == "review":
    card_cls += " tcc-cat-card-review"
    badge_cls = "tcc-badge-review"
    badge_prefix = "⚠️"

  st.markdown(
      f"""
      <div class="{card_cls}">
        <div class="tcc-cat-top">
          <div class="tcc-cat-name">
            <span>{meta['icon']}</span>
            <span>{html.escape(meta['title'])}</span>
          </div>
          <div class="tcc-cat-right">
            <span class="tcc-cat-score">{pct:.1f}%</span>
            <span class="tcc-badge {badge_cls}">{badge_prefix} {row['status_text']}</span>
          </div>
        </div>
        <div class="tcc-cat-desc">{html.escape(meta['description'])}</div>
        <div class="tcc-bar-track">
          <div class="tcc-bar-fill" style="width: {min(max(pct, 1.5), 100):.1f}%; background: {row['bar_color']};"></div>
          <div class="tcc-bar-marker" style="left: {thr_pct:.1f}%;" title="Threshold: {thr_pct:.0f}%"></div>
        </div>
        <div class="tcc-bar-meta">
          <span>Risk probability</span>
          <span>Threshold: {thr_pct:.0f}%</span>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )


def render_token_chips(items: list, positive: bool) -> None:
  """Render risk-increasing or mitigating n-gram chips."""
  chip_cls = "tcc-chip-pos" if positive else "tcc-chip-neg"
  sign = "+" if positive else ""
  chips = "".join(
      f"<span class='tcc-chip {chip_cls}'>"
      f"{html.escape(term)} "
      f"<span class='tcc-chip-weight'>{sign}{weight:.2f}</span>"
      f"</span>"
      for term, weight in items
  )
  st.markdown(f"<div class='tcc-chip-wrap'>{chips}</div>", unsafe_allow_html=True)
