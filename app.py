from pathlib import Path
import re

import joblib
import nltk
from nltk.corpus import stopwords
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import spacy
import streamlit as st

from src.constants import (
    CATEGORY_META,
    LABELS,
    PRESET_EXAMPLES,
    SENSITIVITY_PRESETS,
)
from src.inference import analyze_single_comment, evaluate_probs
from src.ui import (
    inject_custom_css,
    render_category_card,
    render_hero,
    render_kpi_grid,
    render_sidebar_model_card,
    render_token_chips,
    render_verdict_banner,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "jigsaw_toxicity_engine_v1.pkl"
CSS_PATH = BASE_DIR / "assets" / "styles.css"

st.set_page_config(
    page_title="Toxic Comment Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_nlp_assets():
  nltk.download("stopwords", quiet=True)
  loaded_stop_words = set(stopwords.words("english"))
  loaded_nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
  return loaded_stop_words, loaded_nlp


stop_words, nlp = load_nlp_assets()


# Defined in __main__ so joblib can unpickle the saved sklearn Pipeline
class EnterpriseTextCleaner(BaseEstimator, TransformerMixin):

  def __init__(self, use_lemmatization=True):
    self.use_lemmatization = use_lemmatization

  def fit(self, x, y=True):
    return self

  def transform(self, x):
    texts = x.tolist() if isinstance(x, pd.Series) else x
    cleaned_texts = []
    for text in texts:
      text = str(text).lower()
      text = re.sub(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", " ", text)
      text = re.sub(r"http\S+|www\S+|https\S+", " ", text, flags=re.MULTILINE)
      text = re.sub(r"\n", " ", text)
      text = re.sub(r"[^a-z\s]", " ", text)
      text = re.sub(r"\s+", " ", text).strip()
      cleaned_texts.append(text)

    if self.use_lemmatization:
      final_docs = []
      # n_process=1 is safer and faster for single comments on free cloud servers
      for doc in nlp.pipe(cleaned_texts, batch_size=1, n_process=1):
        tokens = [
            token.lemma_
            for token in doc
            if token.text not in stop_words and len(token.lemma_) > 2
        ]
        final_docs.append(" ".join(tokens))
      return final_docs
    return cleaned_texts


@st.cache_resource(show_spinner="Loading Jigsaw toxicity engine...")
def load_model():
  return joblib.load(MODEL_PATH)


def init_session_state():
  defaults = {
      "comment_input": "",
      "last_analysis": None,
      "history": [],
      "batch_df": None,
      "sensitivity_preset": "Balanced",
      "global_threshold": 0.50,
  }
  for key, val in defaults.items():
    if key not in st.session_state:
      st.session_state[key] = val

  for label in LABELS:
    key = f"thr_{label}"
    if key not in st.session_state:
      st.session_state[key] = st.session_state["global_threshold"]


def set_comment_preset(text: str):
  st.session_state["comment_input"] = text


def on_preset_change():
  choice = st.session_state.get("sensitivity_preset")
  if choice is None:
    st.session_state["sensitivity_preset"] = "Custom"
    return
  if choice in SENSITIVITY_PRESETS:
    val = SENSITIVITY_PRESETS[choice]
    st.session_state["global_threshold"] = val
    for label in LABELS:
      st.session_state[f"thr_{label}"] = val


def on_global_threshold_change():
  val = st.session_state["global_threshold"]
  for label in LABELS:
    st.session_state[f"thr_{label}"] = val
  matched = next(
      (
          name
          for name, preset_val in SENSITIVITY_PRESETS.items()
          if abs(val - preset_val) < 1e-6
      ),
      "Custom",
  )
  st.session_state["sensitivity_preset"] = matched


def on_category_threshold_change():
  st.session_state["sensitivity_preset"] = "Custom"


def render_sidebar() -> dict:
  with st.sidebar:
    st.markdown("## ⚙️ Moderation Controls")
    st.segmented_control(
        "Sensitivity Preset",
        options=["Strict", "Balanced", "Lenient", "Custom"],
        key="sensitivity_preset",
        on_change=on_preset_change,
        help="Strict flags more aggressively (30%); Balanced uses 50%; Lenient uses 70%.",
    )
    st.slider(
        "Flag Threshold",
        min_value=0.10,
        max_value=0.90,
        step=0.05,
        format="%.2f",
        key="global_threshold",
        on_change=on_global_threshold_change,
        help="Comments scoring at or above this probability are flagged.",
    )

    thresholds = {}
    with st.expander("Fine-tune per category", expanded=False):
      st.caption("Override the threshold for individual categories.")
      for label in LABELS:
        meta = CATEGORY_META[label]
        thresholds[label] = st.slider(
            f"{meta['icon']} {meta['title']}",
            min_value=0.10,
            max_value=0.95,
            step=0.05,
            key=f"thr_{label}",
            on_change=on_category_threshold_change,
        )

    st.divider()
    st.markdown("### 📊 Session Overview")
    history = st.session_state["history"]
    flagged_count = sum(
        1
        for item in history
        if evaluate_probs(item["probs"], thresholds)["verdict_key"] == "flagged"
    )
    col_a, col_b = st.columns(2)
    col_a.metric("Checked", len(history))
    col_b.metric("Flagged", flagged_count)

    if history and st.button("Clear History", width="stretch"):
      st.session_state["history"] = []
      st.session_state["last_analysis"] = None
      st.rerun()

    st.divider()
    st.markdown("### 🧠 Model Architecture")
    render_sidebar_model_card()
    return thresholds


def render_single_inspector(model, thresholds: dict):
  st.caption("Try a quick sample or enter your own comment below:")
  preset_cols = st.columns(len(PRESET_EXAMPLES) + 1)
  for idx, (btn_label, sample_text) in enumerate(PRESET_EXAMPLES.items()):
    preset_cols[idx].button(
        btn_label,
        key=f"preset_{idx}",
        width="stretch",
        on_click=set_comment_preset,
        args=(sample_text,),
    )
  preset_cols[-1].button(
      "🧹 Clear",
      key="preset_clear",
      width="stretch",
      on_click=set_comment_preset,
      args=("",),
  )

  comment = st.text_area(
      "Comment to Moderate",
      key="comment_input",
      height=130,
      placeholder="Paste or type a user comment, forum reply, or chat message...",
      label_visibility="collapsed",
  )

  word_count = len(comment.split()) if comment.strip() else 0
  action_col, meta_col = st.columns([1, 2])
  with action_col:
    analyze_clicked = st.button(
        "🔍 Analyze Comment", type="primary", width="stretch"
    )
  with meta_col:
    st.markdown(
        f"<div class='tcc-inline-meta'>"
        f"{word_count} words · {len(comment)} characters · "
        f"Adjusting sidebar thresholds updates verdicts live"
        f"</div>",
        unsafe_allow_html=True,
    )

  if analyze_clicked:
    if not comment.strip():
      st.warning("Please enter a comment or select one of the sample presets.")
    else:
      with st.spinner("Running preprocessing and multi-label scoring..."):
        result = analyze_single_comment(comment, model)
      st.session_state["last_analysis"] = result
      st.session_state["history"].insert(0, result)
      st.session_state["history"] = st.session_state["history"][:50]

  analysis = st.session_state.get("last_analysis")
  if not analysis:
    st.info(
        "Enter a comment above and click **Analyze Comment** to view toxicity probabilities, "
        "threshold diagnostics, and token-level explanations."
    )
    return

  evaluation = evaluate_probs(analysis["probs"], thresholds)
  render_verdict_banner(evaluation)
  render_kpi_grid(analysis, evaluation)

  st.subheader("Category Breakdown")
  left_col, right_col = st.columns(2)
  for idx, row in enumerate(evaluation["rows"]):
    with (left_col if idx % 2 == 0 else right_col):
      render_category_card(row)

  st.subheader("🔎 Model Explainability")
  explain_col, pipe_col = st.columns([1.35, 1])
  with explain_col:
    selected_label = st.selectbox(
        "Inspect contributing words / bigrams for category:",
        options=[row["label"] for row in evaluation["rows"]],
        format_func=lambda lbl: (
            f"{CATEGORY_META[lbl]['icon']} {CATEGORY_META[lbl]['title']} "
            f"({analysis['probs'][lbl] * 100:.1f}%)"
        ),
    )
    cat_contribs = analysis["contributions"][selected_label]
    pos_tokens, neg_tokens = cat_contribs["positive"], cat_contribs["negative"]

    if not pos_tokens and not neg_tokens:
      st.info(
          "No recognized vocabulary n-grams remained after cleaning and lemmatization, "
          "so this prediction reflects the classifier's baseline prior."
      )
    else:
      st.markdown("**Risk-Increasing Terms** *(TF-IDF × LogReg weight)*")
      if pos_tokens:
        render_token_chips(pos_tokens, positive=True)
      else:
        st.caption("None of the matched terms pushed risk upward for this category.")

      st.markdown("**Mitigating / Neutralizing Terms**")
      if neg_tokens:
        render_token_chips(neg_tokens, positive=False)
      else:
        st.caption("No matched terms reduced risk for this category.")

  with pipe_col:
    with st.container(border=True):
      st.markdown("**Preprocessing Pipeline Preview**")
      st.caption(
          "Text after URL/IP removal, lowercase normalization, stopword filtering, "
          "and spaCy lemmatization:"
      )
      st.code(analysis["cleaned_text"] or "(empty after cleaning)", language=None)
      st.caption(
          f"Matched **{analysis['matched_features']}** active TF-IDF features "
          "out of 25,000 learned n-grams."
      )


def render_batch_moderation(model, thresholds: dict):
  st.markdown("Score multiple comments at once by pasting lines or uploading a CSV file.")
  input_mode = st.radio(
      "Batch Input Source",
      options=["Paste Multiple Lines", "Upload CSV File"],
      horizontal=True,
  )

  comments_to_score = []
  if input_mode == "Paste Multiple Lines":
    raw_batch = st.text_area(
        "Comments (one per line)",
        height=160,
        placeholder=(
            "Thanks for sharing this great tutorial!\n"
            "You are such a pathetic loser.\n"
            "I disagree with your point, here is why..."
        ),
    )
    if raw_batch.strip():
      comments_to_score = [line.strip() for line in raw_batch.splitlines() if line.strip()]
  else:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
      try:
        df_in = pd.read_csv(uploaded)
      except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return
      if df_in.empty:
        st.warning("The uploaded CSV has no rows.")
        return

      text_cols = [
          col
          for col in df_in.columns
          if df_in[col].dtype == object or str(df_in[col].dtype) == "string"
      ]
      selected_col = st.selectbox(
          "Select comment column", options=text_cols or list(df_in.columns)
      )
      max_rows = st.number_input(
          "Max rows to process",
          min_value=1,
          max_value=min(2000, len(df_in)),
          value=min(200, len(df_in)),
      )
      comments_to_score = [
          c
          for c in df_in[selected_col].fillna("").astype(str).head(int(max_rows))
          if c.strip()
      ]

  if st.button(
      f"⚡ Run Batch Analysis ({len(comments_to_score)} comments)",
      type="primary",
      disabled=len(comments_to_score) == 0,
  ):
    with st.spinner(f"Scoring {len(comments_to_score)} comments..."):
      prob_matrix = model.predict_proba(pd.Series(comments_to_score))
      records = []
      for text, row_probs in zip(comments_to_score, prob_matrix):
        prob_dict = {lbl: float(p) for lbl, p in zip(LABELS, row_probs)}
        ev = evaluate_probs(prob_dict, thresholds)
        record = {
            "Comment": text,
            "Verdict": ev["verdict_badge"],
            "Peak Risk": round(ev["peak_score"] * 100, 1),
            "Top Category": CATEGORY_META[ev["peak_label"]]["title"],
        }
        for lbl in LABELS:
          record[CATEGORY_META[lbl]["title"]] = round(prob_dict[lbl] * 100, 1)
        records.append(record)
      st.session_state["batch_df"] = pd.DataFrame(records)

  batch_df = st.session_state.get("batch_df")
  if batch_df is not None and not batch_df.empty:
    total = len(batch_df)
    flagged = int((batch_df["Verdict"] == "🚨 Flagged").sum())
    review = int((batch_df["Verdict"] == "⚠️ Review").sum())
    safe_pct = ((total - flagged - review) / total) * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Scored", total)
    k2.metric("Flagged", flagged)
    k3.metric("Needs Review", review)
    k4.metric("Clean Rate", f"{safe_pct:.1f}%")

    filter_opt = st.segmented_control(
        "Filter Rows",
        options=["All", "Flagged Only", "Flagged & Review"],
        default="All",
    )
    view_df = batch_df
    if filter_opt == "Flagged Only":
      view_df = batch_df[batch_df["Verdict"] == "🚨 Flagged"]
    elif filter_opt == "Flagged & Review":
      view_df = batch_df[batch_df["Verdict"] != "✅ Safe"]

    col_cfg = {
        "Comment": st.column_config.TextColumn("Comment", width="large"),
        "Peak Risk": st.column_config.ProgressColumn(
            "Peak Risk (%)", min_value=0, max_value=100, format="%.1f%%"
        ),
    }
    for lbl in LABELS:
      title = CATEGORY_META[lbl]["title"]
      col_cfg[title] = st.column_config.ProgressColumn(
          title, min_value=0, max_value=100, format="%.1f%%"
      )

    st.dataframe(view_df, width="stretch", hide_index=True, column_config=col_cfg)
    st.download_button(
        "⬇️ Download Scored CSV",
        data=batch_df.to_csv(index=False).encode("utf-8"),
        file_name="toxicity_batch_results.csv",
        mime="text/csv",
    )


def render_history_tab(thresholds: dict):
  history = st.session_state["history"]
  if not history:
    st.info(
        "No comments analyzed in this session yet. Analyze a comment in the "
        "**Comment Inspector** tab to build your audit trail."
    )
    return

  rows = []
  for item in history:
    ev = evaluate_probs(item["probs"], thresholds)
    flagged_names = ", ".join(
        CATEGORY_META[lbl]["title"] for lbl in ev["flagged_labels"]
    )
    rows.append({
        "Time": item["timestamp"],
        "Verdict": ev["verdict_badge"],
        "Peak Risk (%)": round(ev["peak_score"] * 100, 1),
        "Flagged Categories": flagged_names or "—",
        "Comment": item["comment"],
    })

  history_df = pd.DataFrame(rows)
  st.dataframe(
      history_df,
      width="stretch",
      hide_index=True,
      column_config={
          "Peak Risk (%)": st.column_config.ProgressColumn(
              "Peak Risk (%)", min_value=0, max_value=100, format="%.1f%%"
          ),
          "Comment": st.column_config.TextColumn("Comment", width="large"),
      },
  )
  st.download_button(
      "⬇️ Export Session History (CSV)",
      data=history_df.to_csv(index=False).encode("utf-8"),
      file_name="toxicity_session_history.csv",
      mime="text/csv",
  )


def main():
  init_session_state()
  inject_custom_css(CSS_PATH)
  thresholds = render_sidebar()
  model = load_model()

  render_hero()
  tab_single, tab_batch, tab_history = st.tabs([
      "🔍 Comment Inspector",
      "📄 Batch Moderation",
      f"🕘 Session History ({len(st.session_state['history'])})",
  ])

  with tab_single:
    render_single_inspector(model, thresholds)
  with tab_batch:
    render_batch_moderation(model, thresholds)
  with tab_history:
    render_history_tab(thresholds)


if __name__ == "__main__":
  main()
