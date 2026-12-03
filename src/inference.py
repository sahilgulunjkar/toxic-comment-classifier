"""Model inference, threshold evaluation, and token attribution helpers."""

from datetime import datetime
import time
import pandas as pd
from src.constants import LABELS

VERDICT_BADGES = {
    "flagged": "🚨 Flagged",
    "review": "⚠️ Review",
    "safe": "✅ Safe",
}


def classify_score(score: float, flag_threshold: float, review_threshold: float):
  """Map a probability score to a moderation status key, label, and color."""
  if score >= flag_threshold:
    return "flagged", "FLAGGED", "#ef4444"
  if score >= review_threshold:
    return "review", "REVIEW", "#f59e0b"
  return "safe", "PASS", "#10b981"


def analyze_single_comment(comment: str, model) -> dict:
  """Run inference and extract per-category TF-IDF × LogReg token contributions."""
  start = time.perf_counter()
  cleaned_text = ""
  matched_features = 0
  contributions = {label: {"positive": [], "negative": []} for label in LABELS}

  if hasattr(model, "named_steps") and {
      "text_cleaner",
      "tfidf_vectorizer",
      "classifier",
  }.issubset(model.named_steps):
    cleaner = model.named_steps["text_cleaner"]
    vectorizer = model.named_steps["tfidf_vectorizer"]
    classifier = model.named_steps["classifier"]

    cleaned_docs = cleaner.transform(pd.Series([comment]))
    cleaned_text = cleaned_docs[0] if cleaned_docs else ""
    x_vec = vectorizer.transform(cleaned_docs)
    probs_arr = classifier.predict_proba(x_vec)[0]

    nz_cols = x_vec.nonzero()[1]
    matched_features = len(nz_cols)
    if matched_features > 0 and hasattr(classifier, "estimators_"):
      feature_names = vectorizer.get_feature_names_out()
      for idx, label in enumerate(LABELS):
        coefs = classifier.estimators_[idx].coef_[0]
        pos_items = []
        neg_items = []
        for col_idx in nz_cols:
          weight = float(x_vec[0, col_idx] * coefs[col_idx])
          term = str(feature_names[col_idx])
          if weight > 0:
            pos_items.append((term, weight))
          elif weight < 0:
            neg_items.append((term, weight))
        pos_items.sort(key=lambda item: item[1], reverse=True)
        neg_items.sort(key=lambda item: item[1])
        contributions[label]["positive"] = pos_items[:6]
        contributions[label]["negative"] = neg_items[:4]
  else:
    probs_arr = model.predict_proba(pd.Series([comment]))[0]

  latency_ms = (time.perf_counter() - start) * 1000.0
  probs = {label: float(score) for label, score in zip(LABELS, probs_arr)}

  return {
      "comment": comment,
      "probs": probs,
      "cleaned_text": cleaned_text,
      "matched_features": matched_features,
      "contributions": contributions,
      "latency_ms": latency_ms,
      "timestamp": datetime.now().strftime("%H:%M:%S"),
  }


def evaluate_probs(
    probs: dict, thresholds: dict, review_margin: float = 0.15
) -> dict:
  """Evaluate per-category probabilities against configured thresholds."""
  flagged_labels = []
  review_labels = []
  rows = []

  for label, score in sorted(
      probs.items(), key=lambda item: item[1], reverse=True
  ):
    flag_thr = thresholds[label]
    rev_thr = max(0.15, round(flag_thr - review_margin, 2))
    status_key, status_text, bar_color = classify_score(score, flag_thr, rev_thr)
    if status_key == "flagged":
      flagged_labels.append(label)
    elif status_key == "review":
      review_labels.append(label)
    rows.append({
        "label": label,
        "score": score,
        "flag_threshold": flag_thr,
        "review_threshold": rev_thr,
        "status_key": status_key,
        "status_text": status_text,
        "bar_color": bar_color,
    })

  peak_label, peak_score = max(probs.items(), key=lambda item: item[1])
  if flagged_labels:
    verdict_key = "flagged"
    verdict_title = "Action Required — Content Flagged"
    verdict_icon = "🚨"
    verdict_desc = (
        f"Exceeded moderation threshold in {len(flagged_labels)} of "
        f"{len(LABELS)} categories."
    )
  elif review_labels:
    verdict_key = "review"
    verdict_title = "Borderline — Recommended for Human Review"
    verdict_icon = "⚠️"
    verdict_desc = (
        "No category crossed the hard flag threshold, but "
        f"{len(review_labels)} fell inside the watch band."
    )
  else:
    verdict_key = "safe"
    verdict_title = "Safe — Approved for Publishing"
    verdict_icon = "✅"
    verdict_desc = "All six toxicity categories remain below moderation thresholds."

  return {
      "rows": rows,
      "flagged_labels": flagged_labels,
      "review_labels": review_labels,
      "peak_label": peak_label,
      "peak_score": peak_score,
      "verdict_key": verdict_key,
      "verdict_badge": VERDICT_BADGES[verdict_key],
      "verdict_title": verdict_title,
      "verdict_icon": verdict_icon,
      "verdict_desc": verdict_desc,
  }
