import numpy as np
import pandas as pd

from app.inference import Prediction
from app.interpret import confidence_level, interpret_comparison, interpret_prediction, study_findings


def pred(label, conf, focus=0.6, ms=10.0):
    rest = (1 - conf) / 3
    probs = {c: (conf if c == label else rest) for c in ["good", "satisfactory", "poor", "very_poor"]}
    if label == "poor":
        probs["satisfactory"] += 0.0
    return Prediction(label, probs, np.zeros((224, 224, 3), np.uint8), ms, focus)


def test_confidence_levels():
    assert confidence_level(0.95) == "high"
    assert confidence_level(0.7) == "moderate"
    assert confidence_level(0.4) == "low"


def test_interpret_prediction_mentions_class_second_and_focus():
    p = Prediction("poor", {"good": 0.05, "satisfactory": 0.30, "poor": 0.60, "very_poor": 0.05},
                   np.zeros((224, 224, 3), np.uint8), 5.0, 0.35)
    text = " ".join(interpret_prediction(p))
    assert "Poor" in text and "60%" in text and "moderate" in text
    assert "Satisfactory" in text and "30%" in text          # second most likely class
    assert "35%" in text and "upper" in text                 # low road focus is flagged


def test_interpret_comparison_agreement_and_fastest():
    preds = {"A": pred("good", 0.9, ms=50), "B": pred("good", 0.8, ms=5), "C": pred("poor", 0.7, ms=1)}
    text = " ".join(interpret_comparison(preds))
    assert "2/3" in text and "Good" in text
    assert "B" in text                                        # fastest among the agreeing models
    assert "C" in text                                        # the disagreeing model is named


def test_interpret_comparison_tie_has_no_majority():
    preds = {"A": pred("good", 0.7), "B": pred("good", 0.6), "C": pred("satisfactory", 0.5),
             "D": pred("satisfactory", 0.5), "E": pred("poor", 0.4)}
    text = " ".join(interpret_comparison(preds))
    assert "no majority" in text.lower()
    assert "Good" in text and "Satisfactory" in text and "Poor" in text
    assert "majority answer" not in text                     # no "fastest model giving the majority answer"


def test_interpret_comparison_unanimous():
    preds = {"A": pred("good", 0.9), "B": pred("good", 0.8)}
    assert "all 2 models agree" in " ".join(interpret_comparison(preds)).lower()


def test_study_findings_from_tables(tmp_path):
    pd.DataFrame({
        "Model": ["CNN (scratch)", "AlexNet", "AlexNet", "ViT-B/16"],
        "Strategy": ["From scratch", "Partial fine-tuning", "Full fine-tuning", "Full fine-tuning"],
        "Runs": [1, 3, 3, 1], "F1-score": [0.90, 0.94, 0.93, 0.95], "F1 std": [np.nan, 0.004, 0.006, np.nan],
        "Params (M)": [4.7, 57.0, 57.0, 85.8], "Latency (ms)": [2.5, 2.1, 2.1, 15.5],
    }).to_csv(tmp_path / "global_results.csv", index=False)
    text = " ".join(study_findings(tmp_path, {}))
    assert "ViT-B/16" in text and "0.950" in text             # best model
    assert "+0.050" in text                                   # gain over the scratch CNN
    assert "0.010" in text                                    # spread between pretrained models (0.95 - 0.94)
