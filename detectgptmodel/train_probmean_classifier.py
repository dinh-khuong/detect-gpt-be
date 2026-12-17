"""Huấn luyện mô hình hồi quy logistic cho phương pháp prob_mean.

Tái hiện đúng mô hình trong Colab ``Binoculars.ipynb`` (cell "PHÂN TÍCH CV"):

    make_model(C=0.3) = SimpleImputer(median) -> StandardScaler
                        -> LogisticRegression(C=0.3, class_weight="balanced")

thí nghiệm "Human vs cả hai". Đặc trưng mặc định:
    * perf_prob_mean (top 1 trong Colab), perf_nll_mean (mean NLL), perf_ppl (perplexity)
    * 6 đặc trưng của mô hình cũ: base_ttr, base_sentence_std, base_polarity,
      base_subjectivity, base_flesch, base_gunning_fog
      (đọc từ file base_<tên CSV> cùng thư mục, tạo bằng build_base_features).
      base_punct (tỉ lệ dấu '-') vẫn có trong CSV nhưng không dùng mặc định.
Mô hình cuối được fit trên toàn bộ dữ liệu.

Mỗi ngôn ngữ có một mô hình riêng (detector tự nhận ngôn ngữ của văn bản để chọn).
Chạy (từ thư mục detect-gpt-be, sau khi đã chạy build_base_features):

    # tiếng Việt: người viết = văn Vũ Trọng Phụng + tin tức người viết
    # (vi_human_news_scores.csv từ colab/toi_uu_tieng_viet.py; thiếu tin tức thì mô hình
    # học "văn chương vs tin tức" và chấm gần hết tin tức người viết là AI)
    python -m detectgptmodel.train_probmean_classifier --lang vi \\
        --human ../data/scores.csv ../data/vi_human_news_scores.csv \\
        --ai ../data/scores_ai.csv ../data/ai_high_pll_scores.csv

    # tiếng Anh
    python -m detectgptmodel.train_probmean_classifier --lang en \\
        --human ../data/en_human_xsum_scores.csv \\
        --ai ../data/en_ai_dolly_scores.csv

Kết quả: models/prob_mean_logreg_<lang>.pkl (pipeline sklearn, nạp bằng joblib).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PERF_FEATURES = ["perf_prob_mean", "perf_nll_mean", "perf_ppl"]
BASE_FEATURES = ["base_ttr", "base_sentence_std", "base_polarity",
                 "base_subjectivity", "base_flesch", "base_gunning_fog"]
DEFAULT_FEATURES = PERF_FEATURES + BASE_FEATURES


def load_csv(path: str, feats: list[str]) -> pd.DataFrame:
    """Đọc CSV đặc trưng; cột base_* lấy từ file base_<tên> cùng thư mục (cùng thứ tự dòng)."""
    df = pd.read_csv(path)
    if any(f.startswith("base_") for f in feats):
        p = Path(path)
        base = pd.read_csv(p.with_name("base_" + p.name)).drop(columns="idx")
        if len(base) != len(df):
            raise ValueError(f"{p.name}: số dòng khác file base_{p.name}")
        df = pd.concat([df.reset_index(drop=True), base], axis=1)
    return df[feats]
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def make_model(C: float = 0.3):
    # giống hệt make_model trong Colab
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["vi", "en"], required=True, help="ngôn ngữ của dữ liệu")
    ap.add_argument("--human", nargs="+", required=True, help="CSV văn bản người viết (nhãn 0)")
    ap.add_argument("--ai", nargs="+", required=True, help="CSV văn bản AI (nhãn 1)")
    ap.add_argument("--features", nargs="+", default=DEFAULT_FEATURES,
                    help="cột đặc trưng (perf_prob_mean, perf_nll_mean, perf_ppl, base_*)")
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--out", type=Path, help="mặc định models/prob_mean_logreg_<lang>.pkl")
    args = ap.parse_args()
    args.out = args.out or MODELS_DIR / f"prob_mean_logreg_{args.lang}.pkl"

    feats = args.features
    parts = [load_csv(f, feats).assign(y_ai=0) for f in args.human]
    parts += [load_csv(f, feats).assign(y_ai=1) for f in args.ai]
    df = pd.concat(parts, ignore_index=True)
    X, y = df[feats].values, df["y_ai"].values
    print(f"Đặc trưng: {feats}")
    print(f"Human: {(y == 0).sum()}  AI: {(y == 1).sum()}")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
    aucs, accs = [], []
    for tr, te in cv.split(X, y):
        m = make_model(args.C).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        accs.append((m.predict(X[te]) == y[te]).mean())
    print(f"CV AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"CV Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    model = make_model(args.C).fit(X, y)
    coef = model[-1].coef_[0]
    print("Hệ số (đặc trưng đã chuẩn hoá):", {f: round(float(c), 4) for f, c in zip(feats, coef)},
          "intercept:", round(float(model[-1].intercept_[0]), 4))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feats, "C": args.C, "lang": args.lang,
                 "data": [Path(f).name for f in args.human + args.ai],
                 "cv_auc": float(np.mean(aucs)), "cv_acc": float(np.mean(accs))}, args.out)
    print(f"Đã lưu: {args.out}")


if __name__ == "__main__":
    main()
