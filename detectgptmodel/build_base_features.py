"""Tính đặc trưng cũ (base_*) cho dữ liệu huấn luyện của prob_mean (tiếng Việt và tiếng Anh).

Các file *scores*.csv chỉ chứa đặc trưng, không chứa văn bản, nên script này dựng
lại văn bản theo đúng các bước trong Colab (cùng seed, cùng cách cắt theo token
của Qwen) và kiểm tra khớp từng dòng với CSV trước khi tính đặc trưng.

Tiếng Việt (Binoculars.ipynb), kiểm tra qua ``n_tokens`` và ``ttr``:
    human   : trieunh/Vietnamese_literature_VuTrongPhung (collections_chunked)
    ai      : trieunh/vietnamese.human.ai.news.sets (train), cắt theo độ dài người viết
    ai_high : "high prelexity.csv" (cột chunk)

Tiếng Anh (colab/toi_uu_tieng_anh_1cell.py), kiểm tra qua ``n_tokens``:
    human   : xsum_small.parquet (>= 100 từ, sample 600, seed 42)
    ai      : dolly_response.parquet (Is AI, >= 100 từ, sample 600, seed 42)
    Văn bản được cắt còn 600 token Qwen như lúc tính perf_* rồi mới tính base_*.

Chạy (từ detect-gpt-be, không cần GPU; tiếng Việt cần mạng để tải 2 dataset HF):

    python -m detectgptmodel.build_base_features --data ../data --lang vi --high "../high prelexity.csv"
    python -m detectgptmodel.build_base_features --data ../data --lang en --en-src <thư mục chứa 2 parquet>

Tiếng Việt, người viết thể loại tin tức (colab/toi_uu_tieng_viet.py, CSV đã có cột content):

    python -m detectgptmodel.build_base_features --data ../data --content vi_human_news_scores.csv

Kết quả trong --data:
    vi: base_scores.csv, base_scores_ai.csv, base_ai_high_pll_scores.csv
    en: base_en_human_xsum_scores.csv, base_en_ai_dolly_scores.csv
    --content X.csv: base_X.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import truncnorm
from transformers import AutoTokenizer

from .text_features import base_features

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
HUMAN_DS = "hf://datasets/trieunh/Vietnamese_literature_VuTrongPhung/collections_chunked.parquet"
AI_DS = "hf://datasets/trieunh/vietnamese.human.ai.news.sets/train.parquet"
SEED = 42


def rebuild_texts(tok, high_csv: str) -> dict[str, list[str]]:
    def n_tok(t):
        return len(tok(t, add_special_tokens=False).input_ids)

    def truncate_text(text, k):
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc.input_ids) <= k:
            return text
        return text[: enc.offset_mapping[k - 1][1]]

    human = pd.read_parquet(HUMAN_DS)
    human["n_tokens"] = [n_tok(t) for t in human["content"]]

    ai = pd.read_parquet(AI_DS).rename(columns={"sail-Sailor2-8B-Chat-generated_text": "content"})[["content"]]
    # Bước 1 (cell 5): độ dài theo phân phối chuẩn bị chặn
    mean, std = human["n_tokens"].mean(), human["n_tokens"].std()
    lo, hi = human["n_tokens"].min(), human["n_tokens"].max()
    n = 2000
    tl = truncnorm.rvs((lo - mean) / std, (hi - mean) / std, loc=mean, scale=std,
                       size=n, random_state=SEED).round().astype(int)
    ai = ai[:n].copy()
    ai["content"] = [truncate_text(t, k) for t, k in zip(ai["content"].astype(str), tl)]
    # Bước 2 (cell 7): gán độ dài lấy từ phân bố người viết, bỏ văn bản quá ngắn
    rng = np.random.default_rng(SEED)
    full = ai["content"].astype(str).apply(n_tok).to_numpy()
    tl = rng.choice(human["n_tokens"].to_numpy(), size=len(ai), replace=True)
    ai["content"] = [truncate_text(t, k) for t, k in zip(ai["content"].astype(str), tl)]
    ai = ai[full >= tl].reset_index(drop=True)

    return {
        "scores.csv": list(human["content"]),
        "scores_ai.csv": list(ai["content"]),
        "ai_high_pll_scores.csv": list(pd.read_csv(high_csv)["chunk"]),
    }


EN_N = 600            # số mẫu mỗi bên (giống colab)
EN_MAX_TOKENS = 600   # perf_* tiếng Anh được tính trên 600 token Qwen đầu tiên


def rebuild_texts_en(tok, src: Path) -> dict[str, list[str]]:
    def nwords(s):
        return s.str.split().str.len()

    def head_tokens(text):
        enc = tok(text, truncation=True, max_length=EN_MAX_TOKENS, return_offsets_mapping=True)
        return text[: enc.offset_mapping[-1][1]]

    xsum = pd.read_parquet(src / "xsum_small.parquet")
    xsum = xsum[nwords(xsum["text"]) >= 100].sample(min(EN_N, len(xsum)), random_state=SEED)
    dolly = pd.read_parquet(src / "dolly_response.parquet")
    dolly = dolly[dolly["Is AI"] & (nwords(dolly["text"]) >= 100)].sample(EN_N, random_state=SEED)
    return {
        "en_human_xsum_scores.csv": [head_tokens(t) for t in xsum["text"]],
        "en_ai_dolly_scores.csv": [head_tokens(t) for t in dolly["text"]],
    }


def verify(tok, texts: list[str], ref: pd.DataFrame, name: str) -> None:
    """So n_tokens (và ttr nếu CSV có) theo token Qwen với CSV gốc."""
    assert len(texts) == len(ref), f"{name}: {len(texts)} văn bản nhưng CSV có {len(ref)} dòng"
    has_ttr = "ttr" in ref.columns
    for i, t in enumerate(texts):
        ids = tok(t, truncation=True, max_length=4096).input_ids
        if len(ids) != ref["n_tokens"][i] or (has_ttr and abs(len(set(ids)) / len(ids) - ref["ttr"][i]) > 1e-9):
            raise ValueError(f"{name}: dòng {i} không khớp CSV gốc")
    print(f"{name}: {len(texts)} dòng khớp CSV gốc")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="thư mục chứa *scores*.csv")
    ap.add_argument("--lang", choices=["vi", "en", "all"],
                    help="dựng lại văn bản cho bộ dữ liệu cũ (mặc định all nếu không có --content)")
    ap.add_argument("--high", help='đường dẫn "high prelexity.csv" (tiếng Việt)')
    ap.add_argument("--en-src", type=Path, help="thư mục chứa xsum_small.parquet và dolly_response.parquet")
    ap.add_argument("--content", nargs="+", default=[],
                    help="tên CSV trong --data đã có cột content (vd vi_human_news_scores.csv từ "
                         "colab/toi_uu_tieng_viet.py): tính base_* thẳng từ cột đó")
    args = ap.parse_args()
    if args.lang is None and not args.content:
        args.lang = "all"
    if args.lang in ("vi", "all") and not args.high:
        ap.error("--lang vi cần --high")
    if args.lang in ("en", "all") and not args.en_src:
        ap.error("--lang en cần --en-src")

    tok = AutoTokenizer.from_pretrained(QWEN)
    sets: dict[str, list[str]] = {name: list(pd.read_csv(args.data / name)["content"].astype(str))
                                  for name in args.content}
    if args.lang in ("vi", "all"):
        sets.update(rebuild_texts(tok, args.high))
    if args.lang in ("en", "all"):
        sets.update(rebuild_texts_en(tok, args.en_src))
    for name, texts in sets.items():
        verify(tok, texts, pd.read_csv(args.data / name), name)
        feats = pd.DataFrame([base_features(t) for t in texts]).add_prefix("base_")
        feats.insert(0, "idx", range(len(texts)))
        out = args.data / f"base_{name}"
        feats.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  -> {out}")


if __name__ == "__main__":
    main()
