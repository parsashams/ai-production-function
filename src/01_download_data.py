#!/usr/bin/env python3
"""
01_download_data.py — Download Epoch AI data and construct the analysis dataset.

Downloads:
  - Epoch AI all_ai_models.csv (3,500+ models with compute, params, etc.)

Constructs:
  - data/analysis_dataset.csv (filtered to language models with compute + benchmarks)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Allow running from repo root or src/
sys.path.insert(0, str(Path(__file__).parent))
from utils import DATA_DIR, ensure_dirs


EPOCH_CSV_URL = "https://epoch.ai/data/all_ai_models.csv"


def _build_fallback_dataset() -> pd.DataFrame:
    """Curated dataset of language models with known compute, used when download fails."""
    records = [
        ("GPT-2", "2019-02-14", 1.5e9, 1.5e20, 1e10, "OpenAI", ""),
        ("GPT-3", "2020-06-11", 175e9, 3.1e23, 300e9, "OpenAI", ""),
        ("GPT-J-6B", "2021-06-09", 6e9, 2e22, 402e9, "EleutherAI", ""),
        ("GPT-NeoX-20B", "2022-04-14", 20e9, 1.1e23, 472e9, "EleutherAI", ""),
        ("Gopher", "2021-12-08", 280e9, 5.76e23, 300e9, "DeepMind", ""),
        ("Chinchilla", "2022-03-29", 70e9, 5.76e23, 1.4e12, "DeepMind", ""),
        ("PaLM", "2022-04-05", 540e9, 2.53e24, 780e9, "Google", ""),
        ("BLOOM", "2022-07-06", 176e9, 1.1e24, 366e9, "BigScience", ""),
        ("LLaMA-7B", "2023-02-27", 7e9, 1.8e22, 1e12, "Meta", ""),
        ("LLaMA-13B", "2023-02-27", 13e9, 3.2e22, 1e12, "Meta", ""),
        ("LLaMA-33B", "2023-02-27", 33e9, 7.7e22, 1.4e12, "Meta", ""),
        ("LLaMA-65B", "2023-02-27", 65e9, 1.4e23, 1.4e12, "Meta", ""),
        ("Falcon-40B", "2023-06-05", 40e9, 2.8e23, 1e12, "TII", ""),
        ("Falcon-180B", "2023-09-06", 180e9, 7e23, 3.5e12, "TII", ""),
        ("LLaMA 2 7B", "2023-07-18", 7e9, 5.1e22, 2e12, "Meta", ""),
        ("LLaMA 2 70B", "2023-07-18", 70e9, 5.3e23, 2e12, "Meta", ""),
        ("Mistral 7B", "2023-09-27", 7e9, 1e22, None, "Mistral", ""),
        ("Yi-34B", "2023-11-02", 34e9, 1.5e23, 3e12, "01.AI", ""),
        ("Mixtral 8x7B", "2024-01-08", 46.7e9, 7e22, None, "Mistral", "MoE"),
        ("Qwen-72B", "2023-11-30", 72e9, 4e23, 3e12, "Alibaba", ""),
        ("Llama 3 8B", "2024-04-18", 8e9, 7.8e22, 15e12, "Meta", ""),
        ("Llama 3 70B", "2024-04-18", 70e9, 6.4e23, 15e12, "Meta", ""),
        ("Gemma 2 9B", "2024-06-27", 9e9, 6.8e22, 8e12, "Google", ""),
        ("Gemma 2 27B", "2024-06-27", 27e9, 2e23, 13e12, "Google", ""),
        ("DeepSeek-V2", "2024-06-17", 236e9, 8.1e23, 8.1e12, "DeepSeek", "MoE"),
        ("Phi-3-mini-4k-instruct", "2024-04-23", 3.8e9, 3.5e22, 4.9e12, "Microsoft", ""),
        ("OLMo-2 7B", "2024-11-25", 7e9, 5e22, 4e12, "AI2", ""),
        ("Llama 3.1 70B", "2024-07-23", 70e9, 6.4e23, 15e12, "Meta", ""),
        ("Llama 3.1 405B", "2024-07-23", 405e9, 3.9e24, 15e12, "Meta", ""),
        ("Qwen2.5-7B-Instruct", "2024-09-19", 7e9, 5.5e22, 18e12, "Alibaba", ""),
        ("Qwen2.5-32B-Instruct", "2024-09-19", 32e9, 2.5e23, 18e12, "Alibaba", ""),
        ("Qwen2.5-72B-Instruct", "2024-09-19", 72e9, 1.1e24, 18e12, "Alibaba", ""),
        ("DeepSeek-V3", "2024-12-25", 671e9, 2.79e24, 14.8e12, "DeepSeek", "MoE"),
    ]

    return pd.DataFrame(records, columns=[
        "Model", "Publication date", "Parameters",
        "Training compute (FLOP)", "Training dataset size (total)",
        "Organization", "Parameters notes",
    ]).assign(Domain="Language", Confidence="Likely")


def download_epoch_data() -> pd.DataFrame:
    """Download the full Epoch AI models database."""
    raw_path = DATA_DIR / "all_ai_models_raw.csv"

    if raw_path.exists():
        print(f"  Using cached {raw_path}")
        return pd.read_csv(raw_path, low_memory=False)

    print(f"  Downloading from {EPOCH_CSV_URL} ...")
    try:
        resp = requests.get(EPOCH_CSV_URL, timeout=120)
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)
        print(f"  Saved {len(resp.content) / 1e6:.1f} MB → {raw_path}")
        return pd.read_csv(raw_path, low_memory=False)
    except Exception as e:
        print(f"  ⚠ Download failed: {e}")
        print("  Falling back to curated dataset...")
        return _build_fallback_dataset()


def clean_epoch_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filter and clean the Epoch AI dataset for our analysis."""
    print(f"  Raw dataset: {len(df)} models")

    # Standardize column names
    df.columns = df.columns.str.strip()

    # Filter to language domain
    lang_mask = df["Domain"].str.contains("Language", case=False, na=False)
    df = df[lang_mask].copy()
    print(f"  After Language filter: {len(df)}")

    # Require training compute
    df = df.dropna(subset=["Training compute (FLOP)"])
    df["training_compute_flop"] = pd.to_numeric(
        df["Training compute (FLOP)"], errors="coerce"
    )
    df = df.dropna(subset=["training_compute_flop"])
    df = df[df["training_compute_flop"] > 0]
    print(f"  With compute estimates: {len(df)}")

    # Filter confidence level (exclude speculative)
    if "Confidence" in df.columns:
        confident_mask = df["Confidence"].isin(["Confident", "Likely"])
        df_filtered = df[confident_mask]
        if len(df_filtered) > 20:
            df = df_filtered
            print(f"  Confident/Likely only: {len(df)}")

    # Parse date
    df["date"] = pd.to_datetime(df["Publication date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # Extract parameters
    df["parameters"] = pd.to_numeric(df["Parameters"], errors="coerce")

    # Extract dataset size
    size_col = "Training dataset size (total)"
    if size_col in df.columns:
        df["dataset_tokens"] = pd.to_numeric(df[size_col], errors="coerce")
    else:
        df["dataset_tokens"] = np.nan

    # Extract organization
    df["organization"] = df["Organization"].fillna("Unknown")

    # Determine architecture type
    approach_col = df.get("Approach", pd.Series(dtype=str))
    df["is_moe"] = (
        df["Parameters notes"].str.contains("MoE|mixture", case=False, na=False)
        | df["Model"].str.contains("Mixtral|MoE", case=False, na=False)
    )
    df["architecture"] = np.where(df["is_moe"], "MoE", "Transformer")

    # Select and rename columns
    result = df[
        [
            "Model",
            "date",
            "training_compute_flop",
            "parameters",
            "dataset_tokens",
            "organization",
            "architecture",
        ]
    ].rename(columns={"Model": "model"})

    result = result.sort_values("date").reset_index(drop=True)
    print(f"  Final cleaned dataset: {len(result)} language models with compute")
    return result


def add_benchmark_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add MMLU scores from known public results.

    In a full pipeline you'd download Epoch's benchmark ZIP and join.
    For now we use a curated lookup of published MMLU scores for models
    present in the Epoch database.
    """
    # Published MMLU scores (5-shot) from papers and leaderboards
    mmlu_lookup = {
        # GPT family
        "GPT-2": 32.0,
        "GPT-3": 43.0,
        "GPT-3 175B (davinci)": 43.0,
        "InstructGPT 175B": 52.0,
        "GPT-NeoX-20B": 26.0,
        # GPT-4 family (GPT-4 technical report, 5-shot)
        "GPT-4": 86.4,
        "GPT-4 (Mar 2023)": 86.4,
        "GPT-4 (Jun 2023)": 86.4,
        # LLaMA-1 family (original Llama paper, 5-shot)
        "LLaMA-7B": 35.1,
        "LLaMA-13B": 46.9,
        "LLaMA-33B": 57.8,
        "LLaMA-65B": 63.4,
        # Llama 2 family — both name variants in Epoch DB (Meta Llama 2 paper, 5-shot)
        "LLaMA 2 7B": 45.3,
        "LLaMA 2 13B": 54.8,
        "LLaMA 2 70B": 69.8,
        "Llama 2-7B": 45.3,
        "Llama 2-13B": 54.8,
        "Llama 2-70B": 69.8,
        "Llama 2-34B": 48.8,
        # Llama 3 family (Meta Llama 3 Herd paper, 5-shot)
        "Llama 3 8B": 66.6,
        "Llama 3 70B": 82.0,
        "Llama 3-8B": 66.6,
        "Llama 3-70B": 82.0,
        # Llama 3.1 family (Meta Llama 3.1 paper, 5-shot)
        "Llama 3.1 8B": 69.4,
        "Llama 3.1 70B": 83.6,
        "Llama 3.1 405B": 88.6,
        "Llama 3.1-8B": 69.4,
        "Llama 3.1-70B": 83.6,
        "Llama 3.1-405B": 88.6,
        # Llama 3.2 family (Meta Llama 3.2 blog, 5-shot)
        "Llama 3.2 1B": 49.3,
        "Llama 3.2 3B": 63.4,
        "Llama 3.2 11B": 73.0,
        # Llama 3.3 (Meta blog, 5-shot)
        "Llama 3.3 70B": 86.0,
        # Llama Nemotron (NVIDIA paper)
        "Llama-3.1-Nemotron-70B-Instruct": 87.2,
        # Chinchilla / Gopher
        "Chinchilla": 67.5,
        "Gopher": 60.0,
        "Gopher (280B)": 60.0,
        # PaLM family
        "PaLM": 69.3,
        "PaLM (540B)": 69.3,
        "PaLM 2-L": 86.4,
        "PaLM 2": 86.4,
        "Flan-PaLM 540B": 73.5,
        # Mistral family
        "Mistral 7B": 62.5,
        "Mistral Large": 81.2,
        "Mistral Large 2": 84.0,
        "Mistral Small 3": 81.0,
        "Mixtral-8x7B-Instruct-v0.1": 70.6,
        "Mixtral 8x7B": 70.6,
        # Qwen1 family (Qwen paper, 5-shot)
        "Qwen-7B": 58.2,
        "Qwen-14B": 66.3,
        "Qwen-72B": 77.4,
        # Qwen1.5 family (Qwen1.5 blog, 5-shot)
        "Qwen1.5-7B": 61.0,
        "Qwen1.5-14B": 67.6,
        "Qwen1.5-72B": 77.8,
        # Qwen2 family (Qwen2 tech report, 5-shot)
        "Qwen2-7B": 70.5,
        "Qwen2-72B": 84.2,
        "Qwen2-57B-A14B": 76.5,
        # Qwen2.5 family (Qwen2.5 tech report, 5-shot)
        "Qwen2.5-72B-Instruct": 85.3,
        "Qwen2.5-32B-Instruct": 83.0,
        "Qwen2.5-7B-Instruct": 74.2,
        "Qwen2.5 Instruct (72B)": 85.3,
        "Qwen2.5 Instruct (32B)": 83.0,
        "Qwen2.5 Instruct (7B)": 74.2,
        "Qwen2.5-14B": 79.9,
        "Qwen2.5-3B": 65.6,
        "Qwen2.5-1.5B": 55.5,
        # DeepSeek family
        "DeepSeek-V2": 78.5,
        "DeepSeek-V2 (MoE-236B)": 78.5,
        "DeepSeek-V3": 87.1,
        "DeepSeek-R1": 90.8,
        "DeepSeek LLM 67B": 71.1,
        "DeepSeek LLM 7B": 49.5,
        # Gemma 1 family (Google Gemma paper, 5-shot)
        "Gemma 7B": 64.3,
        "Gemma 2B": 42.3,
        # Gemma 2 family
        "Gemma 2 9B": 71.3,
        "Gemma 2 27B": 75.2,
        # Yi family
        "Yi-34B": 76.3,
        "Yi-6B": 63.2,
        "Yi 6B": 63.2,
        "Yi-1.5-9B": 71.5,
        "Yi-1.5-34B": 76.8,
        # Falcon family
        "Falcon-7B": 25.8,
        "Falcon-40B": 55.4,
        "Falcon-180B": 70.4,
        "Falcon 2 11B": 60.0,
        # MPT
        "MPT-7B": 26.8,
        "MPT-30B": 46.9,
        # Phi family (Microsoft Phi-3/4 tech reports, 5-shot)
        "Phi-2": 56.7,
        "Phi-3-mini-4k-instruct": 69.0,
        "phi-3-mini 3.8B": 69.0,
        "phi-3.5-mini": 69.0,
        "phi-3-small 7.4B": 75.7,
        "phi-3-medium 14B": 78.0,
        "Phi-3.5-MoE": 78.9,
        "Phi-4": 84.8,
        # OLMo family
        "OLMo 7B": 28.3,
        "OLMo-7B": 28.3,
        "OLMo-2 7B": 63.7,
        "OLMo-2 13B": 67.5,
        # BLOOM
        "BLOOM": 25.0,
        "BLOOM-176B": 25.0,
        # OPT family (Meta OPT paper, 5-shot)
        "OPT-175B": 26.7,
        "OPT-66B": 24.9,
        "OPT-30B": 23.6,
        # Pythia
        "Pythia-12B": 25.1,
        # GPT-J
        "GPT-J-6B": 25.4,
        # NVIDIA Nemotron
        "Nemotron-4 340B": 78.7,
        # Inflection (Inflection blog, 5-shot)
        "Inflection-2": 76.2,
        "Inflection-2.5": 79.9,
        # Databricks (DBRX blog, 5-shot)
        "DBRX": 73.7,
        # Grok (xAI blog)
        "Grok-1": 73.0,
        "Grok-2": 87.5,
        # Chinese models
        "GLM-130B": 44.8,
        "Baichuan2-13B": 59.5,
        "DeepSeek LLM 67B Chat": 71.1,
        "InternLM2-20B": 67.6,
        # Code Llama (Meta paper)
        "Code Llama-34B": 56.7,
        "Code Llama-70B": 67.8,
    }

    # Fuzzy match model names
    def find_mmlu(model_name):
        # Exact match
        if model_name in mmlu_lookup:
            return mmlu_lookup[model_name]
        # Case-insensitive
        for key, val in mmlu_lookup.items():
            if key.lower() == model_name.lower():
                return val
        # Partial match
        for key, val in mmlu_lookup.items():
            if key.lower() in model_name.lower() or model_name.lower() in key.lower():
                return val
        return np.nan

    df["mmlu"] = df["model"].apply(find_mmlu)
    matched = df["mmlu"].notna().sum()
    print(f"  Matched MMLU scores: {matched} / {len(df)} models")
    return df


def main():
    ensure_dirs()
    print("\n=== Step 1: Download Epoch AI data ===")
    raw = download_epoch_data()

    print("\n=== Step 2: Clean and filter ===")
    cleaned = clean_epoch_data(raw)

    print("\n=== Step 3: Add benchmark scores ===")
    with_benchmarks = add_benchmark_scores(cleaned)

    # Save full cleaned dataset (all models with compute)
    full_path = DATA_DIR / "epoch_language_models.csv"
    cleaned.to_csv(full_path, index=False)
    print(f"\n  Full dataset saved: {full_path} ({len(cleaned)} models)")

    # Save analysis dataset (models with compute AND benchmarks)
    analysis = with_benchmarks.dropna(subset=["mmlu"]).copy()
    analysis_path = DATA_DIR / "analysis_dataset.csv"
    analysis.to_csv(analysis_path, index=False)
    print(f"  Analysis dataset saved: {analysis_path} ({len(analysis)} models)")

    # Summary
    print(f"\n=== Summary ===")
    print(f"  Total language models with compute: {len(cleaned)}")
    print(f"  Models with compute + MMLU: {len(analysis)}")
    print(f"  Date range: {analysis['date'].min():%Y-%m} to {analysis['date'].max():%Y-%m}")
    print(f"  Compute range: {analysis['training_compute_flop'].min():.1e} to {analysis['training_compute_flop'].max():.1e}")
    print(f"  Organizations: {analysis['organization'].nunique()}")
    print(
        f"\n  To expand coverage, add more MMLU scores to the lookup in"
        f"\n  src/01_download_data.py → add_benchmark_scores()"
    )


if __name__ == "__main__":
    main()
