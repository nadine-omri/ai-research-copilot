"""
Pipeline Jour 2 : extractions.json -> tableau comparatif -> détection des gaps.

Prérequis : avoir déjà lancé main.py (Jour 1) pour générer ../outputs/extractions.json

Usage:
    python analyze.py
"""

import json
from pathlib import Path

from aggregator import load_extractions, build_comparison_table, compute_frequency_stats, print_frequency_stats
from gap_analyzer import analyze_gaps, print_gap_analysis

EXTRACTIONS_FILE = "../outputs/extractions.json"
COMPARISON_TABLE_FILE = "../outputs/comparison_table.csv"
GAP_ANALYSIS_FILE = "../outputs/gap_analysis.json"


def main():
    print("=" * 60)
    print("ÉTAPE 1/2 : Agrégation en tableau comparatif")
    print("=" * 60)

    extractions = load_extractions(EXTRACTIONS_FILE)

    n_errors = sum(1 for d in extractions.values() if "error" in d)
    n_valid = len(extractions) - n_errors
    if n_valid < 2:
        print(f"⚠️  Seulement {n_valid} extraction(s) valide(s) — il en faut au moins "
              f"2-3 pour une analyse de gaps utile. Vérifie outputs/extractions.json.")
        return

    df = build_comparison_table(extractions)
    print(df.to_string(index=False))
    df.to_csv(COMPARISON_TABLE_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✅ Tableau comparatif sauvegardé dans {COMPARISON_TABLE_FILE}")

    stats = compute_frequency_stats(extractions)
    print_frequency_stats(stats)

    print("=" * 60)
    print("ÉTAPE 2/2 : Détection des research gaps (LLM)")
    print("=" * 60)

    analysis = analyze_gaps(extractions, stats)
    print_gap_analysis(analysis)

    Path("../outputs").mkdir(exist_ok=True)
    with open(GAP_ANALYSIS_FILE, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Analyse des gaps sauvegardée dans {GAP_ANALYSIS_FILE}")


if __name__ == "__main__":
    main()
