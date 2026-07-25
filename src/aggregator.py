"""
Agrège les extractions structurées (une par article, produites au Jour 1)
en un tableau comparatif exploitable — la base de la détection de gaps.
"""

import json
import pandas as pd
from collections import Counter


def load_extractions(path: str) -> dict:
    """Charge le fichier extractions.json produit par main.py (Jour 1)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_comparison_table(extractions: dict) -> pd.DataFrame:
    """
    Transforme le dict {nom_fichier: extraction} en DataFrame pandas,
    une ligne par article, prête à afficher ou exporter.
    Les articles en erreur (clé "error") sont exclus.
    """
    rows = []
    for filename, data in extractions.items():
        if "error" in data:
            continue
        rows.append({
            "fichier": filename,
            "titre": data.get("title", ""),
            "méthodes": ", ".join(data.get("methods", [])),
            "datasets": ", ".join(data.get("datasets", [])),
            "métriques": ", ".join(data.get("metrics", [])),
            "limites": ", ".join(data.get("limitations", [])),
            "pistes futures": ", ".join(data.get("future_work", [])),
        })
    return pd.DataFrame(rows)


def compute_frequency_stats(extractions: dict) -> dict:
    """
    Calcule la fréquence d'apparition de chaque méthode/dataset/métrique
    à travers tous les articles. C'est cette statistique qui permet de
    repérer "ce que tout le monde fait" — la base pour détecter les gaps
    (ce que presque personne ne fait, en creux).
    """
    valid = [d for d in extractions.values() if "error" not in d]

    methods = Counter()
    datasets = Counter()
    metrics = Counter()

    for d in valid:
        methods.update(d.get("methods", []))
        datasets.update(d.get("datasets", []))
        metrics.update(d.get("metrics", []))

    return {
        "n_papers": len(valid),
        "methods": methods.most_common(),
        "datasets": datasets.most_common(),
        "metrics": metrics.most_common(),
    }


def print_frequency_stats(stats: dict):
    """Affichage lisible des stats de fréquence dans le terminal."""
    print(f"\n📊 Statistiques sur {stats['n_papers']} article(s)\n")

    for label, key in [("Méthodes", "methods"), ("Datasets", "datasets"), ("Métriques", "metrics")]:
        print(f"-- {label} --")
        if not stats[key]:
            print("   (aucune donnée)")
        for name, count in stats[key]:
            pct = 100 * count / stats["n_papers"]
            print(f"   {name:<40} {count}/{stats['n_papers']} articles ({pct:.0f}%)")
        print()


if __name__ == "__main__":
    extractions = load_extractions("../outputs/extractions.json")
    df = build_comparison_table(extractions)
    print(df.to_string(index=False))

    stats = compute_frequency_stats(extractions)
    print_frequency_stats(stats)
