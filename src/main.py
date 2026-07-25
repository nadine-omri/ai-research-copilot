"""
Pipeline Jour 1 : PDFs -> texte -> extraction structurée -> JSON.

Usage:
    python main.py
    (lit tous les PDFs dans ../papers/, écrit le résultat dans ../outputs/extractions.json)
"""

import json
from pathlib import Path

from pdf_extractor import load_papers_from_folder
from llm_extractor import extract_all_papers

PAPERS_DIR = "../papers"
OUTPUT_FILE = "../outputs/extractions.json"


def main():
    print("=" * 60)
    print("ÉTAPE 1/2 : Extraction du texte des PDFs")
    print("=" * 60)
    papers = load_papers_from_folder(PAPERS_DIR)

    if not papers:
        print(f"\n👉 Place 3-4 PDFs d'articles dans le dossier {PAPERS_DIR}/ puis relance.")
        return

    print(f"\n{len(papers)} article(s) chargé(s).\n")

    print("=" * 60)
    print("ÉTAPE 2/2 : Extraction structurée via LLM (Gemini)")
    print("=" * 60)
    results = extract_all_papers(papers)

    Path("../outputs").mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Résultats sauvegardés dans {OUTPUT_FILE}")

    # Petit résumé lisible dans le terminal
    print("\n" + "=" * 60)
    print("RÉSUMÉ")
    print("=" * 60)
    for filename, extraction in results.items():
        print(f"\n📄 {filename}")
        if "error" in extraction:
            print(f"   ❌ {extraction['error']}")
            continue
        print(f"   Titre      : {extraction.get('title')}")
        print(f"   Méthodes   : {extraction.get('methods')}")
        print(f"   Datasets   : {extraction.get('datasets')}")
        print(f"   Métriques  : {extraction.get('metrics')}")
        print(f"   Limites    : {extraction.get('limitations')}")


if __name__ == "__main__":
    main()
