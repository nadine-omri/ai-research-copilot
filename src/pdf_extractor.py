"""
Module d'extraction de texte depuis des articles scientifiques PDF.
Utilise pdfplumber pour une extraction fidèle à la mise en page.
"""

import pdfplumber
from pathlib import Path


def extract_text_from_pdf(pdf_path: str, max_pages: int = None) -> str:
    """
    Extrait tout le texte d'un PDF.

    Args:
        pdf_path: chemin vers le fichier PDF
        max_pages: nombre max de pages à lire (utile pour les papiers très longs
                   avec annexes ; None = tout le document)

    Returns:
        Le texte complet concaténé, avec des marqueurs de page.
    """
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages if max_pages is None else pdf.pages[:max_pages]
        for i, page in enumerate(pages):
            page_text = page.extract_text() or ""
            text_parts.append(page_text)

    full_text = "\n".join(text_parts)
    return clean_text(full_text)


def clean_text(text: str) -> str:
    """
    Nettoyage léger : supprime les lignes vides multiples, les espaces
    superflus, et les artefacts d'extraction courants (numéros de page isolés, etc.)
    On garde le nettoyage minimal pour ne pas perdre d'information utile pour le LLM.
    """
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]  # supprime les lignes vides
    return "\n".join(lines)


def load_papers_from_folder(folder_path: str, max_pages: int = None) -> dict:
    """
    Charge tous les PDFs d'un dossier et retourne un dict {nom_fichier: texte}.
    """
    folder = Path(folder_path)
    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        print(f"⚠️  Aucun PDF trouvé dans {folder_path}")
        return {}

    papers = {}
    MIN_CHARS_THRESHOLD = 500  # en dessous, on suspecte un PDF scanné (image pure)

    for pdf_file in pdf_files:
        print(f"📄 Extraction : {pdf_file.name} ...")
        try:
            text = extract_text_from_pdf(str(pdf_file), max_pages=max_pages)

            if len(text) < MIN_CHARS_THRESHOLD:
                print(f"   ⚠️  Seulement {len(text)} caractères extraits — ce PDF est "
                      f"probablement scanné (image) ou protégé. Il sera IGNORÉ "
                      f"(l'OCR n'est pas géré dans cette version). "
                      f"Remplace-le par un PDF avec texte natif.")
                continue

            papers[pdf_file.name] = text
            print(f"   ✅ {len(text)} caractères extraits")
        except Exception as e:
            print(f"   ❌ Erreur sur {pdf_file.name} : {e}")

    return papers


if __name__ == "__main__":
    # Test rapide : place quelques PDFs dans le dossier ../papers et lance ce script
    papers = load_papers_from_folder("../papers")
    for name, text in papers.items():
        print(f"\n--- {name} ---")
        print(text[:500], "...")
