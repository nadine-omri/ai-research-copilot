"""
Extraction structurée des informations clés d'un article scientifique
en utilisant un LLM (Gemini 2.5 Flash, gratuit via Google AI Studio).

Pourquoi Gemini 3.5 Flash pour le Jour 1 ?
- Contexte 1M tokens -> on peut envoyer un article entier sans le découper
- Gratuit sur le free tier de Google AI Studio (voir README pour obtenir une clé API)
- Support natif du "structured output" (schéma JSON garanti)

⚠️ Google fait évoluer régulièrement les noms de modèles disponibles gratuitement
(ex: gemini-2.5-flash n'est plus accessible aux nouveaux comptes depuis avril 2026).
Si tu obtiens une erreur 404 "model not found", vérifie le modèle recommandé sur
https://ai.google.dev/gemini-api/docs/models et mets à jour MODEL_NAME ci-dessous.
"""

import os
import json
import time
from google import genai
from google.genai import types

try:
    from dotenv import load_dotenv
    load_dotenv()  # charge automatiquement le fichier .env s'il existe
except ImportError:
    pass  # python-dotenv non installé : on suppose que la variable est déjà définie

from schema import PaperExtraction

MODEL_NAME = "gemini-3.5-flash"

# Liste de secours : si le modèle principal est surchargé (503), on bascule
# automatiquement sur le suivant. Les modèles "lite" sont généralement moins
# demandés donc moins souvent surchargés.
FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-flash-latest"]

# Limite de sécurité : on ne prend que le début de l'article si trop long
# (intro + méthodes + résultats + discussion suffisent pour notre extraction ;
#  on tronque plutôt les annexes / bibliographies en fin de document)
MAX_CHARS = 100_000

EXTRACTION_PROMPT_TEMPLATE = """Tu es un assistant de recherche scientifique expert.
Voici le texte extrait d'un article scientifique (PDF converti en texte brut,
la mise en page peut être imparfaite).

Ta tâche : extraire STRICTEMENT les informations suivantes, sans inventer.
Si une information n'est pas présente dans le texte, retourne une liste vide
plutôt que de deviner.

Règles importantes :
- "methods" : uniquement les méthodes/modèles réellement utilisés par les auteurs
  dans CETTE étude (pas les méthodes juste citées dans le related work).
- "limitations" : uniquement ce que les auteurs admettent eux-mêmes comme limite.
- Normalise les noms (ex: "convolutional neural network" et "CNN" -> "CNN").
- Reste concis : des mots-clés ou courtes expressions, pas de phrases longues
  (sauf pour "key_results").

--- TEXTE DE L'ARTICLE ---
{paper_text}
--- FIN DU TEXTE ---
"""


def call_gemini_structured(client: genai.Client, prompt: str, response_schema,
                            temperature: float = 0.1, retries_per_model: int = 2) -> dict:
    """
    Fonction générique et robuste d'appel à Gemini avec sortie structurée.
    Essaie chaque modèle de FALLBACK_MODELS successivement ; pour chaque modèle,
    retente `retries_per_model` fois en cas d'erreur (503 surcharge notamment)
    avant de passer au modèle suivant. Réutilisée par l'extraction (Jour 1) et
    l'analyse de gaps (Jour 2).

    Returns:
        dict conforme au response_schema, ou dict avec clé "error" si tous les
        modèles ont échoué.
    """
    last_error = None

    for model_name in FALLBACK_MODELS:
        for attempt in range(1, retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                )
                return json.loads(response.text)

            except Exception as e:
                last_error = e
                is_overload = "503" in str(e) or "UNAVAILABLE" in str(e)
                print(f"   ⚠️  {model_name} — tentative {attempt}/{retries_per_model} échouée : {e}")

                if attempt < retries_per_model:
                    wait = 5 if is_overload else 2
                    time.sleep(wait)
                elif is_overload:
                    print(f"   ↪️  {model_name} semble surchargé, on passe au modèle suivant...")
                else:
                    break  # erreur non liée à la charge (ex: clé invalide) -> inutile d'insister sur ce modèle

    return {"error": str(last_error)}


def list_available_models():
    """
    Utilitaire de debug : liste les modèles actuellement accessibles avec ta clé API.
    À lancer si tu obtiens une erreur 404 "model not found" — Google renomme/déprécie
    régulièrement ses modèles gratuits.
    Usage: python -c "from llm_extractor import list_available_models; list_available_models()"
    """
    client = get_client()
    for model in client.models.list():
        print(model.name)


def get_client() -> genai.Client:
    """
    Crée le client Gemini. Nécessite la variable d'environnement GEMINI_API_KEY.
    Clé gratuite disponible sur https://aistudio.google.com/apikey
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY non définie. "
            "Crée une clé gratuite sur https://aistudio.google.com/apikey "
            "puis: export GEMINI_API_KEY='ta_cle'"
        )
    return genai.Client(api_key=api_key)


def extract_paper_info(paper_text: str, client: genai.Client = None) -> dict:
    """
    Envoie le texte d'un article au LLM et récupère une extraction structurée
    conforme au schéma PaperExtraction.

    Returns:
        dict conforme au schéma PaperExtraction, ou dict avec clé "error" en cas d'échec.
    """
    if client is None:
        client = get_client()

    truncated_text = paper_text[:MAX_CHARS]
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(paper_text=truncated_text)

    return call_gemini_structured(client, prompt, PaperExtraction, temperature=0.1)


def extract_all_papers(papers: dict, delay_between_calls: float = 1.0) -> dict:
    """
    Applique extract_paper_info à un dict {nom_fichier: texte} produit par
    pdf_extractor.load_papers_from_folder.

    Returns:
        dict {nom_fichier: extraction_structurée}
    """
    client = get_client()
    results = {}

    for i, (filename, text) in enumerate(papers.items(), 1):
        print(f"🧠 [{i}/{len(papers)}] Extraction LLM : {filename} ...")
        extraction = extract_paper_info(text, client=client)
        results[filename] = extraction

        if "error" in extraction:
            print(f"   ❌ Échec : {extraction['error']}")
        else:
            print(f"   ✅ Méthodes : {extraction.get('methods')}")

        time.sleep(delay_between_calls)  # respecter le rate limit du free tier

    return results


if __name__ == "__main__":
    # Test rapide sur un texte d'exemple (sans PDF)
    sample_text = """
    Title: Robustness of Convolutional Neural Networks on CIFAR-10

    We evaluate several CNN architectures (ResNet-18, VGG-16) on the CIFAR-10
    dataset. We measure accuracy and F1-score. Our best model achieves 94.2%
    accuracy. However, we did not evaluate robustness against adversarial
    perturbations, which remains an open question. Future work could explore
    data augmentation strategies or Transformer-based architectures.
    """
    result = extract_paper_info(sample_text)
    print(json.dumps(result, indent=2, ensure_ascii=False))