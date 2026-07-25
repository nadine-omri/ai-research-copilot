# AI Research Copilot — Jour 1 : Pipeline d'extraction

Pipeline qui lit des articles scientifiques PDF et en extrait automatiquement
(méthodes, datasets, métriques, limites) sous forme structurée (JSON), via
un LLM (Gemini 2.5 Flash, gratuit).

## Structure du projet

```
research-copilot/
├── papers/              ← place tes PDFs d'articles ici (3-4 pour commencer)
├── outputs/              ← résultats générés (extractions.json)
├── src/
│   ├── pdf_extractor.py  ← extraction du texte brut des PDFs
│   ├── schema.py          ← schéma JSON strict (Pydantic) de l'extraction
│   ├── llm_extractor.py   ← appel au LLM avec sortie structurée garantie
│   └── main.py            ← script principal : lance tout le pipeline
├── requirements.txt
└── .env.example
```

## Setup (5 minutes)

### 1. Installer les dépendances
```bash
pip install -r requirements.txt --break-system-packages
```

### 2. Obtenir une clé API Gemini (gratuite, pas de carte bancaire)
1. Va sur https://aistudio.google.com/apikey
2. Connecte-toi avec un compte Google
3. Clique "Create API Key"
4. Copie la clé

### 3. Configurer la clé
```bash
export GEMINI_API_KEY="ta_cle_ici"
```
(ou copie `.env.example` en `.env` et utilise `python-dotenv` si tu préfères)

### 4. Ajouter tes PDFs
Place 3-4 articles scientifiques (PDF) dans le dossier `papers/`.
👉 Bonne source gratuite : https://arxiv.org (recherche par mot-clé, télécharge le PDF)

### 5. Lancer le pipeline
```bash
cd src
python main.py
```

Tu obtiendras :
- Un affichage en direct de la progression (extraction PDF puis extraction LLM)
- Un fichier `outputs/extractions.json` avec, pour chaque article, la structure suivante :

```json
{
  "mon_article.pdf": {
    "title": "...",
    "methods": ["CNN", "ResNet-18"],
    "datasets": ["CIFAR-10"],
    "metrics": ["accuracy", "F1-score"],
    "key_results": "...",
    "limitations": ["Pas d'évaluation de robustesse face aux perturbations"],
    "future_work": ["Explorer les architectures Transformer"]
  }
}
```

## Ce qui a déjà été testé ✅

- **Extraction de texte** : validée sur un PDF de test généré automatiquement — fonctionne bien avec la mise en page standard d'un article (titres, sections, paragraphes).
- **Schéma structuré** : validé — le schéma Pydantic se génère correctement et sera utilisé par Gemini pour garantir un JSON strictement conforme (pas de champs manquants, pas de texte hors-JSON).

⚠️ **L'appel réel à l'API Gemini n'a pas pu être testé dans cet environnement** (pas d'accès réseau sortant vers l'API Google depuis ce sandbox). Tu dois lancer `python main.py` sur ta machine avec ta clé API pour valider cette dernière étape. Si tu rencontres une erreur, montre-la moi et on debug ensemble.

## Limitation connue : images et PDFs scannés

Le pipeline extrait uniquement le **texte natif** des PDFs (via `pdfplumber`). Concrètement :
- Les figures, graphiques, tableaux-images ne sont **pas analysés** — seul le texte qui les entoure l'est.
- Un PDF scanné (article = image, pas de texte sélectionnable) est **automatiquement détecté et ignoré**
  (voir le seuil `MIN_CHARS_THRESHOLD` dans `pdf_extractor.py`), avec un message d'avertissement clair.

C'est un choix assumé pour le MVP : la plupart des infos utiles (méthodes, datasets, métriques, limites)
sont répétées dans le texte des articles récents, donc l'impact est limité. Piste d'amélioration
future : OCR (`pytesseract`) pour les PDFs scannés, ou extraction+analyse des figures via un LLM
multimodal (Gemini/Claude vision) pour les tableaux-images.

## Points à surveiller en testant sur 3-4 vrais papiers

1. **Qualité de l'extraction** : si le LLM extrait mal les méthodes ou datasets, ajuste le prompt dans `llm_extractor.py` (variable `EXTRACTION_PROMPT_TEMPLATE`) — c'est normal de devoir itérer 2-3 fois.
2. **PDFs scannés / mal formatés** : si `extract_text_from_pdf` retourne du texte vide ou incohérent (papier scanné en image), il faudra ajouter de l'OCR (voir `pdf` skill, section OCR) — pas nécessaire pour le MVP si tu choisis des PDFs "natifs" (pas scannés).
3. **Rate limit gratuit** : Gemini Flash free tier = ~10 requêtes/minute. Le script attend 1 seconde entre chaque appel ; pour 3-4 papiers ça passe large.
4. **Articles très longs** : le texte est tronqué à 100 000 caractères (`MAX_CHARS` dans `llm_extractor.py`) pour rester dans une zone sûre — largement suffisant pour couvrir intro/méthodes/résultats/discussion d'un article typique.

## Jour 2 : Comparaison et détection des Research Gaps ✅

Une fois `outputs/extractions.json` généré (Jour 1) avec des extractions de bonne
qualité **sur des articles du même domaine**, lance :

```bash
cd src
python analyze.py
```

Ce script fait deux choses :

**1. Agrégation en tableau comparatif** (`aggregator.py`)
- Transforme toutes les extractions en un tableau (pandas), une ligne par article
- Calcule la fréquence de chaque méthode/dataset/métrique à travers tous les articles
  (ex: "CNN utilisé dans 100% des articles, robustesse évaluée dans 0%")
- Sauvegarde le tableau dans `outputs/comparison_table.csv` (ouvrable dans Excel)

**2. Détection des gaps** (`gap_analyzer.py`)
- Envoie au LLM un résumé structuré de tous les articles + les statistiques de fréquence
- Le LLM identifie les combinaisons peu explorées et propose des pistes de recherche
- Sauvegarde le résultat dans `outputs/gap_analysis.json`

Exemple de sortie attendue (testé avec des données factices) :
```
📊 Statistiques sur 3 article(s)
-- Méthodes --
   CNN                    3/3 articles (100%)
   ResNet-18               1/3 articles (33%)
...

🔍 ANALYSE DES RESEARCH GAPS
📌 Ce que fait la majorité des articles : ...
🕳️  Gaps identifiés :
   1. Aucun article n'évalue la robustesse face aux perturbations...
💡 Pistes de recherche suggérées :
   1. Tester les architectures existantes avec des perturbations adversariales...
```

⚠️ **Important** : pour que la détection de gaps soit pertinente, vos 3-4 articles
doivent porter sur **le même sous-domaine** (ex: tous sur la classification d'images).
Si vos articles couvrent des sujets trop différents (comme lors du test du Jour 1 :
biochimie + toolkit ML), le LLM n'aura pas de base de comparaison cohérente et le
`confidence_note` du résultat vous le signalera.

## Jour 3 : Interface Streamlit ✅

Une interface web complète, qui réutilise directement tous les modules des Jours 1
et 2 (aucune logique dupliquée) :

```bash
pip install -r requirements.txt --break-system-packages
cd src
streamlit run app.py
```

Ça ouvre automatiquement l'app dans ton navigateur (sinon, va sur `http://localhost:8501`).

**Fonctionnement :**
1. Renseigne ta clé API Gemini dans la barre latérale (ou laisse vide si `GEMINI_API_KEY`
   est déjà définie sur ta machine / dans `.env`)
2. Upload 3-15 PDFs (idéalement du même sous-domaine)
3. Clique "Lancer l'extraction" — tu vois la progression en direct
4. Le tableau comparatif et les graphiques de fréquence s'affichent automatiquement
5. Clique "Analyser les gaps de recherche" pour lancer la détection de gaps
6. Télécharge le tableau (CSV) et l'analyse (JSON) via les boutons dédiés

**Points techniques notables :**
- Les PDFs uploadés sont traités **en mémoire** (pas besoin de les sauvegarder sur disque
  — `pdfplumber` accepte directement les objets fichier de Streamlit)
- Les résultats sont gardés en `st.session_state` : tu peux relancer l'analyse des gaps
  sans refaire toute l'extraction PDF+LLM
- Les PDFs scannés/vides sont détectés et signalés dans l'interface (même logique que
  `pdf_extractor.py`)
- Chaque gap affiché montre sa preuve et les articles concernés — traçabilité complète

### Déploiement gratuit (optionnel, pour montrer le projet en ligne)

Streamlit Community Cloud permet de déployer gratuitement :
1. Pousse ton projet sur GitHub
2. Va sur https://share.streamlit.io, connecte ton repo
3. Dans "Secrets", ajoute `GEMINI_API_KEY = "ta_cle"` (format TOML)
4. Déploie — tu obtiens une URL publique à mettre dans ton portfolio

## Prochaines étapes possibles (au-delà du MVP)

- Mode RAG : poser des questions libres sur le corpus (ChromaDB + embeddings)
- Export du rapport complet en PDF ou Word
- Historique des analyses passées (persistance en base plutôt qu'en session)
"# ai-research-copilot" 
