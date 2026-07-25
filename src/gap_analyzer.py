"""
Détection des "research gaps" : à partir de l'ensemble des extractions
structurées (Jour 1) et des statistiques de fréquence (aggregator.py),
demande au LLM de synthétiser ce qui manque dans la littérature.

C'est ici que se joue la vraie valeur ajoutée du projet : pas juste résumer
les articles, mais raisonner SUR L'ENSEMBLE pour repérer les angles morts.
"""

from google import genai

from schema import GapAnalysis
from llm_extractor import get_client, call_gemini_structured

GAP_ANALYSIS_PROMPT_TEMPLATE = """Tu es un chercheur senior rigoureux qui fait une revue de littérature.
Voici un résumé structuré de {n_papers} articles scientifiques, avec les méthodes,
datasets, métriques et limites qu'ils mentionnent, ainsi que des statistiques de
fréquence agrégées.

Ta tâche : identifier les "research gaps" — les manques dans cette littérature —
mais UNIQUEMENT s'ils sont réellement fondés sur les données ci-dessous.

Règles STRICTES (à respecter impérativement) :

1. ANCRAGE OBLIGATOIRE : chaque gap doit être justifié par une preuve vérifiable
   tirée des données fournies — soit une statistique de fréquence précise
   (ex: "SVM utilisé dans 2/3 articles, mais aucun ne compare à des méthodes
   neuronales"), soit une limite explicitement mentionnée par un ou plusieurs
   auteurs. N'invente JAMAIS une preuve, une statistique, ou une limite qui
   n'apparaît pas dans les données ci-dessous.

2. TRAÇABILITÉ : pour chaque gap, indique précisément quels articles (noms de
   fichiers) t'ont permis d'identifier ce gap.

3. NE FORCE PAS DE CONNEXION ARTIFICIELLE : si les articles couvrent des sujets
   trop différents pour partager un vrai gap méthodologique commun, ne relie
   PAS des articles non liés par une thématique vague ("ces deux articles
   parlent tous deux de TAL"). Un thème partagé large (ex: "TAL") n'est PAS
   une preuve suffisante. Il vaut mieux retourner une liste de gaps VIDE (ou
   très courte) et l'expliquer honnêtement dans confidence_note, plutôt que
   de proposer des gaps qui semblent pertinents mais reposent sur une
   généralisation abusive entre domaines non comparables.

4. Un "gap_transversal" répond à ce test : "si je supprime un article du
   corpus, est-ce que ce gap reste valide et vérifiable avec les articles
   restants ?" Si la réponse est non parce que le gap ne repose que sur UN
   article, ce n'est pas un gap_transversal — classe-le en
   "limite_individuelle" à la place (voir règle 5), ne l'élimine pas et
   n'invente pas non plus un lien artificiel avec d'autres articles pour le
   faire passer pour transversal.

5. CLASSIFICATION OBLIGATOIRE : distingue clairement deux types de gaps, sans
   jamais les confondre :
   - "gap_transversal" : un manque partagé par PLUSIEURS articles (l'approche
     dominante ne couvre pas Y, vérifiable en comparant plusieurs articles
     entre eux). C'est le type de gap le plus fort et le plus utile — à
     privilégier autant que possible.
   - "limite_individuelle" : un problème ouvert admis explicitement par UN
     SEUL article, qui n'est pas forcément partagé par le reste du corpus.
     Toujours valide à mentionner (c'est une vraie information tirée des
     données), mais moins fort qu'un gap_transversal — ne prétends jamais
     qu'une limite individuelle est un consensus du corpus.

--- DONNÉES AGRÉGÉES ---

Nombre d'articles analysés : {n_papers}

Fréquence des méthodes utilisées :
{methods_freq}

Fréquence des datasets utilisés :
{datasets_freq}

Fréquence des métriques utilisées :
{metrics_freq}

Détail par article :
{papers_detail}

--- FIN DES DONNÉES ---
"""


def format_frequency(freq_list, n_papers):
    if not freq_list:
        return "  (aucune donnée)"
    lines = []
    for name, count in freq_list:
        lines.append(f"  - {name} : {count}/{n_papers} articles")
    return "\n".join(lines)


def format_papers_detail(extractions: dict) -> str:
    lines = []
    for filename, data in extractions.items():
        if "error" in data:
            continue
        lines.append(f"\n[{filename}] {data.get('title', '')}")
        lines.append(f"  Méthodes : {data.get('methods', [])}")
        lines.append(f"  Datasets : {data.get('datasets', [])}")
        lines.append(f"  Métriques : {data.get('metrics', [])}")
        lines.append(f"  Limites mentionnées : {data.get('limitations', [])}")
        lines.append(f"  Pistes futures suggérées : {data.get('future_work', [])}")
    return "\n".join(lines)


def analyze_gaps(extractions: dict, stats: dict, client: genai.Client = None) -> dict:
    """
    Envoie l'ensemble agrégé au LLM pour synthèse des gaps.
    Utilise call_gemini_structured (llm_extractor.py) qui bascule automatiquement
    sur un modèle de secours en cas de surcharge persistante (503).

    Args:
        extractions: dict {nom_fichier: extraction} (sortie du Jour 1)
        stats: dict produit par aggregator.compute_frequency_stats

    Returns:
        dict conforme au schéma GapAnalysis, ou dict avec clé "error".
    """
    if client is None:
        client = get_client()

    prompt = GAP_ANALYSIS_PROMPT_TEMPLATE.format(
        n_papers=stats["n_papers"],
        methods_freq=format_frequency(stats["methods"], stats["n_papers"]),
        datasets_freq=format_frequency(stats["datasets"], stats["n_papers"]),
        metrics_freq=format_frequency(stats["metrics"], stats["n_papers"]),
        papers_detail=format_papers_detail(extractions),
    )

    return call_gemini_structured(client, prompt, GapAnalysis, temperature=0.3)


def print_gap_analysis(analysis: dict):
    if "error" in analysis:
        print(f"❌ Erreur lors de l'analyse des gaps : {analysis['error']}")
        return

    print("\n" + "=" * 60)
    print("🔍 ANALYSE DES RESEARCH GAPS")
    print("=" * 60)

    print(f"\n📌 Ce que fait la majorité des articles :")
    print(f"   {analysis.get('common_approaches', '')}")

    gaps = analysis.get("identified_gaps", [])
    if not gaps:
        print(f"\n🕳️  Aucun gap suffisamment fondé n'a été identifié sur ce corpus.")
    else:
        print(f"\n🕳️  Gaps identifiés :")
        for i, gap in enumerate(gaps, 1):
            gap_type = gap.get("gap_type", "")
            badge = "🔀 GAP TRANSVERSAL" if gap_type == "gap_transversal" else "📍 LIMITE INDIVIDUELLE"
            print(f"\n   {i}. [{badge}] {gap.get('description', '')}")
            print(f"      📎 Preuve : {gap.get('evidence', '')}")
            print(f"      📄 Articles concernés : {', '.join(gap.get('articles_concerned', []))}")
            print(f"      💡 Piste suggérée : {gap.get('suggested_direction', '')}")

    note = analysis.get("confidence_note", "")
    if note:
        print(f"\n⚠️  Note de fiabilité : {note}")