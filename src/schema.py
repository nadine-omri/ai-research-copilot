"""
Schéma JSON strict pour l'extraction structurée d'un article scientifique.
Ce schéma est LE contrat entre le LLM et le reste du pipeline : si le LLM
respecte ce format, tout le reste (comparaison, détection de gaps) devient
un simple traitement de données structurées.
"""

from pydantic import BaseModel, Field
from typing import List, Literal


class PaperExtraction(BaseModel):
    title: str = Field(description="Titre de l'article, tel qu'indiqué dans le document")

    methods: List[str] = Field(
        description="Méthodes / approches / modèles utilisés (ex: 'CNN', 'Transformer', "
                    "'Random Forest'). Liste courte, termes techniques normalisés."
    )

    datasets: List[str] = Field(
        description="Datasets utilisés pour l'entraînement ou l'évaluation "
                    "(ex: 'CIFAR-10', 'ImageNet'). Si non mentionné explicitement, liste vide."
    )

    metrics: List[str] = Field(
        description="Métriques d'évaluation utilisées (ex: 'accuracy', 'F1-score', 'RMSE')."
    )

    key_results: str = Field(
        description="Résumé en 1-2 phrases des résultats principaux obtenus."
    )

    limitations: List[str] = Field(
        description="Limites explicitement mentionnées par les auteurs eux-mêmes "
                    "(section discussion/limitations/future work). Ne pas inventer : "
                    "liste vide si aucune limite n'est mentionnée."
    )

    future_work: List[str] = Field(
        description="Pistes de recherche futures explicitement suggérées par les auteurs."
    )


# Schéma JSON brut, utile si on veut le passer directement à une API
# qui ne supporte pas nativement les modèles Pydantic.
PAPER_EXTRACTION_JSON_SCHEMA = PaperExtraction.model_json_schema()


class ResearchGap(BaseModel):
    gap_type: Literal["gap_transversal", "limite_individuelle"] = Field(
        description="Classification stricte du gap : "
                    "'gap_transversal' = un manque partagé par PLUSIEURS articles "
                    "(ex: 3/4 articles utilisent X, aucun ne teste Y — vérifiable en "
                    "comparant plusieurs articles entre eux). "
                    "'limite_individuelle' = une limite ou un problème ouvert admis par "
                    "UN SEUL article (ex: l'auteur dit explicitement 'ceci reste un "
                    "problème ouvert'), qui n'est pas forcément partagé par les autres "
                    "articles du corpus. Les deux types sont utiles mais ne doivent "
                    "JAMAIS être confondus."
    )

    description: str = Field(
        description="Le gap en une phrase claire et actionnable "
                    "(ex: 'Aucun article n'évalue la robustesse face aux perturbations')."
    )

    evidence: str = Field(
        description="La preuve CONCRÈTE tirée des données fournies qui justifie ce gap : "
                    "cite une statistique précise (ex: 'CNN utilisé dans 3/3 articles, "
                    "robustesse mentionnée dans 0/3') ou une limite explicitement mentionnée "
                    "par un ou plusieurs auteurs. Ne jamais inventer une preuve non présente "
                    "dans les données fournies."
    )

    articles_concerned: List[str] = Field(
        description="Noms des fichiers d'articles (ex: 'a1.pdf') directement liés à ce gap "
                    "— soit parce qu'ils illustrent l'approche dominante, soit parce qu'ils "
                    "mentionnent la limite correspondante. Pour un 'gap_transversal', cite "
                    "idéalement plusieurs articles (ceux qui illustrent l'approche dominante "
                    "ET, si possible, l'absence du contre-point). Pour une "
                    "'limite_individuelle', un seul article suffit logiquement."
    )

    suggested_direction: str = Field(
        description="Piste de recherche concrète et réaliste pour combler ce gap précis."
    )


class GapAnalysis(BaseModel):
    common_approaches: str = Field(
        description="Résumé en 1-2 phrases de ce que fait la MAJORITÉ des articles "
                    "(méthodes, datasets, métriques les plus fréquents), en citant les "
                    "statistiques exactes (ex: 'SVM utilisé dans 2/3 articles')."
    )

    identified_gaps: List[ResearchGap] = Field(
        description="Liste des gaps identifiés, chacun avec sa preuve et les articles "
                    "concernés. RETOURNE UNE LISTE VIDE si le corpus est trop hétérogène "
                    "ou trop petit pour identifier un gap réellement fondé sur les données "
                    "— ne force jamais une connexion artificielle entre des articles non liés."
    )

    confidence_note: str = Field(
        description="Note honnête sur la fiabilité de cette analyse : nombre "
                    "d'articles insuffisant, domaines hétérogènes, etc. si pertinent."
    )


if __name__ == "__main__":
    import json
    print(json.dumps(PAPER_EXTRACTION_JSON_SCHEMA, indent=2, ensure_ascii=False))