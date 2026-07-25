"""
Interface Streamlit pour l'AI Research Copilot.
Réutilise directement les modules des Jours 1 et 2 — aucune logique dupliquée.

Usage:
    cd src
    streamlit run app.py
"""

import os
import json
import pandas as pd
import streamlit as st

from pdf_extractor import extract_text_from_pdf
from llm_extractor import get_client, extract_paper_info
from aggregator import build_comparison_table, compute_frequency_stats
from gap_analyzer import analyze_gaps

MIN_CHARS_THRESHOLD = 500  # même seuil que pdf_extractor.py pour détecter les PDFs scannés

st.set_page_config(page_title="AI Research Copilot", page_icon="🔬", layout="wide")


# ----------------------------------------------------------------------
# Sidebar : configuration
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    env_key = os.environ.get("GEMINI_API_KEY", "")
    api_key_input = st.text_input(
        "Clé API Gemini",
        value=env_key,
        type="password",
        help="Clé gratuite : https://aistudio.google.com/apikey",
    )
    if api_key_input:
        os.environ["GEMINI_API_KEY"] = api_key_input

    st.markdown("---")
    st.markdown(
        "**💡 Conseil**\n\n"
        "Pour une analyse de gaps pertinente, utilise 3-4 articles du **même "
        "sous-domaine** (ex: tous sur la classification d'images). Des articles "
        "trop hétérogènes donneront une analyse honnête mais peu informative."
    )


# ----------------------------------------------------------------------
# En-tête
# ----------------------------------------------------------------------
st.title("🔬 AI Research Copilot")
st.markdown(
    "Dépose plusieurs articles scientifiques (PDF) : l'IA extrait les méthodes, "
    "datasets et métriques de chacun, les compare, et détecte les **research gaps** "
    "— les manques dans la littérature, avec preuves à l'appui."
)

uploaded_files = st.file_uploader(
    "Articles scientifiques (PDF)",
    type="pdf",
    accept_multiple_files=True,
    help="3 à 15 articles recommandés, idéalement du même sous-domaine",
)


# ----------------------------------------------------------------------
# Étape 1 : Extraction (PDF -> texte -> LLM structuré)
# ----------------------------------------------------------------------
run_extraction = st.button(
    "🚀 Lancer l'extraction", type="primary", disabled=not uploaded_files
)

if run_extraction:
    if not os.environ.get("GEMINI_API_KEY"):
        st.error("⚠️ Renseigne ta clé API Gemini dans la barre latérale avant de continuer.")
        st.stop()

    # --- 1a. Extraction du texte ---
    papers = {}
    with st.status("Extraction du texte des PDFs...", expanded=True) as status:
        for f in uploaded_files:
            text = extract_text_from_pdf(f)
            if len(text) < MIN_CHARS_THRESHOLD:
                st.warning(
                    f"⚠️ {f.name} : seulement {len(text)} caractères extraits — "
                    f"probablement un PDF scanné. Ignoré."
                )
                continue
            papers[f.name] = text
            st.write(f"✅ {f.name} — {len(text)} caractères")
        status.update(label="Extraction du texte terminée", state="complete")

    if not papers:
        st.error("Aucun PDF exploitable (tous scannés ou vides). Essaie d'autres fichiers.")
        st.stop()

    # --- 1b. Extraction structurée via LLM ---
    client = get_client()
    extractions = {}
    progress = st.progress(0.0, text="Extraction structurée en cours...")

    for i, (name, text) in enumerate(papers.items()):
        progress.progress(i / len(papers), text=f"Extraction LLM : {name}")
        extractions[name] = extract_paper_info(text, client=client)

    progress.progress(1.0, text="Extraction structurée terminée")
    progress.empty()

    st.session_state["extractions"] = extractions
    st.session_state.pop("gap_analysis", None)  # reset l'analyse précédente si on relance


# ----------------------------------------------------------------------
# Étape 2 : Résultats (tableau comparatif + gaps)
# ----------------------------------------------------------------------
if "extractions" in st.session_state:
    extractions = st.session_state["extractions"]
    errors = {k: v for k, v in extractions.items() if "error" in v}
    valid = {k: v for k, v in extractions.items() if "error" not in v}

    if errors:
        with st.expander(f"⚠️ {len(errors)} article(s) en échec d'extraction"):
            for name, e in errors.items():
                st.write(f"**{name}** : {e.get('error', 'erreur inconnue')}")

    if len(valid) < 2:
        st.warning(
            f"Seulement {len(valid)} article(s) exploitable(s) — il en faut au moins "
            f"2 pour une comparaison utile."
        )
        st.stop()

    st.success(f"✅ {len(valid)} article(s) extrait(s) avec succès")

    # --- Tableau comparatif ---
    st.header("📊 Tableau comparatif")
    df = build_comparison_table(valid)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Télécharger le tableau (CSV)",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="comparison_table.csv",
        mime="text/csv",
    )

    # --- Statistiques de fréquence ---
    stats = compute_frequency_stats(valid)
    st.header("📈 Fréquence des approches")

    col1, col2, col3 = st.columns(3)
    for col, label, key in [
        (col1, "Méthodes", "methods"),
        (col2, "Datasets", "datasets"),
        (col3, "Métriques", "metrics"),
    ]:
        with col:
            st.subheader(label)
            if stats[key]:
                freq_df = pd.DataFrame(stats[key], columns=[label, "Nombre d'articles"])
                st.bar_chart(freq_df.set_index(label))
            else:
                st.caption("Aucune donnée")

    # --- Détection des gaps ---
    st.header("🔍 Research Gaps")

    if st.button("🧠 Analyser les gaps de recherche"):
        with st.spinner(
            "Analyse en cours... (peut basculer entre plusieurs modèles en cas de surcharge)"
        ):
            client = get_client()
            analysis = analyze_gaps(valid, stats, client=client)
            st.session_state["gap_analysis"] = analysis

    if "gap_analysis" in st.session_state:
        analysis = st.session_state["gap_analysis"]

        if "error" in analysis:
            st.error(f"❌ Erreur lors de l'analyse : {analysis['error']}")
        else:
            st.subheader("📌 Ce que fait la majorité des articles")
            st.info(analysis.get("common_approaches", ""))

            gaps = analysis.get("identified_gaps", [])
            if not gaps:
                st.warning(
                    "Aucun gap suffisamment fondé sur les données n'a été identifié "
                    "— voir la note de fiabilité ci-dessous pour comprendre pourquoi."
                )
            else:
                st.subheader(f"🕳️ {len(gaps)} gap(s) identifié(s)")
                for i, gap in enumerate(gaps, 1):
                    with st.container(border=True):
                        gap_type = gap.get("gap_type", "")
                        if gap_type == "gap_transversal":
                            st.markdown("🔀 `GAP TRANSVERSAL` — partagé par plusieurs articles")
                        else:
                            st.markdown("📍 `LIMITE INDIVIDUELLE` — admise par un seul article")
                        st.markdown(f"**{i}. {gap.get('description', '')}**")
                        st.caption(f"📎 Preuve : {gap.get('evidence', '')}")
                        st.caption(
                            f"📄 Articles concernés : "
                            f"{', '.join(gap.get('articles_concerned', []))}"
                        )
                        st.markdown(f"💡 *Piste suggérée : {gap.get('suggested_direction', '')}*")

            note = analysis.get("confidence_note", "")
            if note:
                st.warning(f"⚠️ **Note de fiabilité** : {note}")

            st.download_button(
                "⬇️ Télécharger l'analyse complète (JSON)",
                json.dumps(analysis, indent=2, ensure_ascii=False).encode("utf-8"),
                file_name="gap_analysis.json",
                mime="application/json",
            )