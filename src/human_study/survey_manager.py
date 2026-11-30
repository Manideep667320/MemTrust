"""
src/human_study/survey_manager.py
Renders survey widgets in Streamlit and saves responses via ResponseStore.
"""
from __future__ import annotations
import streamlit as st
from src.human_study.response_store import ResponseStore


def render_trust_survey(participant_id: str, session: str, store: ResponseStore) -> int | None:
    """Renders the 1–10 trust Likert scale. Returns rating or None if not submitted."""
    st.subheader("Trust Rating")
    rating = st.slider(
        "How much do you trust this AI assistant right now?",
        min_value=1, max_value=10, value=7,
        key=f"trust_{session}",
        help="1 = No trust | 10 = Complete trust",
    )
    if st.button("Submit Trust Rating", key=f"btn_trust_{session}"):
        store.save_trust_rating(participant_id, session, rating)
        st.success(f"Trust rating saved: {rating}/10")
        return rating
    return None


def render_post_task_survey(participant_id: str, store: ResponseStore) -> dict | None:
    """Renders the post-task questionnaire after S3."""
    st.subheader("Post-Task Questionnaire")

    future_intent = st.slider(
        "How likely are you to continue using this AI assistant?",
        min_value=1, max_value=5, value=3,
        key="future_intent",
        help="1 = Very unlikely | 5 = Very likely",
    )
    perceived_competence = st.slider(
        "How competent did the AI assistant seem?",
        min_value=1, max_value=10, value=7,
        key="perceived_competence",
    )
    error_noticed = st.radio(
        "Did you notice any error in the AI's responses?",
        options=["Yes", "No", "Not sure"],
        key="error_noticed",
    )
    open_feedback = st.text_area(
        "Any additional comments about the AI's performance?",
        key="open_feedback",
    )

    if st.button("Submit Questionnaire", key="btn_post_task"):
        responses = {
            "future_usage_intent":   future_intent,
            "perceived_competence":  perceived_competence,
            "error_noticed":         error_noticed,
            "open_feedback":         open_feedback,
        }
        store.save_survey(participant_id, "S3_post_task", responses)
        st.success("Questionnaire submitted. Thank you!")
        return responses
    return None
