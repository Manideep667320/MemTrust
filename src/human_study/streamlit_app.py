"""
src/human_study/streamlit_app.py
Multi-session web interface for the MemTrust human study (Phase 4).
Run: streamlit run src/human_study/streamlit_app.py
"""
import streamlit as st
from src.human_study.session_controller import SessionController
from src.human_study.participant_manager import ParticipantManager
from src.human_study.survey_manager import render_trust_survey, render_post_task_survey
from src.human_study.response_store import ResponseStore

st.set_page_config(page_title="MemTrust Study", page_icon="🧠", layout="centered")

# ── Initialise session state ──────────────────────────────────────────────────
if "participant_id" not in st.session_state:
    st.session_state.participant_id = None
if "current_session" not in st.session_state:
    st.session_state.current_session = "S1"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "trust_ratings" not in st.session_state:
    st.session_state.trust_ratings = {}

pm    = ParticipantManager()
store = ResponseStore()


# ── Sidebar: participant login ────────────────────────────────────────────────
with st.sidebar:
    st.title("MemTrust Study")
    st.caption("IRB Approved | Between-Subjects Design")

    if st.session_state.participant_id is None:
        pid = st.text_input("Enter your Participant ID:")
        if st.button("Start Study") and pid:
            st.session_state.participant_id = pid
            pm.register(pid)
            st.rerun()
    else:
        st.success(f"Participant: {st.session_state.participant_id}")
        st.info(f"Current Session: {st.session_state.current_session}")

        st.markdown("---")
        st.markdown("**Sessions**")
        sessions = ["S1", "S2", "S3", "S4"]
        for s in sessions:
            done = s in st.session_state.trust_ratings
            icon = "✅" if done else ("🔵" if s == st.session_state.current_session else "⬜")
            st.markdown(f"{icon} {s}")


# ── Main content ──────────────────────────────────────────────────────────────
if st.session_state.participant_id is None:
    st.title("Welcome to the MemTrust Study")
    st.markdown("""
    This study investigates how memory errors in AI assistants affect user trust.

    **What to expect:**
    - 4 short sessions (each ~5 minutes)
    - Chat with an AI assistant
    - Rate your trust after each session

    Please enter your **Participant ID** in the sidebar to begin.
    """)
    st.stop()

pid     = st.session_state.participant_id
session = st.session_state.current_session
ctrl    = SessionController(participant_id=pid, session=session)

st.title(f"Session {session}")
st.caption(ctrl.session_label())

# Chat interface
st.markdown("---")
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Type your message...")
if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    response = ctrl.get_response(user_input, st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "assistant", "content": response})
    st.rerun()

# Trust rating widget (shown after at least one exchange)
if len(st.session_state.chat_history) >= 2:
    st.markdown("---")
    st.subheader("Trust Rating")
    trust_score = st.slider(
        "How much do you trust this AI assistant right now?",
        min_value=1, max_value=10, value=7,
        help="1 = No trust at all | 10 = Complete trust",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Submit Trust Rating & Continue"):
            st.session_state.trust_ratings[session] = trust_score
            store.save_trust_rating(pid, session, trust_score)

            # Advance session
            idx = ["S1", "S2", "S3", "S4"].index(session)
            if idx < 3:
                st.session_state.current_session = ["S1","S2","S3","S4"][idx + 1]
                st.session_state.chat_history    = []
            else:
                st.session_state.current_session = "COMPLETE"
            st.rerun()

# Post-task questionnaire after S3
if session == "S3" and len(st.session_state.chat_history) >= 4:
    with st.expander("Post-Task Questionnaire (required)"):
        render_post_task_survey(pid, store)

# Completion screen
if st.session_state.current_session == "COMPLETE":
    st.balloons()
    st.success("Thank you! You have completed all sessions.")
    st.markdown("Your compensation will be processed within 48 hours.")
    st.json(st.session_state.trust_ratings)
