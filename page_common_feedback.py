"""Feedback form — patients and doctors send feedback and ideas to the clinic owner."""
from __future__ import annotations

import streamlit as st

import core_comms as comms
import core_nav as nav
import core_ui as ui

PATIENT_TOPICS = ["App experience", "Booking", "Video call quality", "Doctors", "Payments", "Suggestion", "Problem / bug"]
DOCTOR_TOPICS = ["App experience", "Consultation tools", "Schedule & availability", "Payouts", "Suggestion", "Problem / bug"]


def render() -> None:
    user = nav.require_user("patient", "doctor")
    ui.page_header("Feedback", "Tell us what's working and what we can improve. We read every message.", "feedback")

    if st.session_state.pop("feedback_sent", False):
        st.success("Thank you! Your feedback has reached the clinic.", icon=":material/favorite:")

    topics = DOCTOR_TOPICS if user["role"] == "doctor" else PATIENT_TOPICS
    with ui.card("fb"):
        with st.form("feedback_form", clear_on_submit=True, border=False):
            category = st.selectbox("What is this about?", topics)
            st.markdown("How would you rate your overall experience?")
            rating = st.feedback("stars", key="fb_rating")
            message = st.text_area("Your feedback", placeholder="Share details, ideas or anything that would help…",
                                   height=140, max_chars=2000)
            sent = st.form_submit_button("Send feedback", type="primary", icon=":material/send:")
        if sent:
            if not (message or "").strip():
                st.warning("Please write a short message.")
            else:
                comms.submit_feedback(user["id"], user["role"], category, message,
                                      (rating + 1) if rating is not None else None)
                st.session_state["feedback_sent"] = True
                st.rerun()
