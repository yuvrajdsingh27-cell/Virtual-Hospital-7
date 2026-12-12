"""Owner-only AI insights: no-show prediction and revenue forecasting, powered by real models."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import core_ml as ml
import core_nav as nav
import core_ui as ui


@st.cache_data(ttl=600, show_spinner=False)
def _noshow():
    return ml.noshow_models()


@st.cache_data(ttl=600, show_spinner=False)
def _forecast():
    return ml.revenue_forecast(14)


@st.cache_data(ttl=600, show_spinner=False)
def _risk():
    return ml.upcoming_risk()


def render() -> None:
    nav.require_user("admin")
    ui.page_header("AI insights", "Models trained on your own clinic data to help you plan ahead.", "neurology")
    st.caption("These are estimates from machine-learning models, not certainties. They sharpen as your clinic "
               "collects more appointments and payments.")
    if st.button("Refresh models", icon=":material/refresh:"):
        _noshow.clear(); _forecast.clear(); _risk.clear(); st.rerun()

    # ── No-show prediction ──────────────────────────────────────────────
    ui.section("Who might miss an appointment", "Three models learn the pattern and we keep the strongest.")
    ns = _noshow()
    if not ns.get("ok"):
        ui.empty("Not enough data yet", ns.get("reason", ""), "model_training")
    else:
        ui.stat_row([
            {"label": "Appointments studied", "value": f"{ns['n']:,}", "icon": "event", "tone": "indigo"},
            {"label": "Overall miss rate", "value": f"{ns['base_rate']*100:.0f}%", "icon": "person_off", "tone": "rose"},
            {"label": "Strongest model", "value": ns["best"], "icon": "trophy", "tone": "green"},
        ])
        st.write("")
        c1, c2 = st.columns(2, gap="large")
        with c1, ui.card("ml_models"):
            st.markdown("#### Model accuracy")
            md = pd.DataFrame(ns["results"])
            md["AUC"] = (md["auc"] * 100).round(0)
            fig = px.bar(md, x="model", y="AUC", text_auto=".0f",
                         color="model",
                         color_discrete_sequence=["#6366F1", "#0D9488", "#F59E0B"])
            fig.update_layout(yaxis_title="Skill score (higher = better)", xaxis_title="")
            fig.update_traces(marker_line_width=0)
            ui.chart(ui.style_fig(fig, 320, legend=False), key="ml_models_chart")
            st.caption("Skill score (AUC): 50 = guessing, 100 = perfect. It measures how well the model separates "
                       "patients who show up from those who do not.")
        with c2, ui.card("ml_factors"):
            st.markdown("#### What drives a no-show")
            imp = pd.DataFrame(ns["importances"])
            fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h")
            fig.update_traces(marker_color="#0D9488", marker_line_width=0)
            fig.update_layout(xaxis_title="Influence", yaxis_title="")
            ui.chart(ui.style_fig(fig, 320, legend=False), key="ml_factors_chart")

        risk = _risk()
        if not risk.empty:
            with ui.card("ml_risk"):
                st.markdown("#### Upcoming appointments most likely to be missed")
                show = risk.head(10).copy()
                show["When"] = pd.to_datetime(show["scheduled_at"]).dt.strftime("%d %b, %I:%M %p")
                show["Risk"] = (show["risk"] * 100).round(0).astype(int).astype(str) + "%"
                show = show.rename(columns={"patient": "Patient", "doctor": "Doctor"})
                st.dataframe(show[["When", "Patient", "Doctor", "Risk"]], hide_index=True, width="stretch")
                st.caption("A gentle reminder call or message to the top names can cut no-shows.")

    # ── Revenue forecast ────────────────────────────────────────────────
    ui.section("Revenue forecast", "Expected income for the next two weeks.")
    rv = _forecast()
    if not rv.get("ok"):
        ui.empty("Not enough data yet", rv.get("reason", ""), "trending_up")
    else:
        arrow = "▲ rising" if rv["trend"] == "up" else "▼ easing"
        tone = "green" if rv["trend"] == "up" else "amber"
        ui.stat_row([
            {"label": "Forecast next 14 days", "value": ui.money(rv["next_total"]), "icon": "savings", "tone": "green"},
            {"label": "Trend", "value": arrow, "icon": "trending_up", "tone": tone},
        ])
        st.write("")
        with ui.card("ml_fc"):
            st.markdown("#### Daily revenue — actual and predicted")
            hist = pd.DataFrame({"date": pd.to_datetime(rv["history_dates"]), "amount": rv["history"], "kind": "Actual"})
            lin = pd.DataFrame({"date": pd.to_datetime(rv["future_dates"]), "amount": rv["linear"],
                                "kind": "Forecast (trend)"})
            forest = pd.DataFrame({"date": pd.to_datetime(rv["future_dates"]), "amount": rv["forest"],
                                   "kind": "Forecast (pattern)"})
            allp = pd.concat([hist, lin, forest], ignore_index=True)
            fig = px.line(allp, x="date", y="amount", color="kind", line_shape="spline",
                          color_discrete_map={"Actual": "#1E293B", "Forecast (trend)": "#6366F1",
                                              "Forecast (pattern)": "#0D9488"})
            fig.update_layout(xaxis_title="", yaxis_title="₹ per day")
            ui.chart(ui.style_fig(fig, 360), key="ml_fc_chart")
            st.caption("Two methods are shown: a straight-line trend (Linear Regression) and a pattern-based model "
                       "(Random Forest). Reality usually lands between them.")
