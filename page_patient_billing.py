"""Invoices, payment history and spending insights."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

import core_appointments as appts
import core_nav as nav
import core_payments as pay
import core_pdf as pdf
import core_ui as ui


def _pending_payments(user: dict) -> None:
    pend = appts.pending_invoices_for(user["id"])
    if not pend:
        return
    with ui.card("pay_due"):
        st.markdown("#### Pay your pending bills")
        for inv in pend:
            c1, c2, c3 = st.columns([3, 1.4, 1.4], vertical_alignment="center")
            c1.markdown(f"**{ui.money(inv['total'])}** · {ui.esc(inv['doctor_name'])} · {inv['invoice_no']}")
            if pay.configured():
                key = f"rzp_{inv['id']}"
                if st.session_state.get(key):
                    c2.link_button("Pay securely ↗", st.session_state[key], type="primary", width="stretch")
                    if c3.button("I've paid", key=f"conf_{inv['id']}", width="stretch"):
                        res = appts.confirm_online_payment(inv["appointment_id"])
                        if res.get("status") == "paid":
                            st.toast("Payment received!", icon="✅"); st.rerun()
                        else:
                            st.toast("Not received yet. Complete the payment, then tap again.", icon="⏳")
                elif c2.button("Pay online", key=f"start_{inv['id']}", type="primary", width="stretch",
                               icon=":material/credit_card:"):
                    res = appts.start_online_payment(inv["appointment_id"])
                    if res.get("short_url"):
                        st.session_state[key] = res["short_url"]; st.rerun()
                    else:
                        st.error(res.get("error", "Could not start the payment."))
            else:
                c2.caption("Pay at the clinic")
        st.caption("🔒 Payments are processed securely by Razorpay." if pay.configured()
                   else "Pay the clinic directly (UPI, cash or card); they will mark it received.")
    st.write("")


def render() -> None:
    user = nav.require_user("patient")
    ui.page_header("Billing & payments", "Transparent pricing with GST invoices for every consultation.", "receipt_long")
    _pending_payments(user)
    df = appts.invoices_for_patient(user["id"])
    if df.empty:
        with ui.card("bempty"):
            ui.empty("No payments yet", "Invoices appear here when you book a consultation.", "receipt_long")
        return

    paid = df[df["status"] == "paid"]
    refunded = df[df["status"] == "refunded"]
    ui.stat_row([
        {"label": "Total spent", "value": ui.money(paid["total"].sum()), "icon": "payments", "tone": "teal",
         "sub": f"{len(paid)} paid invoice(s)"},
        {"label": "Refunded", "value": ui.money(refunded["total"].sum()), "icon": "currency_exchange", "tone": "orange",
         "sub": f"{len(refunded)} refund(s)"},
        {"label": "Avg. consult fee", "value": ui.money(paid["consult_fee"].mean() if len(paid) else 0),
         "icon": "stethoscope", "tone": "indigo", "sub": "Before taxes"},
    ])
    st.write("")

    c1, c2 = st.columns([2, 1], gap="large")
    with c1, ui.card("inv"):
        st.markdown("#### Invoices")
        show = df[["id", "invoice_no", "created_at", "doctor_name", "total", "method", "status"]].copy()
        st.dataframe(
            show.drop(columns=["id"]), hide_index=True, width="stretch",
            column_config={
                "invoice_no": "Invoice", "created_at": st.column_config.DatetimeColumn("Date", format="DD MMM YYYY"),
                "doctor_name": "Doctor",
                "total": st.column_config.NumberColumn("Amount", format="₹%.2f"),
                "method": "Payment method", "status": "Status",
            },
        )
        inv_id = st.selectbox("Download an invoice", show["id"].tolist(),
                              format_func=lambda i: f"{show.loc[show['id'] == i, 'invoice_no'].iloc[0]} · "
                                                    f"{show.loc[show['id'] == i, 'doctor_name'].iloc[0]}")
        inv = appts.invoice(int(inv_id))
        if inv:
            st.download_button("Download invoice PDF", pdf.invoice_pdf(inv), f"{inv['invoice_no']}.pdf", "application/pdf",
                               icon=":material/download:", type="primary")
    with c2, ui.card("spend"):
        st.markdown("#### Spending by specialty")
        by = paid.groupby("specialty", as_index=False)["total"].sum()
        if by.empty:
            st.caption("Nothing yet.")
        else:
            fig = px.pie(by, names="specialty", values="total", hole=0.62)
            fig.update_traces(textinfo="percent", textposition="inside")
            ui.chart(ui.style_fig(fig, 300), key="spend_pie")
