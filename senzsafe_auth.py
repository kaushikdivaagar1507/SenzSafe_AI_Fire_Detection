"""Streamlit login and registration UI for SenzSafe RBAC."""
import streamlit as st
from senzsafe_db import authenticate, register_user


def render_auth_page():
    st.markdown("# 🔥 SenzSafe AI Monitoring")
    st.caption("Sign in to your fire and smoke monitoring workspace.")
    login_tab, register_tab = st.tabs(["Login", "Create Account"])

    with login_tab:
        with st.form("senzsafe_login_form"):
            email = st.text_input("Email address")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", type="primary", use_container_width=True)
        if submitted:
            user, message = authenticate(email, password)
            if user:
                st.session_state.auth_user = user
                st.session_state.page = "Dashboard"
                st.rerun()
            st.error(message)

    with register_tab:
        st.info("New accounts require Admin approval before login.")
        with st.form("senzsafe_register_form"):
            name = st.text_input("Full name")
            email = st.text_input("Email address", key="register_email")
            password = st.text_input("Password (minimum 8 characters)", type="password", key="register_password")
            confirm = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Submit Registration", use_container_width=True)
        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    ok, message = register_user(name, email, password)
                    (st.success if ok else st.error)(message)
                except Exception as exc:
                    st.error(f"Registration failed: {exc}")
