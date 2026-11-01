"""/glossary: ten terms, one line each."""
import streamlit as st

from app.components.plain import GLOSSARY

st.title("Glossary")
for term, meaning in GLOSSARY:
    st.markdown(f"**{term}**: {meaning}")
st.page_link("routes/story.py", label="Back to the walkthrough →")
