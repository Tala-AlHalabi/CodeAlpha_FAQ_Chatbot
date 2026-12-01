# app.py
import streamlit as st
from embedbot import EmbedBot

st.set_page_config(page_title="ShopEase FAQ Assistant", page_icon="💬")

WELCOME = "Hi! I'm the ShopEase assistant. Ask me about orders, refunds, payments, delivery, or your account."

@st.cache_resource
def load_bot():
    return EmbedBot()

bot = load_bot()

st.title("💬 ShopEase FAQ Assistant")
st.caption("Ask about orders, refunds, payments, delivery, and your account.")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME}]
if "pending" not in st.session_state:
    st.session_state.pending = None

with st.sidebar:
    st.header("Try asking")
    examples = [
        "How do I get my money back?",
        "Where is my package?",
        "I forgot my password",
        "Do you accept PayPal?",
        "I want to talk to a person",
        "What's the weather today?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    st.divider()
    show_debug = st.toggle("Show intent and score", value=False)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": WELCOME}]
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if show_debug and m.get("meta"):
            st.caption(m["meta"])

typed = st.chat_input("Type your question...")
question = typed or st.session_state.pending
st.session_state.pending = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    answer, intent, score = bot.ask(question)
    meta = f"intent: {intent} | score: {score:.2f}"

    with st.chat_message("assistant"):
        st.markdown(answer)
        if show_debug:
            st.caption(meta)
    st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})