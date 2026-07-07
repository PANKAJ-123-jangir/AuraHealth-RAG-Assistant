import streamlit as st

from rag_pipeline import ask_question


# PAGE CONFIG
st.set_page_config(
    page_title="AuraHealth RAG Assistant",
    page_icon="🧠",
    layout="wide"
)


# TITLE
st.title("🧠 AuraHealth Nexus RAG Assistant")


# SESSION MEMORY
if "messages" not in st.session_state:

    st.session_state.messages = []


# SIDEBAR
with st.sidebar:

    st.header("📜 Chat History")

    for message in st.session_state.messages:

        if message["role"] == "user":

            st.write("🧑", message["content"])


# DISPLAY OLD CHATS
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# USER INPUT
user_question = st.chat_input("Ask your healthcare question...")


# IF USER ENTERS QUESTION
if user_question:


    # SHOW USER MESSAGE
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })


    with st.chat_message("user"):

        st.markdown(user_question)


    # GET RAG RESPONSE
    result = ask_question(user_question)

    answer = result["answer"]

    sources = result["sources"]


    final_response = f"""
{answer}

---

### 📚 Sources:
{sources}
"""


    # SAVE ASSISTANT RESPONSE
    st.session_state.messages.append({
        "role": "assistant",
        "content": final_response
    })


    # DISPLAY RESPONSE
    with st.chat_message("assistant"):

        st.markdown(final_response)