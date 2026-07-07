import os
import google.generativeai as genai

from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.documents import Document

from utils import load_documents, create_chunks


# LOAD ENV VARIABLES
load_dotenv()


# CONFIGURE GEMINI API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


# LOAD GEMINI MODEL
model = genai.GenerativeModel("models/gemini-2.5-flash")


# LOAD DOCUMENTS
documents = load_documents("data")


# CREATE CHUNKS
chunks = create_chunks(documents)


# CONVERT CHUNKS INTO LANGCHAIN DOCUMENTS
langchain_docs = []

for chunk in chunks:

    langchain_docs.append(
        Document(
            page_content=chunk["text"],
            metadata={"source": chunk["source"]}
        )
    )


# LOAD EMBEDDING MODEL
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# CREATE VECTOR DATABASE
vector_db = FAISS.from_documents(
    langchain_docs,
    embedding_model
)


# CHAT MEMORY
chat_history = []


# MAIN RAG FUNCTION
def ask_question(user_question):

    global chat_history


    # SEARCH SIMILAR CHUNKS
    results = vector_db.similarity_search(user_question, k=3)


    # COMBINE RETRIEVED CONTEXT
    context = "\n\n".join(
        [doc.page_content for doc in results]
    )


    # GET SOURCES
    sources = list(set(
        [doc.metadata["source"] for doc in results]
    ))


    # CONVERSATION HISTORY
    history_text = ""

    for chat in chat_history:

        history_text += f"""
        User: {chat['question']}
        Assistant: {chat['answer']}
        """


    # FINAL PROMPT
    prompt = f"""
You are a healthcare AI assistant.

Answer ONLY from the provided context.

If answer is not present in context, say:
'I could not find the answer in the documents.'

================ CHAT HISTORY ================

{history_text}

================ CONTEXT ================

{context}

================ QUESTION ================

{user_question}
"""


    # GEMINI RESPONSE
    response = model.generate_content(prompt)

    answer = response.text


    # SAVE CHAT MEMORY
    chat_history.append({
        "question": user_question,
        "answer": answer
    })


    # RETURN ANSWER + SOURCES
    return {
        "answer": answer,
        "sources": sources
    }