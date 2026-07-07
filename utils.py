import os

from langchain_text_splitters import RecursiveCharacterTextSplitter

# LOAD ALL TXT DOCUMENTS
def load_documents(data_folder):

    documents = []

    for file_name in os.listdir(data_folder):

        if file_name.endswith(".txt"):

            file_path = os.path.join(data_folder, file_name)

            with open(file_path, "r", encoding="utf-8") as file:

                text = file.read()

                documents.append({
                    "text": text,
                    "source": file_name
                })

    return documents


# SPLIT DOCUMENTS INTO CHUNKS
def create_chunks(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []

    for doc in documents:

        split_texts = text_splitter.split_text(doc["text"])

        for chunk in split_texts:

            chunks.append({
                "text": chunk,
                "source": doc["source"]
            })

    return chunks