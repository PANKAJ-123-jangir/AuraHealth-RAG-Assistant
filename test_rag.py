from rag_pipeline import ask_question


while True:

    question = input("\nAsk Question: ")

    if question.lower() == "exit":
        break

    result = ask_question(question)

    print("\nANSWER:\n")

    print(result["answer"])

    print("\nSOURCES:\n")

    print(result["sources"])