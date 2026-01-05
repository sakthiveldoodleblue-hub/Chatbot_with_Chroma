import os
from dotenv import load_dotenv
from pathlib import Path
from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PDF_PATH_STR = os.getenv("PDF_PATH")

if not GOOGLE_API_KEY:
    raise ValueError("Set GOOGLE_API_KEY in your .env file.")
if not PDF_PATH_STR:
    raise ValueError("Set PDF_PATH in your .env file.")

PDF_PATH = Path(PDF_PATH_STR).expanduser().resolve()

CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "resume_collection"

store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


# --------------------------------------------------
# PDF Text Extraction
# --------------------------------------------------
def extract_text_from_pdf(pdf_path: Path) -> str:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    if not text.strip():
        raise ValueError("PDF is empty or text extraction failed.")

    return text


# --------------------------------------------------
# Build Conversational RAG Chain
# --------------------------------------------------
def build_conversational_chain(pdf_path: Path, api_key: str):
    resume_text = extract_text_from_pdf(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        is_separator_regex=False,
    )
    texts = splitter.split_text(resume_text)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=api_key,
    )

    Path(CHROMA_DB_DIR).mkdir(exist_ok=True)

    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR,
        collection_name=COLLECTION_NAME,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        google_api_key=api_key,
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", "Rephrase the question using chat history if needed."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using the resume context.\n\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

    conversational_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    return conversational_chain


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    qa_chain = build_conversational_chain(PDF_PATH, GOOGLE_API_KEY)
    session_id = "user_session_1"

    while True:
        try:
            question = input("\nQuestion: ").strip()
            if question.lower() in ("exit", "quit"):
                break

            result = qa_chain.invoke(
                {"input": question},
                config={"configurable": {"session_id": session_id}},
            )

            print("\nAnswer:\n", result.get("answer", "No answer"))

        except KeyboardInterrupt:
            break
        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    main()
