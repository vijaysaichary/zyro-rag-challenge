import os
import math
import re
from collections import Counter
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")

st.set_page_config(page_title="Zyro Dynamics HR Help Desk", page_icon="💬")
st.title("Zyro Dynamics HR Help Desk")
st.caption("Ask a question about the company’s HR policies.")


def _terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "can", "do", "for",
        "get", "how", "i", "in", "is", "it", "me", "many", "much", "of",
        "on", "or", "our", "the", "this", "to", "we", "what", "when",
        "where", "which", "who", "with", "you", "your",
    }
    normalized = []
    for word in words:
        if len(word) > 3 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if len(word) > 1 and word not in stop_words:
            normalized.append(word)
    return normalized


class LocalPolicyRetriever:
    """Small BM25-style search over policy text; it requires no model download."""

    def __init__(self, documents: list[Document], limit: int = 4):
        self.documents = documents
        self.limit = limit
        self.tokens = [_terms(document.page_content) for document in documents]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        self.document_frequency = Counter(
            term for tokens in self.tokens for term in set(tokens)
        )

    def invoke(self, query: str) -> list[Document]:
        query_terms = set(_terms(query))
        if not query_terms:
            return []

        total_documents = len(self.documents)
        scored = []
        for index, tokens in enumerate(self.tokens):
            frequencies = Counter(tokens)
            length = self.lengths[index]
            score = 0.0
            for term in query_terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                document_frequency = self.document_frequency[term]
                inverse_frequency = math.log(
                    1 + (total_documents - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + 1.5 * (
                    1 - 0.75 + 0.75 * length / max(self.average_length, 1)
                )
                score += inverse_frequency * frequency * 2.5 / denominator
            if score > 0:
                scored.append((score, index))

        scored.sort(reverse=True)
        return [self.documents[index] for _, index in scored[: self.limit]]


@st.cache_resource(show_spinner=False)
def load_retriever():
    """Read and index the local policy PDFs once per app process."""
    pdf_paths = sorted(APP_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No policy PDFs found in {APP_DIR}")

    documents = []
    for pdf_path in pdf_paths:
        documents.extend(PyPDFLoader(str(pdf_path)).load())

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    ).split_documents(documents)
    if not chunks:
        raise ValueError("The policy PDFs did not contain any readable text.")

    return LocalPolicyRetriever(chunks)


def get_groq_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


def answer_question(api_key: str, context: str, question: str) -> str:
    """Call Groq with a short-lived SDK client, never a cached HTTP client."""
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    with Groq(api_key=api_key, timeout=60.0) as client:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the Zyro Dynamics HR assistant. Answer using "
                        "only the provided HR policy context. If it does not "
                        "contain the answer, say you could not find it in the "
                        "available policies. Be concise and cite the policy "
                        "name when it appears in the context.\n\n"
                        f"HR policy context:\n{context}"
                    ),
                },
                {"role": "user", "content": question},
            ],
            max_completion_tokens=700,
        )
    return response.choices[0].message.content or "I could not generate an answer."

question = st.text_input("Ask an HR question")

if question.strip():
    api_key = get_groq_api_key()
    if not api_key:
        st.error(
            "GROQ_API_KEY is missing. Add it to the local .env file or "
            "configure it in the app's Streamlit secrets."
        )
        st.stop()

    try:
        with st.spinner("Loading HR policies…"):
            retriever = load_retriever()
        with st.spinner("Finding an answer…"):
            docs = retriever.invoke(question.strip())
            context = "\n\n".join(doc.page_content for doc in docs)
            answer = answer_question(api_key, context, question.strip())
        st.write(answer)
    except Exception as exc:
        st.error(f"Could not answer the question ({type(exc).__name__}): {exc}")
else:
    with st.spinner("Preparing the policy search index…"):
        try:
            load_retriever()
        except Exception as exc:
            st.error(f"Could not load HR policies: {exc}")
