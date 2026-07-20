#!/usr/bin/env python3
"""
rag.py -- Ask questions about any YouTube video using RAG.

Pipeline:
  1. Paste a YouTube URL -> fetch its transcript (captions, not audio).
  2. Chunk the transcript text and embed it with a local HuggingFace model.
  3. Build a hybrid retriever (BM25 keyword search + FAISS vector search).
  4. Answer questions using a local Ollama model, grounded only in the
     retrieved transcript context.

Setup:
    pip install -r requirements.txt
    ollama pull llama3.2        # or any chat model you have locally
    ollama serve                # make sure the Ollama server is running

Run:
    python rag.py
"""

import re
import sys

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

load_dotenv()  # loads a .env file if you have one (not required for this script)

# ---------------------------------------------------------------------------
# Config -- tweak to taste
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
OLLAMA_MODEL = "llama3.2"          # must match a model you've `ollama pull`ed
TRANSCRIPT_LANGUAGES = ["en", "hi"]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 3
HYBRID_WEIGHTS = [0.5, 0.5]         # [bm25_weight, dense_weight]


# ---------------------------------------------------------------------------
# 1. YouTube URL -> transcript
# ---------------------------------------------------------------------------
def extract_video_id(url: str) -> str:
    """Pull the 11-character video ID out of common YouTube URL shapes
    (watch, youtu.be, shorts, embed) or accept a bare video ID."""
    patterns = [
        r"(?:v=|/embed/|/shorts/|youtu\.be/)([A-Za-z0-9_-]{11})",
        r"^([A-Za-z0-9_-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, url.strip())
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract a video ID from: {url!r}")


def fetch_transcript(video_id: str, languages=None):
    """Fetch the transcript, preferring the given languages, with a graceful
    fallback to whatever caption track is actually available."""
    languages = languages or TRANSCRIPT_LANGUAGES
    api = YouTubeTranscriptApi()
    try:
        return api.fetch(video_id, languages=languages)
    except NoTranscriptFound:
        transcript_list = api.list(video_id)
        fallback = next(iter(transcript_list), None)
        if fallback is None:
            raise RuntimeError("No captions are available for this video in any language.")
        print(f"No transcript in {languages}; using '{fallback.language_code}' instead.")
        return fallback.fetch()
    except TranscriptsDisabled:
        raise RuntimeError("Captions are disabled for this video.")
    except VideoUnavailable:
        raise RuntimeError("This video is private, deleted, or unavailable.")


def build_documents(transcript, video_id: str) -> list[Document]:
    """Collapse the transcript into a single Document for chunking.
    (Per-line timestamps are dropped from the embedded text on purpose --
    mixing "[12.3s]" markers into the text hurts embedding quality -- but
    the video_id is kept as metadata so answers can be traced back to it.)"""
    full_text = " ".join(item.text for item in transcript)
    return [Document(page_content=full_text, metadata={"video_id": video_id})]


# ---------------------------------------------------------------------------
# 2 & 3. Chunk, embed, and build the hybrid retriever
# ---------------------------------------------------------------------------
def build_hybrid_retriever(documents: list[Document]) -> EnsembleRetriever:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    print(f"Split transcript into {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
    dense_retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": RETRIEVER_K}
    )

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = RETRIEVER_K

    return EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever], weights=HYBRID_WEIGHTS
    )


# ---------------------------------------------------------------------------
# 4. Prompt + RAG chain
# ---------------------------------------------------------------------------
PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful AI assistant that answers questions about a YouTube video.

Answer the user's question ONLY using the provided context from the video transcript.
If the answer is not found in the context, reply exactly:
"I couldn't find that information in the video."

Context:
{context}

Question:
{question}

Answer:"""
)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever: EnsembleRetriever, model_name: str = OLLAMA_MODEL):
    llm = ChatOllama(model=model_name, temperature=0.3)
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


def check_ollama_model(model_name: str) -> None:
    """Best-effort warning if the requested model hasn't been pulled yet.
    Never blocks the script -- if the check itself fails, just move on."""
    try:
        import ollama

        available = {m.model.split(":")[0] for m in ollama.list().models}
        if model_name.split(":")[0] not in available:
            print(
                f"Warning: '{model_name}' isn't in `ollama list`. "
                f"Run `ollama pull {model_name}` first if the chain fails below."
            )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    url = input("Enter YouTube URL: ").strip()
    try:
        video_id = extract_video_id(url)
    except ValueError as e:
        print(e)
        sys.exit(1)
    print(f"Video ID: {video_id}")

    try:
        transcript = fetch_transcript(video_id)
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    documents = build_documents(transcript, video_id)
    retriever = build_hybrid_retriever(documents)

    check_ollama_model(OLLAMA_MODEL)
    rag_chain = build_rag_chain(retriever)

    print("\nReady! Ask questions about the video (type 'exit' to quit).\n")
    while True:
        question = input("Ask a question: ").strip()
        if question.lower() in ("exit", "quit", ""):
            break
        try:
            answer = rag_chain.invoke(question)
        except Exception as e:
            print(f"Error generating answer: {e}")
            continue
        print(f"\n{answer}\n")


if __name__ == "__main__":
    main()
