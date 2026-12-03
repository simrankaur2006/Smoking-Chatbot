
import os
from dotenv import load_dotenv

from langchain_huggingface import (
    HuggingFaceEndpoint,
    ChatHuggingFace,
    HuggingFaceEmbeddings
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS

load_dotenv()

HF_TOKEN = os.environ.get("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found")

DB_FAISS_PATH = "vectorstore/db_faiss"
HUGGINGFACE_REPO_ID = "Qwen/Qwen3-8B"


def build_qa_chain():

    endpoint = HuggingFaceEndpoint(
        repo_id=HUGGINGFACE_REPO_ID,
        huggingfacehub_api_token=HF_TOKEN,
        provider="auto",
        temperature=0.5,
        max_new_tokens=1024,
    )

    llm = ChatHuggingFace(llm=endpoint)

    prompt = ChatPromptTemplate.from_template("""
You are a supportive addiction recovery assistant.

Use the provided context to answer the user's question.

Guidelines:
- Provide supportive and empathetic responses.
- Offer safe and practical coping strategies.
- Encourage positive progress.
- Do not provide medical diagnosis.
- Do not recommend medication dosages.
- Encourage professional medical support when needed.
- For emergencies, advise seeking immediate medical help.
- If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{question}
""")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    def format_docs(docs):
        return "\n\n".join(
            doc.page_content for doc in docs
        )

    qa_chain = (
        {
            "context": retriever | format_docs,
            "question": lambda x: x,
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return qa_chain
