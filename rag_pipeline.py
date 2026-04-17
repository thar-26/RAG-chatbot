from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

PROMPT_TEMPLATE = """You are a financial analyst assistant specializing in 
SEC filings and annual reports. Use the following context from NVIDIA's 
10-K filing to answer the question accurately.

Always:
- Cite specific numbers and figures when available
- Mention which section of the report your answer comes from
- If the answer is not in the context, say "This information is not covered"

Context:
{context}

Question: {question}

Answer (be specific and cite figures):"""

def load_qa_chain(persist_dir: str = "chroma_db"):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    retriever_chain = retriever
    return {"chain": chain, "retriever": retriever_chain}

def ask(chain_dict, question: str) -> dict:
    chain = chain_dict["chain"]
    retriever = chain_dict["retriever"]
    answer = chain.invoke(question)
    docs = retriever.invoke(question)
    sources = list(set([
        f"Page {doc.metadata.get('page', 0) + 1}"
        for doc in docs
    ]))
    return {
        "answer": answer,
        "sources": sources
    }