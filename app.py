# app.py
import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import RetrievalQA
from retriever import create_vector_db
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="RAG Assistant", page_icon="💬")
st.title("🧠 RAG-Based AI Assistant")

# Initialize vector DB
if not os.path.exists("chroma_db"):
    st.info("Creating vector database...")
    create_vector_db()

embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
vector_db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
retriever = vector_db.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

query = st.text_input("Ask your question about the documents:")
if st.button("Get Answer"):
    if query:
        with st.spinner("Thinking..."):
            answer = qa_chain.run(query)
            st.write("**Answer:**", answer)
