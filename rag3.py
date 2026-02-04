import os
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
 
# Azure AI Search vector store integration (langchain community)
from langchain_community.vectorstores import AzureSearch
 
 
# ---- config ----
PDF_PATH = r"xxxxxxxxxxxxxxxxxxxxxxxxxxx.pdf"

 
AZURE_OPENAI_ENDPOINT = "https://xzxxxxxxxxxxxxxxxxxxxxxxxxxxx.azure.com/"
AZURE_OPENAI_KEY = ""
AZURE_OPENAI_API_VERSION = "2024-02-01"
CHAT_DEPLOYMENT =""
EMBED_DEPLOYMENT =""
 
# Azure AI Search
AZURE_SEARCH_ENDPOINT = "https://xxxxxxxxxxxxxx.search.windows.net"
AZURE_SEARCH_KEY = ""
AZURE_SEARCH_INDEX ="" 

 
# ---- azure llm + embeddings ----
llm = AzureChatOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_deployment=CHAT_DEPLOYMENT,
    temperature=1.0
)
 
emb = AzureOpenAIEmbeddings(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_deployment=EMBED_DEPLOYMENT
)
 
# ---- load pdf -> split ----
docs = PyPDFLoader(PDF_PATH).load()
splits = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)
 
# ---- Azure AI Search vector store ----
# IMPORTANT:
# - If index does not exist or schema mismatch, you'll need to create it correctly.
# - If index exists and matches LangChain expected fields, you can upload documents like below.
 
vector_store = AzureSearch(
    azure_search_endpoint=AZURE_SEARCH_ENDPOINT,
    azure_search_key=AZURE_SEARCH_KEY,
    index_name=AZURE_SEARCH_INDEX,
    embedding_function=emb.embed_query
)
 
# ---- Upload docs to Azure AI Search (run once; comment out later if already indexed) ----
vector_store.add_documents(splits)
 
# ---- Ask question (RAG) ----
q = input("Enter your question: ").strip()
 
retrieved_docs = vector_store.similarity_search(q, k=4)
ctx = "\n\n".join(d.page_content for d in retrieved_docs)
 
prompt = f"""You are a helpful assistant.
Use ONLY the given context to answer.
If the answer is not in the context, reply exactly: "I don't know."
 
Context:
{ctx}
 
Question:
{q}
 
Answer:
"""
 
ans = llm.invoke(prompt)
print("\n--- ANSWER ---")
print(ans.content)
 
print("\n--- SOURCES ---")
for i, d in enumerate(retrieved_docs, 1):
    print(f"[{i}] {d.metadata}")
 