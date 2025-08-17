# pip install weaviate-client langchain langchain-community langchain-openai pypdf
# https://console.weaviate.cloud
#  step 1 python -m venv .venv
# step 2 .venv\Scripts\Activate.ps1


# Connect to Weaviate (v4 style with API Key)
import weaviate
import os
import fitz
from openai import OpenAI
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


from weaviate.classes.init import Auth
from weaviate.classes.config import Property,DataType

with open(r"D:\desktop\weaviate_api_key.txt","r") as file:
    WEAVIATE_API_KEY = file.read().strip()

WEAVIATE_URL = "https://zpcfxw55tcqw16tjd69awa.c0.asia-southeast1.gcp.weaviate.cloud"

with open(r"D:\desktop\Key_GEN_AI.txt","r") as f:
    OPENAI_API_KEY = f.read().strip()

client = weaviate.connect_to_weaviate_cloud(
    cluster_url=WEAVIATE_URL,
    auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
)

print("Connected to Weaviate!")


# Create Schema for PDFs
from weaviate.classes.config import Configure

if not client.collections.exists("Document"):
    client.collections.create(
        name="Document",
        properties=[
            Property(name="text", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.STRING),
        ],
        vector_config=Configure.Vectorizer.text2vec_openai(
            api_key=OPENAI_API_KEY  #  Required for OpenAI
        ),
    )
    print("Collection 'Document' created!")
else:
    print("Collection 'Document' already exists.")


# Load and Chunk PDF

#  Use PyPDFLoader from LangChain:

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

loader = PyPDFLoader(r"D:\desktop\Day 24_Weaviate_RAG_with PDFs\pdfs\speech.pdf")
pages = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = splitter.split_documents(pages)

print(f"Total chunks: {len(docs)}")


# Insert Data into Weaviate

# Insert Data into Weaviate
with client.batch.dynamic() as batch:   # use dynamic batching
    for doc in docs:
        batch.add_object(
            properties={
            "text": doc.page_content,   # fixed name
            "source": doc.metadata.get("source", "PDF")
            },
            collection="Document"
        )

print("PDF chunks inserted into Weaviate")



# Build Retriever + RAG Pipeline

from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_community.vectorstores import Weaviate

from langchain.chains import RetrievalQA
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0,api_key=OPENAI_API_KEY)

# Ask Questions
from weaviate import connect_to_weaviate_cloud
from langchain_weaviate import WeaviateVectorStore
embeddings = OpenAIEmbeddings(model="text-embedding-3-small",api_key=OPENAI_API_KEY)

vectorstore = WeaviateVectorStore(client,index_name="Document", text_key="text", embedding=embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})


qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)


query = "What is summary of pdf?"
response = qa_chain.invoke(query)

print("Answer:", response["result"])


query = "What motion was being discussed in the Lok Sabha?"
response = qa_chain.invoke(query)

print("Answer:", response["result"])

query = "Which government schemes were praised for eradicating poverty and improving health outcomes (e.g., Jal Jeevan Mission, Swachh Bharat, DBT)?"
response = qa_chain.invoke(query)

print("Answer:", response["result"])


query = "Which region did the PM emphasize as the government’s first priority for development?"
response = qa_chain.invoke(query)

print("Answer:", response["result"])

query = "How did the PM describe India’s resilience in the global context (“India does not bend, does not tire”)?"
response = qa_chain.invoke(query)

print("Answer:", response["result"])
# Close connection at the end
client.close()