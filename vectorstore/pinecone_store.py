import os
from dotenv import load_dotenv
import pinecone
from langchain.vectorstores import Pinecone as LangchainPinecone
from langchain.vectorstores import PineconeVectorStore
from embeddings.gemini_embeddings import GeminiEmbeddings
from config import PINECONE_API_KEY, PINECONE_ENV, PINECONE_INDEX_NAME

load_dotenv()



# def init_pinecone(dimension=4096):
#     """
#     Initialize Pinecone and create the index if it doesn't exist
#     """
#     if PINECONE_INDEX_NAME not in pinecone.list_indexes(api_key=PINECONE_API_KEY, environment=PINECONE_ENV):
#         pinecone.create_index(
#             name=PINECONE_INDEX_NAME,
#             dimension=dimension,
#             metric="cosine",
#             api_key=PINECONE_API_KEY,
#             environment=PINECONE_ENV
#         )

#     index = pinecone.Index(
#         name=PINECONE_INDEX_NAME,
#         api_key=PINECONE_API_KEY,
#         environment=PINECONE_ENV
#     )
#     return index

# def create_vectorstore(index, embedding_field="description"):
#     """
#     Initialize LangChain Pinecone vectorstore with Gemini embeddings
#     """
#     embeddings = GeminiEmbeddings()
#     return LangchainPinecone(index=index, embedding_function=embeddings.embed_query, text_key=embedding_field)
