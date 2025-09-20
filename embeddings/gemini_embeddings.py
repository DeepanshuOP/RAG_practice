import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import UnstructuredExcelLoader
# from config import GOOGLE_API_KEY
load_dotenv()

excel_file_path = "data/College_list.xlsx"
loader = UnstructuredExcelLoader(file_path=excel_file_path)
docs = loader.load()


embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-text-embedding-3-large",
    # google_api_key=GOOGLE_API_KEY
)

# class GeminiEmbeddings(GoogleGenerativeAIEmbeddings):
#     def embed_query(self, text: str) -> list[float]:
#         return super().embed_query(text)

#     def embed_documents(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
#         """
#         Embed documents in batches to handle large datasets
#         """
#         all_embeddings = []
#         for i in range(0, len(texts), batch_size):
#             batch = texts[i:i+batch_size]
#             emb = super().embed_documents(batch)
#             all_embeddings.extend(emb)
#         return all_embeddings



# ## REF ##
# # from langchain_google_genai import GoogleGenerativeAIEmbeddings
# # from config import GOOGLE_API_KEY


# # embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-model", google_api_key=GOOGLE_API_KEY)

# # class GeminiEmbeddings(GoogleGenerativeAIEmbeddings):
# #     def embed_query(self, text: str) -> list[float]:
# #         return super().embed_query(text)

# #     def embed_documents(self, texts: list[str]) -> list[list[float]]:
# #         return super().embed_documents(texts)
