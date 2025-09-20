import pandas as pd
import json
import os
from dotenv import load_dotenv
from config import EXCEL_PATH, PINECONE_INDEX_NAME, GOOGLE_API_KEY
from vectorstore.pinecone_store import init_pinecone, create_vectorstore
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()
CACHE_FILE = "inserted_ids.json"

def load_data():
    """
    Load Excel data and return texts and metadata
    """
    df = pd.read_excel(EXCEL_PATH)
    texts = []
    metadatas = []
    for _, row in df.iterrows():
        text = (
            f"Aishe Code: {row['Aishe Code']}. "
            f"Name: {row['Name']}. "
            f"State: {row['State']}. "
            f"District: {row['District']}. "
            f"Website: {row['Website']}. "
            f"Year of Establishment: {row['Year Of Establishment']}. "
            f"Location: {row['Location']}. "
            f"College Type: {row['College Type']}. "
            f"Management: {row['Manegement']}. "
            f"University Name: {row['University Name']}. "
            f"University Type: {row['University Type']}."
        )
        texts.append(text)
        metadatas.append({"aishe_code": row["Aishe Code"], "name": row["Name"]})
    return df, texts, metadatas

def load_cache():
    """
    Load existing AISHE codes from local JSON cache
    """
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r") as f:
            return set(json.load(f))
    return set()

def save_cache(existing_ids):
    """
    Save updated set of AISHE codes to local JSON cache
    """
    with open(CACHE_FILE, "w") as f:
        json.dump(list(existing_ids), f)

BATCH_SIZE = 100

def add_new_entries_to_vectorstore(df, texts, metadatas, vectorstore):
    """
    Add only new entries from Excel to Pinecone vectorstore in batches.
    Updates local cache after each successful batch for safety/resumability.
    """
    existing_ids = load_cache()
    new_texts, new_metadatas, new_ids = [], [], []

    for i, row in df.iterrows():
        aishe_code = row["Aishe Code"]
        if aishe_code not in existing_ids:
            new_texts.append(texts[i])
            new_metadatas.append(metadatas[i])
            new_ids.append(aishe_code)

    if new_texts:
        total_batches = (len(new_texts) + BATCH_SIZE - 1) // BATCH_SIZE
        for batch_num, i in enumerate(range(0, len(new_texts), BATCH_SIZE), start=1):
            batch_texts = new_texts[i:i+BATCH_SIZE]
            batch_meta = new_metadatas[i:i+BATCH_SIZE]
            batch_ids = new_ids[i:i+BATCH_SIZE]

            # Upsert batch to Pinecone
            vectorstore.add_texts(batch_texts, batch_meta)
            print(f"Upserted batch {batch_num}/{total_batches} with {len(batch_texts)} entries")

            # Incrementally update cache after each batch
            existing_ids.update(batch_ids)
            save_cache(existing_ids)

        print(f"Added {len(new_texts)} new entries in total.")
    else:
        print("No new entries to add. Pinecone is up to date.")


def interactive_query_loop(qa):
    """
    Runs an interactive console loop for querying the RAG system.
    """
    print("Enter your query (type 'exit' to quit):")
    while True:
        query = input(">> ")
        if query.lower() == "exit":
            break
        answer = qa.run(query)
        print("Answer:", answer)



def main():
    index = init_pinecone()
    vectorstore = create_vectorstore(index)

    df, texts, metadatas = load_data()

    add_new_entries_to_vectorstore(df, texts, metadatas, vectorstore)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        tempereture=0.0
    )
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever()
    )

    # Testing function
    # interactive_query_loop(qa)

if __name__ == "__main__":
    main()
