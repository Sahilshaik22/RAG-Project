import json
import os
from openai import OpenAI
import pandas as pd
import requests
import joblib
client = OpenAI()


def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed",json={
        "model": "bge-m3",
        "input" : text_list
    })
    
    embedding = r.json()["embeddings"]
    return embedding




json_files = os.listdir("merged_jsons")

mydict = []
chunk_id = 1
for json_file in json_files:
    with open(f"merged_jsons/{json_file}","r",encoding="utf-8", errors="ignore") as f:
        content = json.load(f)
    print(f"Creating embedding is started for {json_file}")
    embeddings = create_embeddings([c["text"] for c in content["chunks"]])
    
    for i,chunk in enumerate(content["chunks"]):
        chunk["chunk_ID"] = chunk_id
        chunk["embedding"] = embeddings[i]
        chunk_id += 1
        mydict.append(chunk)




df = pd.DataFrame.from_records(mydict)
joblib.dump(df,"embeddings.joblib")
print("embedding created successfully")