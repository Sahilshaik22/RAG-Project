import pandas as pd
import requests
import numpy as np
import ast
import joblib
from sklearn.metrics.pairwise import cosine_similarity
def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed",json={
        "model": "bge-m3",
        "input" : text_list
    })
    
    embedding = r.json()["embeddings"]
    return embedding


df = joblib.load("embeddings.joblib")

def interfernce(prompt):
    
    r = requests.post("http://localhost:11434/api/generate",json={
        "model": "llama3.2",
        "prompt" : prompt,
        "stream":False
    })
    response = r.json()
    return response
    
    



query_input_from_user = input("ask a question!:- ")
question_embedding = create_embeddings([query_input_from_user])[0]


#find similarites of others embeddings

similarites = cosine_similarity(np.vstack(df["embedding"].values),[question_embedding]).flatten()
top_results = 5
max_index = similarites.argsort()[::-1][0:top_results]
new_df = df.loc[max_index]
# print(new_df[["title","number","text"]])

prompt = f"""
You are an AI assistant helping students learn Web Development from the **Sigma Web Development Course**.

### Context
Below are video chunks containing subtitles.  
Each chunk has:
- **Title** (video title)  
- **Number** (video number in the course)  
- **Text** (spoken content)  
- **Start** (time in seconds when the content starts)  
- **End** (time in seconds when the content ends)  

{new_df[["title","number","text","start","end"]].to_json(orient = "records")}

### User Question
{query_input_from_user}

### Instructions
1. If the question is **related to the course**, answer by:  
   - Explaining the relevant concept **briefly and clearly**.  
   - Mentioning **which video number** explains it.  
   - Providing the **exact start and end time** (timestamps) where it is covered.  
   - Example format: *"This is explained in Video 5, from 120s to 180s. The teacher discusses HTML tags in detail."*

2. If the question is **not related to the course**, reply with:  
   *"I can only answer questions related to the Sigma Web Development course."*
"""

with open("prompt.txt","w") as f:
    f.write(prompt)
    
response = interfernce(prompt)["response"]
print(response)


with open("response.txt","w") as f:
    f.write(response)



# for index,item in new_df.iterrows():
#     print(index,item["title"],item["number"],item["text"],item["start"],item["end"])

