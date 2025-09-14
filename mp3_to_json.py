import os
import openai
import json

openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    raise RuntimeError("OPENAI_API_KEY not set. Restart terminal/IDE after setx.")

os.makedirs("jsons", exist_ok=True)

audio_chunks = sorted(os.listdir("audio_chunks"))

for small_chunk in audio_chunks:
    number = small_chunk.split(" _")[1].split("_chunk")[0]
    title = small_chunk.split(" _")[0]
    chunk_name = small_chunk.split(".")[0]

    with open(f"audio_chunks/{small_chunk}", "rb") as f:
        response = openai.audio.translations.create(
            model="whisper-1",
            file=f,
            response_format="verbose_json"
        )

    response_dict = response.to_dict()

    chunks = [
        {"number": number, "title": title, "start": s["start"], "end": s["end"], "text": s["text"]}
        for s in response_dict.get("segments", [])
    ]

    chunks_with_metaData = {"chunks": chunks, "text": response_dict.get("text", "")}

    with open(f"jsons/{chunk_name}.json", "w", encoding="utf-8") as f:
        json.dump(chunks_with_metaData, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved JSON for {chunk_name}")






    


