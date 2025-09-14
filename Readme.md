📘 RAG Pipeline - Sigma Web Development Course

This project implements a Retrieval-Augmented Generation (RAG) pipeline for the Sigma Web Development Course.
It processes videos → audio → text → embeddings, and allows users to ask questions and get answers with timestamps from the course.


🔹 Steps to Run the Project
1. Install Dependencies

Make sure you have Python 3.10+ installed. Then install the required packages:
pip install openai pandas numpy scikit-learn joblib requests

Also install FFmpeg (for converting videos to audio):

Windows: Download FFmpeg
 and add to PATH.

Linux/Mac:

sudo apt install ffmpeg

2. Extract Audio from Videos

Convert all videos in the videos/ folder into .mp3 audio files inside audios/:

python extract_audio.py

3. Split Audio into Chunks

Large audio files are split into smaller chunks (e.g., 30–60 seconds) for better transcription.
The chunks are stored in the audio_chunks/ folder.

4. Transcribe Audio → Text (Whisper)

Use OpenAI Whisper to transcribe each audio chunk into text with timestamps:

python transcribe_audio.py


This saves JSON files in the jsons/ folder containing:

title, number (video number), text, start, end.

5. Merge JSON Chunks

Merge the per-chunk JSONs into one file per video:

python merge_jsons.py


Merged files are stored in merged_jsons/.

6. Create Embeddings

Generate embeddings for each video subtitle chunk using bge-m3 (via Ollama):

python create_embeddings.py


This saves all embeddings and metadata into embeddings.joblib.

7. Question Answering (RAG Retrieval)

Run the query script to ask questions:

python request_query.py


How it works:

Takes user input (question).

Creates an embedding for the question.

Computes cosine similarity with all stored embeddings.

Retrieves top 5 relevant chunks.

Builds a context-aware prompt.

Passes it to llama3.2 (or deepseek-r1) via Ollama.

Returns an answer with video number and timestamps.

Saves the final response in response.txt.

🔹 Workflow Summary

Videos → Audio

Audio → Chunks

Chunks → Transcription (Whisper)

JSONs → Merge per video

Text → Embeddings (bge-m3)

User Query → Embedding → Similarity Search

Top Chunks → Prompt → LLM (llama3.2/deepseek-r1)

Answer returned with timestamps ✅