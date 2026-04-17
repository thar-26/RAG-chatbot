\# Chat with Any Document — RAG Chatbot



Reading a 187-page annual report is painful. This chatbot does it for you.

Ask plain English questions, get cited answers in under 3 seconds.



Built with LLaMA 3 + Groq (free) · LangChain · ChromaDB · Streamlit



\---



\## Run it



```bash

git clone https://github.com/thar-26/RAG-chatbot

cd RAG-chatbot

pip install -r requirements.txt

echo "GROQ\_API\_KEY=your-key" > .env

python ingest.py

streamlit run app.py

```

Free Groq API key at console.groq.com



\---



\## Use with your own PDF



Drop any PDF into the folder, open `ingest.py` and change:

```python

ingest\_pdf("your\_file.pdf")

```

Then delete the `chroma\_db` folder and run `python ingest.py` again.

Works with any report, research paper, contract or manual.



\---



\## Stack

LangChain · ChromaDB · Groq · LLaMA 3 · Streamlit

