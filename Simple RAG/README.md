# Symple Local Python RAG agent

No pip, SDK, LangChain, vector database server, API key, or embedding model because of network restrictions.
used the sample pdf from https://examplepdf.com/tests/rag/

## Requirements

- Python 3.10+.
- Ollama running locally at `127.0.0.1:11434`.
- An already installed **tool-capable** model. The default is `qwen3.5:4b`;
  use `--model` to select another model shown by `ollama list`.

## Run (PowerShell)

From this directory:

```powershell
ollama list
# If Ollama is not already running, start it in another terminal:
# ollama serve

python .\rag.py ask "Summarise the documents?"
python .\rag.py ask "What is the title of the paper about segmentation?" --model "qwen3.5:4b"
python .\rag.py ask "Who is the provider?" --documents ".\docs\contract-style.pdf"
```

To use another file or document collection:

```powershell
python .\rag.py ask "What is the backup retention policy?" --documents "C:\Knowledge" --model "qwen3.5:4b" --top-k 4 --max-steps 4
``
