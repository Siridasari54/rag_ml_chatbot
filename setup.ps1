# DeepLens — Windows Setup Script
# Run in PowerShell:  .\setup.ps1
# If you get "execution policy" error, first run:
#   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

Write-Host "=== DeepLens Environment Setup ===" -ForegroundColor Cyan

# 1. Core framework
pip install "streamlit>=1.32.0"

# 2. LangChain stack
pip install `
  "langchain>=0.2.0" `
  "langchain-community>=0.2.0" `
  "langchain-groq>=0.1.6" `
  "langchain-huggingface>=0.0.3" `
  "langchain-text-splitters>=0.2.0"

# 3. Embeddings & vector search
pip install "sentence-transformers>=3.0.0" "faiss-cpu>=1.7.4"

# 4. PDF / DOCX extraction
#    Docling is large (~1 GB). If it fails or is too slow, comment it out —
#    pypdf is the automatic fallback in your code.
pip install "docling>=2.0.0"
if ($LASTEXITCODE -ne 0) {
    Write-Host "⚠️  Docling install failed — pypdf fallback will be used" -ForegroundColor Yellow
}
pip install "pypdf>=4.0.0" "pdfplumber>=0.11.0" "docx2txt>=0.8"

# 5. Sparse retrieval
pip install "rank-bm25>=0.2.2" "nltk>=3.8.1"

# 6. LLM provider
pip install "groq>=0.9.0"

# 7. Token counting + utilities
pip install "tiktoken>=0.7.0" "python-dotenv>=1.0.0" "numpy>=1.26.0"

# 8. Download NLTK corpora (stopwords + punkt tokenizer data files)
Write-Host ""
Write-Host "=== Downloading NLTK data ===" -ForegroundColor Cyan
python -c @"
import nltk, ssl
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except:
    pass
for r in ['stopwords', 'punkt', 'punkt_tab']:
    try:
        nltk.download(r, quiet=False)
        print(f'  OK: {r}')
    except Exception as e:
        print(f'  FAILED: {r} -> {e}')
"@

Write-Host ""
Write-Host "=== Setup complete! ===" -ForegroundColor Green
Write-Host "Next step: streamlit run app.py" -ForegroundColor Green