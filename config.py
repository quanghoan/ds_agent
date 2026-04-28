"""
config.py — Cấu hình ML Agent
"""

# ─── LLM Backend ──────────────────────────────────────────────────────────────
# Thứ tự ưu tiên: ollama (local free) -> groq (free tier) -> huggingface (free)
LLM_BACKEND = "ollama"          # "ollama" | "groq" | "huggingface"

# Ollama (local — hoàn toàn free, cần cài Ollama: https://ollama.com)
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL    = "llama3.2"    # hoặc: mistral, qwen2.5, deepseek-r1

# Groq (free tier: 14,400 req/day — đăng ký tại console.groq.com)
GROQ_API_KEY  = ""              # set biến môi trường GROQ_API_KEY
GROQ_MODEL    = "llama-3.3-70b-versatile"  # hoặc: mixtral-8x7b-32768

# HuggingFace (free inference API)
HF_API_KEY    = ""              # set biến môi trường HF_API_KEY
HF_MODEL      = "mistralai/Mistral-7B-Instruct-v0.3"

# ─── Agent ────────────────────────────────────────────────────────────────────
MAX_ITERATIONS   = 20           # Số vòng lặp tối đa của agent
MAX_TOKENS       = 4096
TEMPERATURE      = 0.1          # Thấp để output ổn định, deterministic
VERBOSE          = True         # In reasoning của agent

# ─── ML Pipeline ──────────────────────────────────────────────────────────────
RANDOM_STATE     = 42
N_CV_FOLDS       = 5
TEST_SIZE        = 0.20
N_OPTUNA_TRIALS  = 50
OUTPUT_DIR       = "outputs"    # Thư mục lưu plots, models, reports
