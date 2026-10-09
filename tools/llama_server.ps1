# Serves a GGUF model with llama.cpp's llama-server for penumbra's ServerBackend (configs with "server").
# For MoE models bigger than the 8 GB GPU: --fit keeps as many expert layers on the GPU as fit while leaving
# $MarginMiB of VRAM free, and maps the other experts from the GGUF into CPU RAM. Close large programs first:
# the CPU experts of Qwen3.6-35B-A3B need about 14 GB of free RAM, or Windows pages them from disk.
#   powershell -File tools\llama_server.ps1                      # Qwen3.6-35B-A3B, http://127.0.0.1:8080
#   powershell -File tools\llama_server.ps1 -Model D:\llm\models\other.gguf -Port 8081
param([string]$Model = "D:\llm\models\Qwen3.6-35B-A3B-Q4_K_M.gguf",
      [string]$Bin = "D:\llm\llama.cpp\bin",      # llama.cpp build b11396, CUDA 12.4 (experiments/03_moe_offload)
      [int]$Port = 8080, [int]$Ctx = 4096, [int]$MarginMiB = 1500, [int]$Threads = 16)
& "$Bin\llama-server.exe" -m $Model -c $Ctx -np 1 -fa on -t $Threads -fit on -fitt $MarginMiB --host 127.0.0.1 --port $Port
