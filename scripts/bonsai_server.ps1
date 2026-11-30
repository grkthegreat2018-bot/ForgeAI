# Bonsai llama-server launch with fast-kernel env switches (Blackwell set).
# Env vars verified present in released ggml-cuda.dll/llama.dll binaries.
# Documented on Blackwell (5090/PRO6000): +25-39% prefill, minor decode gain.
$env:GGML_CUDA_FWHT_MMQ = "1"
$env:GGML_CUDA_FWHT_MMQ_GLU = "1"
$env:GGML_CUDA_GDN_L8P = "1"
$env:GGML_CUDA_ARN_PRE = "1"
$env:LLAMA_MTP_PREFILL_LEAN = "1"
# NOTE: GGML_CUDA_PTQ1_J128 is H100/H200-only per preset docs — do not set.
& D:\windsurf\llama-prism\llama-server.exe `
  -m D:\models\bonsai25\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf `
  -ngl 99 -fa on -c 16384 -np 4 `
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1 `
  --port 8399
