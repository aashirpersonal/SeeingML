llama-server -m ./model.gguf -c 4096 --parallel 1 -ngl all \\
  --device CUDA0,CUDA1 --split-mode layer --tensor-split 5,1
