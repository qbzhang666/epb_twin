# Running the agent with a local open-weight model

The tools talk to any server that offers OpenAI-compatible chat with tool calls. With a model served on your own
workstation, the record, the tools and the model all stay inside your network.

## 1. Size the machine

One trial makes two to four tool calls of about 3000 to 3500 input tokens each and about 300 output tokens (measured
over the Claude API runs of the paper). A 16k-token context is enough; memory is set by the model weights.
Approximate figures for 4-bit quantised models (rules of thumb, not measurements):

| Model size | Memory for weights and cache | Suitable hardware |
|---|---|---|
| 7-9 B dense | about 6-8 GB | 8-12 GB GPU; basic tasks only, multi-step tool use is weak |
| 12-15 B dense | about 10-12 GB | 12-16 GB GPU |
| 25-32 B dense | about 18-22 GB | 24 GB GPU, or 32 GB or more of unified memory |
| 25-35 B mixture of experts, 3-4 B active | about 17-20 GB | as above; also usable with a smaller GPU plus system memory |
| 70 B dense | about 40-45 GB | 48 GB GPU or two 24 GB GPUs |

Choose a model whose documentation states support for tool (function) calls, and measure its speed first: below about
8 tokens per second a run of 60 trials takes many hours.

## 2. Deploy with Ollama

1. Install Ollama (https://ollama.com) on the machine with the GPU and pull a model with tool support:
   `ollama pull qwen3.6:27b`. Note the model digest from `ollama list` and report it with the scores.
2. Check speed and placement: `ollama run qwen3.6:27b --verbose "hello"` (evaluation rate), `ollama ps` (GPU share).
3. If epb_twin runs on another computer, let the server listen on the network: set `OLLAMA_HOST=0.0.0.0`, restart
   Ollama and allow TCP port 11434. Keep the model loaded with `OLLAMA_KEEP_ALIVE=24h`.
4. On the computer that holds the record:

   ```
   curl http://<host>:11434/api/tags
   python -m epb_twin bench --project project.yaml --set basic --k 10 \
          --agent openai --model qwen3.6:27b --base-url http://<host>:11434/v1
   ```

5. vLLM, LM Studio and the llama.cpp server work the same way through `--base-url`. MCP clients can use the tools
   with `python -m epb_twin mcp --project project.yaml`.

## 3. Notes

- Do not copy the record to the model's machine; only the server address is needed.
- Fix the temperature and the model digest for any comparison you report.
- A model that writes tool calls into its text instead of the tool-call field fails every trial; check the server's
  chat template.
