# Ollama Setup

Opti-Oignon uses [Ollama](https://ollama.com) as its primary inference
backend. This page covers installation, model selection, and configuration.


## Installing Ollama

### Linux

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### macOS

Download from [ollama.com/download](https://ollama.com/download) or use
Homebrew:

```bash
brew install ollama
```

### Verify installation

```bash
ollama --version
ollama serve   # Start the Ollama server
```

The Ollama API should be available at `http://localhost:11434`.


## Pulling models

Opti-Oignon works with any Ollama-compatible model. Pull at least one
model before starting:

```bash
# Small and fast (recommended for Minimal preset)
ollama pull llama3.2:3b

# Medium balanced model
ollama pull llama3.1:8b

# Larger model for Power preset
ollama pull llama3.1:70b

# Code-focused model
ollama pull codellama:13b
```

Check your available models:

```bash
ollama list
```

Once the app runs, the same is done from its interface: **Workshop > Models
and inference > Installed models** downloads a model by its name, shows how
far it is, updates it and deletes it.


## Model recommendations

| Preset | Recommended models | Min RAM |
|--------|--------------------|---------|
| Minimal | 1 small model (3B-7B) | 8 GB |
| Balanced | 2 models (7B-13B) | 16 GB |
| Power | 3+ models including 70B | 32+ GB |

Opti-Oignon's smart router automatically selects the best model for each
query based on capability profiles, context window size, and model health.
Having multiple models of different sizes enables cascading inference
(try a small fast model first, escalate to larger if quality is low).


## Configuration

Ollama's default bind address is `127.0.0.1:11434`. If you need to change
it, set the `OLLAMA_HOST` environment variable before starting Ollama:

```bash
export OLLAMA_HOST=127.0.0.1:11434
ollama serve
```

!!! warning "Security note"
    Opti-Oignon's **Bulbe mode** enforces that Ollama binds to localhost
    only. The network bind guard checks this at startup and blocks
    external-facing Ollama configurations. See
    [Bulbe Mode](../security/bulbe-mode.md).

Opti-Oignon detects your Ollama models automatically via the
`/api/tags` endpoint. No manual model configuration is needed in most
cases.


## GGUF files

A `.gguf` file runs in Opti-Oignon's own engine, built once with
`scripts/build_oo_engine.sh`; until then, or with `engine: "llama.cpp"` under
`llama_server` in `config/backends.yaml`, it runs through llama.cpp's own
server, `llama-server`. Both use the ggml libraries that Ollama installs.
Nothing is to be started by hand.

1. In **Workshop**, **Models and inference**, **Installed models**, paste the
   link to a `.gguf` file, such as one of Hugging Face's, and press
   **Download**. Or put a file you have in `~/models/gguf`.
2. The file is in the list with the other models, marked "GGUF file". Press
   **Use**, or choose it in a chat.
3. The first message loads it. One file is in memory at a time: another one
   takes its place, and it leaves after 30 minutes without a request.

`llama-server` is the one on the PATH, else the one Ollama installs beside
itself. The folders are in `config/backends.yaml` under `llama_cpp`
(`model_dirs`), the program, the context (8192 tokens) and the idle time
under `llama_server`. How a model is laid out between the graphics card and
the memory can be set by file in `config/placement.yaml`: the own engine reads
its `n_gpu_layers` alone, `llama-server` all of it.

The server writes words ahead and lets the model check them, several at a time:
those it repeats from its context, as when it gives a corrected file back, and
those a file made for it guesses. The text is the model's own, sooner. Ollama
does not do it. To run a model you have in Ollama this way, name it in
`config/backends.yaml` and start the application again; the file stays where it
is, and Ollama lets go of it while it runs here. Its settings and its system
words are kept; the conversation is laid out as the file says, which may differ
from the layout Ollama gives it. A model made of several files, or that opens on
messages of its own, stays with Ollama, and so does every model where only
pinned files run (Bulbe): Ollama checks its own there.

```yaml
per_model_overrides:
  "qwen3:32b": "llama_server"
```

A model of several files (`-00001-of-00003.gguf`) must have all of them in
the folder, and is listed once, by the first; the link downloads one file at a time.
The own engine reads images when the file made for it (`mmproj`) is beside the
model; `llama-server` does not here. The automatic choice of a model does not
pick a GGUF file: it is used when it is chosen. In Bulbe mode a file runs only if its
digest is in the provenance manifest, as any model.


## Troubleshooting

**Ollama not starting:** Check if another process is using port 11434.
Kill it with `lsof -i :11434` and retry.

**Model download stuck:** Ollama downloads can be large (several GB).
Check your disk space and internet connection. Resume interrupted
downloads by running the `pull` command again.

**GPU not detected:** Ollama uses GPU acceleration automatically when
available (NVIDIA CUDA, Apple Metal). Check `ollama run <model>` output
for GPU info. For NVIDIA, ensure CUDA drivers are installed.
