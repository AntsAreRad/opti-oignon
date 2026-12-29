# Opti-Oignon

**Local-first AI inference platform with defense-in-depth security.**

Opti-Oignon sits between you and [Ollama](https://ollama.com) (or llama.cpp),
adding smart routing, multi-model consensus, RAG-powered projects, an
autonomous coding agent, and a layered security architecture -- all running
locally on your hardware.

## Key features

- **Smart routing** -- ML-based model selection with cascading inference and
  speculative generation
- **RAG projects** -- retrieval from an encrypted vector store, with prompt injection defense
- **Coding agent** -- sandboxed autonomous code execution with self-correction
- **Plugin ecosystem** -- hook-based architecture with subprocess isolation
- **Security by default** -- six defense layers, 2FA (WebAuthn + TOTP),
  AES-256-GCM encryption, post-quantum signatures, multi-user RBAC
- **Bulbe mode** -- maximum security with localhost-only socket binding
- **Red team engine** -- LLM-powered automated security auditing with
  scheduled runs and regression detection
- **Palettes** -- day, night, Nord and high contrast, and one of your own made
  from four colours; every pair of text and ground the design lists, and every
  one a component sets together, checked against WCAG AA by a static census
  (the browser's rendering is checked on the machine); "Match system" follows the system's light or dark setting
  and its contrast setting
- **Keyboard shortcuts** -- 6 default bindings, customizable, cheat sheet overlay
- **Streaming** -- SSE backpressure, connection pooling, chunked RAG transfer
- **CI/CD** -- GitHub Actions pipeline with release signing and Docker support
- **Full CLI** -- `oo` command-line companion for terminal workflows

## Quick start

```bash
# Clone and install
git clone https://github.com/AntsAreRad/opti-oignon.git
cd opti-oignon
pip install -e ".[dev]"

# Start the backend and the frontend; with a key file wrapped under a
# passphrase, the launcher asks for it before it starts the backend
python -m opti_oignon
```

See [Installation](getting-started/installation.md) for detailed instructions.

## Architecture at a glance

```mermaid
graph TB
    subgraph Frontend["Frontend (SvelteKit + Tailwind)"]
        UI[Chats / Preferences / Workshop]
    end

    subgraph Backend["Backend (FastAPI)"]
        API[REST API]
        AE[Agentic Executor]
        SR[Smart Router]

        subgraph Intelligence
            COT[Chain-of-Thought]
            CON[Consensus]
            CAS[Cascading]
        end

        subgraph Security
            AM[Auth Middleware]
            SB[Sandbox Manager]
            ENC[Encryption]
            RT[Red Team Engine]
        end
    end

    subgraph Inference["Inference Layer"]
        OL[Ollama]
        LC[llama.cpp]
    end

    UI --> API
    API --> AE
    AE --> SR
    SR --> Intelligence
    Intelligence --> Inference
    API --> Security
```

## Project status

Opti-Oignon is under active development. Current version: **v3.3.0**.

| Metric | Value |
|--------|-------|
| Backend modules | ~255 |
| Svelte components | ~137 |
| API endpoints | 598 |
| Tests | 9,000+ |

## License

Opti-Oignon is open source. See the repository for license details.
