# First Run

## Onboarding overlay

When you open Opti-Oignon for the first time, the **onboarding overlay**
appears automatically. It performs three steps:

1. **Model scan** -- detects all models available in your local Ollama
   instance and displays their sizes and capabilities
2. **Preset recommendation** -- based on your available models and system
   resources, recommends one of three presets:
   - **Minimal** -- lightweight, single small model, no consensus or
     cascading; best for machines with limited RAM
   - **Balanced** -- two models with smart routing, chain-of-thought
     enabled; good default for most setups
   - **Power** -- all available models, consensus voting, cascading
     inference, speculative generation; requires 16+ GB RAM
3. **One-click apply** -- selecting a preset configures all YAML files
   at once (routing, pipelines, security, plugins)

**Skip**, Escape and the close button set the dialog aside for good: it comes
back only after "Reset onboarding" (Workshop > Backup > Configuration). Without
a preset, the chat works at once: "Automatic" takes the models your settings
name, and when none of them is installed, the first installed model that can
write an answer.

You can change your preset later in **Workshop > Models and inference >
System preset**.


## First conversation

After onboarding:

1. Type a message in the chat input and press `Ctrl+Enter` (or click Send)
2. Opti-Oignon routes your query to the best available model
3. The response streams in real time via WebSocket

The sidebar shows your six most recent chats; the chats index (Chats in
the sidebar) holds them all. You can start a new chat with `Ctrl+N`.


## Preferences and the Workshop

The settings live in two places, each reached from the sidebar:

- **Preferences** (`Ctrl+,`) -- your own: appearance and the palette,
  keyboard shortcuts, your account and its two-factor methods, task
  presets, memories
- **the Workshop** (the switch at the foot of the sidebar) -- the
  operator's pages: system status, models and inference (the system
  preset among them), knowledge, extensions, verify, benchmarks,
  observability, network and sync, security, backup

The search at the top of Preferences or of any Workshop settings page
finds every setting, in either place, and links to it.


## Security on first run

By default, Opti-Oignon starts in **Daily mode** with standard security.
No authentication is required for local-only access.

To enable full security (recommended for any networked use):

1. Go to **Workshop > Security > Authentication mode** and turn on
   multi-user mode
2. Create your account first, with a strong password: the first account
   registered is the platform's owner -- the one whose password the
   security ceremonies ask for -- as long as no account is an admin's.
   Registration then closes: the owner adds the other accounts under
   **Workshop > Security > Authentication mode**, with their own password
3. Optionally enable 2FA for your account (TOTP or WebAuthn/FIDO2), in
   **Preferences > Account**: the login asks it once authentication is on
4. Consider enabling **Bulbe mode** for maximum security
   (see [Bulbe Mode](../security/bulbe-mode.md))


## What next

- [Chat features](../user-guide/chat.md) -- explore pipelines, consensus,
  coding agent
- [RAG projects](../user-guide/rag.md) -- ingest documents and query them
- [Security guide](../security/overview.md) -- understand the defense layers
- [CLI reference](../cli-reference.md) -- use `oo` from your terminal
