# Opti-Oignon Frontend

SvelteKit-based web interface for the Opti-Oignon local LLM optimization suite.


## Architecture

The frontend communicates with the FastAPI backend (`opti_oignon/api/`) over REST.
It is a single-page application with client-side routing, streaming chat, and
real-time panel updates.

```
Backend (FastAPI :8000) <-- REST/SSE --> Frontend (SvelteKit :5173)
         |
    Ollama (local LLMs)
```


## Prerequisites

- Node.js >= 18
- npm >= 9
- Running Opti-Oignon API backend (`opti-oignon api` or
  `uvicorn opti_oignon.api.app:app --no-proxy-headers`)


## Development Setup

```bash
# Install the dependencies package-lock.json pins; run it again after a
# pull that changes the lock (the launcher, `python -m opti_oignon`, does
# this by itself)
npm ci

# Start development server (hot reload)
npm run dev
# -> http://localhost:5173

# The backend API must be running on http://localhost:8001
# Start it with: opti-oignon api
```


## Build for Production

```bash
npm run build
npm run preview   # preview the production build locally
```


## Project Structure

```
src/
  app.html              # HTML shell (the theme pre-render, sveltekit hooks)
  app.css               # Global styles: base, motion, focus ring, selection, forced colours

  styles/
    theme-day.css       # The day palette: its roles and its colour scheme
    theme-night.css     # The night palette
    theme-high-contrast.css  # The high contrast palette
    sheet-day.css       # The day palette of the Sheet style; Linen wears theme-day.css
    sheet-night.css     # Its night palette
    accents.css         # The accents a user can choose: five roles each, by day and by night
    style-linen.css     # What the Linen style draws besides its colours: its typefaces
    style-sheet.css     # What the Sheet style draws besides its colours: paper, squares, type
    theme.css           # The derivation layer: every app token from the roles, once
    tokens.css          # Tokens without colour: fonts, text and space in rem, radii, motion
    density.css         # The text and space scales of each density

  lib/
    types.ts            # Shared TypeScript interfaces
    motion.ts           # The scroll behaviour the motion preference allows
    theme/
      apply.ts          # The theme path: stored choices and the system -> the root's state

    chat/
      requestFields.ts  # The ChatRequest fields a message sends, and their two builders
      composed.ts       # What the composer hands over, and how it joins the request
      pending.ts        # The first message, held between Home and the chat it starts
      webSources.ts     # The pages an answer's web search gave it, as rows
      chatsIndex.ts     # The chats index's requests (the search limit, the pages) and day groups
      stream.ts         # One chat WebSocket read to its end; a Stop keeps reading until `done`
      progress.ts       # The loader's reducer: status line, runs, steps, announcements (pure)
      pacing.ts         # When a step's plant changes its drawing (each look held 400 ms)
      loaderWords.ts    # Every word the loader shows or announces: one closed table
    home/
      resume.ts         # Home's resume tiles, from served fields only
    pixel/
      onionFrames.ts    # The waiting line's onion, as pixel data
      plantFrames.ts    # The step plants, as pixel data on one shared baseline
    nav/
      destinations.ts   # The destination table: every link the sidebar and the announcer draw
      active.ts         # Which entry is the current page, which holds it as its section
      space.ts          # Use or Workshop, and where switching between them goes
      legacy.ts         # Where each address the interface used to serve now leads
    switches/
      serverSwitch.ts   # A server setting shown as the server confirmed it, never as asked
    settings/
      catalog.ts        # Every settings group, where it lives (Preferences or a Workshop page), the old tab ids
      search.ts         # The settings search: every group of both spaces, linked to the page holding it

    markdown/           # A reply's markdown as a closed node tree (no raw HTML)
      tree.ts           # marked's lexer (GFM, single newline = break) -> nodes, work bounded
      entities.ts       # Character references in text, from a fixed table
      collapse.ts       # A long reply collapsed by whole blocks, plain text by lines
      frame.ts          # At most one lex per animation frame; a slow lex is not repeated
      highlight.ts      # Two-role highlighter for code (keywords, defined names)

    api/                # REST client modules (15 modules)
      client.ts         # Base HTTP client (fetch wrapper, error handling)
      conversations.ts  # Conversation CRUD
      models.ts         # Ollama model listing
      chat.ts           # Chat completion + SSE streaming
      presets.ts        # Preset management
      artifacts.ts      # Artifact CRUD
      code.ts           # Sandboxed code execution
      files.ts          # File upload
      memory.ts         # Cross-conversation memory
      search.ts         # Web search integration
      pipelines.ts      # Pipeline management + execution
      settings.ts       # User settings
      health.ts         # System health + Ollama status
      cache.ts          # Response cache management
      export.ts         # Conversation export (Markdown/JSON/HTML)

    stores/             # Svelte stores (6 stores)
      conversations.ts  # Conversation list, selection, messages, loading state
      ui.ts             # Sidebar visibility, whether the palette shown is dark, reduced motion
      chat.ts           # Streaming state, current response, abort controller
      chatOptions.ts    # Model, temperature, system prompt, preset selection
      notifications.ts  # Toast notification queue
      panels.ts         # Which panel is open beside a conversation, on which tab, and its width
      contextHealth.ts  # How full the conversation's context is: the one place that asks
      forkPoint.ts      # The message a new branch starts from
      estop.ts          # The emergency stop's state, read by one poller
      backendStatus.ts  # The inference backend's state, read once a minute while visible
      approvals.ts      # Tool calls waiting on an approval, and the drawer's open state
      exportDialog.ts   # The one export dialog, opened from anywhere
      lastRoutes.ts     # The page last open in each space

    components/
      chat/             # Chat interface
        ChatMessage       # Message bubble: a reply's markdown, any other message as written, retry button
        markdown/         # Markdown, MarkdownNode, CodeBlock (label, Copy), MarkdownTable, PlainText, Caret
        ChatHeader        # Title, model and preset chips, Inspector, Automate, More
        ChatMoreMenu      # Export, and wipe from memory after a confirmation
        ChatInput         # The composer: text, attachments (choice, paste, drop), options, Send or Stop
        ComposerOptions   # Thinking, Web search, Sandbox, Code, for the next messages
        PipelineChip      # The armed pipeline's name, and a button that drops it
        ContextGauge      # How full the context is; opens the Inspector's Context tab
        ReplyActions      # Copy, ask again (the last reply), and the thumbs
        ChatPanels        # Hosts the open panel: a side panel, or a sheet on a phone
        Inspector         # Tabs: artifacts, code, memory, context, branches
        Automate          # Tabs: pipelines, runs, agent, sandbox, plugins
        LiveMetrics       # The machine's figures while a reply is written, in the Context tab
        StreamingStatus   # The reply being written: a waiting line with the onion, or a run's card
        StepRow           # A run's plants on one soil line, numbered (decorative)
        StepList          # A run's steps as lines of words: number, name, state, duration
        RunSummary        # The footer line after a run, read only from the record `done` carries
        ModelSelector     # The model chip, automatic first
        PresetSelector    # The preset chip, automatic first
        WebSources        # The pages an answer's web search gave it
        ExportDialog      # Modal: format selector, preview, download/copy
        MessageSkeleton   # Pulsing loading placeholder for messages

      pixel/
        PixelStrip        # Draws a strip of pixel frames and plays it, a whole frame at a time

      sidebar/
        SecurityBadge     # The security grade, in the status card

      layout/           # The one shell of both spaces
        AppShell          # Sidebar (or its 72 px rail) and the page; the phone header and drawer
        Sidebar           # New chat, search, the space's destinations, recent chats, Preferences
        SpaceSwitch       # Use or Workshop, back to the page last open in that space
        StatusCard        # The backend's state, the security grade, Stop all
        StopAllButton     # The one emergency stop control
        PhoneHeader       # On a phone: the drawer opener, the page title, Stop all
        WorkshopBand      # The band over every Workshop page

      panels/           # Feature panels
        ArtifactPanel     # Artifact viewer with version history
        CodePanel         # Code execution with output display
        MemoryPanel       # Cross-conversation memory facts
        PipelinePanel     # Pipeline status and step display
        PipelineStepEditor  # Edit individual pipeline steps

      workshop/
        ServerSwitches    # The switches the server holds for everyone, and how long each change lasts

      settings/         # Settings (1 component)
        PresetManager     # Create, edit, delete, reorder presets

      health/           # System health (2 components)
        HealthDashboard   # Ollama status, model list, system info
        CacheManager      # Cache stats, clear cache

      ui/               # Shared UI (3 components)
        Toast             # Notification toasts (aria-live)
        KeyboardShortcuts # Global shortcuts + help overlay modal
        ErrorBoundary     # Error wrapper with retry button

  routes/
    +layout.svelte      # Root layout: theme init, shortcuts, toasts, the route announcer
    +layout.ts          # SvelteKit layout config (SSR disabled)
    (app)/+layout.svelte          # The shell, mounted once; approvals drawer; export dialog
    (app)/(use)/                  # The Use space
      +page.svelte                # Home, "Today": the composer that starts a chat, resume tiles
      chat/+page.svelte           # The chats index: search, pages, rename, export, delete
      chat/+layout.svelte         # The chat frame and its side panels
      chat/[id]/+page.svelte      # A conversation
      notes/, projects/, preferences/
    (app)/(workshop)/workshop/    # The Workshop space, compact, under its band
      +page.svelte                # System status
      [section]/+page.svelte      # A settings page: models, knowledge, extensions, ...
      verify/, benchmarks/
    settings/, health/, benchmark/, verify/, claims/, verify-answer/, verify-citations/
                                  # Old addresses: a redirect in load to where they went
```


## Component Count

- 28 components total
- 15 API modules
- 6 stores
- 62+ files


## Styling

The frontend uses Tailwind CSS utility classes over design tokens (the
`--oo-*` custom properties). A component writes no hex and no named colour;
the `rgba()` literals some components still hold are a debt a ratchet only
lets fall.

The interface has two styles, `data-oo-style` on the root: `sheet`, the default,
and `classic`, shown as Linen, which wears `theme-day.css` and
`theme-night.css`. Sheet declares a day and a night palette of its
own in `src/styles/sheet-*.css`, and what it draws besides in
`src/styles/style-sheet.css`, every rule of which asks for the style. An
accent, `data-oo-accent`, replaces five of a palette's roles
(`src/styles/accents.css`); `own` is the style's, and high contrast takes none.

Three palettes -- day, night and high contrast -- each declare the same
named roles (a ground, a surface, the text, the accent fill and its ink, a
rule, ...) in `src/styles/theme-*.css`, under `[data-oo-theme="<id>"]`.
`src/styles/theme.css` derives every app token from those roles, once, so a
subtree carrying `data-oo-theme="night"` previews that palette with no
colour of its own. Two tokens differ with the palette's scheme (the accent
fill's hover and the dialog's scrim); each palette gives them in a rule of
`theme.css` that names it. Tailwind's `surface-*` and `accent-*` utilities
resolve to the same tokens (`tailwind.config.js` holds no colour).

The accent fill is the ground of what carries text, with the on-accent ink
on it; a mark that carries no text (a progress bar, a legend dot) is drawn
in the mark token, and text on a status fill is the on-semantic ink.

One module, `src/lib/theme/apply.ts`, decides what `<html>` carries: the
palette ("Match system" by default: night, or day when the system asks for a
light scheme, or high contrast when it asks for more contrast), the `dark`
class, one density class, the root font size of the text size (92, 100, 109
or 118 percent: every rem follows it), the motion classes and the componion
switch. The inline script in `app.html` makes the same decisions before the
first paint, and when it cannot run the static night palette on `<html>`
stands. The preferences store stores an explicit choice and nothing else.

CSS animations (in `app.css`; the pictures' own, stepped, in
`transitions.css`, their frames in `static/strips/`):
- `message-in`: fade + slide-up for new messages (250ms)
- `panel-slide`: slide-from-right for panel open (200ms)
- `fade-in`: generic fade for modals (200ms)
- `sidebar-slide`: slide-from-left for sidebar (200ms)
- `skeleton-pulse`: pulsing placeholder animation (1.5s infinite)


## Keyboard Shortcuts

| Shortcut         | Action                  |
|------------------|-------------------------|
| `Ctrl+N`         | New conversation        |
| `Ctrl+Shift+E`   | Export conversation     |
| `Ctrl+,`         | Open Preferences        |
| `Ctrl+K`         | Focus search            |
| `?`              | Show shortcuts help     |
| `Escape`         | Close modal / panel     |


## Accessibility

- One skip link, in the root layout, to the page's single `main-content` landmark
- `aria-live="polite"` on toast notifications
- `role="dialog"` + `aria-modal` on all modals
- Focus trap (Tab cycling) in ExportDialog and KeyboardShortcuts
- Focus management: return focus to trigger on modal close
- `aria-labels` on all icon-only buttons
- `role="log"` on the chat message area
- Minimum viewport width: 320px


## Environment Variables

| Variable              | Default                  | Description            |
|-----------------------|--------------------------|------------------------|
| `VITE_API_URL`        | same origin (empty)      | Backend API base URL. Unset, requests go to the page origin and the dev server proxies them; set it to `http://localhost:8001` to bypass the proxy, and list the page's origin (`http://localhost:5173`) under `cors.origins` of `security.yaml`: the API answers another port's page only when it is listed. |


## API Communication

All API calls go through `lib/api/client.ts`, which provides:
- Automatic base URL configuration from `VITE_API_URL`
- JSON request/response handling
- Error normalization
- SSE streaming support for chat completions
