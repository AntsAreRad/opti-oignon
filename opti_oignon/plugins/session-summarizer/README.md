# Session-Summarizer Plugin

Sums each conversation up with its own sentences. No model is asked, and one
conversation's summary never holds another's words.

## How It Works

The plugin keeps the questions and the answers of each conversation in its
memory while it runs, the last 50 conversations at most. Every N answers
(default: 5) it scores the sentences on their position, their keywords and
their length, and keeps the best. `/summary` brings it up to date and shows
it. Nothing is written to the disk.

## Hook Points

- `post_inference` -- follows the conversation
- `tool_call` -- handles `/summary` and `/summary reset` commands

## Commands

| Command | Effect |
|---------|--------|
| `/summary` | Display the current session summary |
| `/summary reset` | Clear summary and reset message counter |

## Configuration

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `interval` | integer | `5` | Generate summary every N messages |
| `max_summary_length` | integer | `300` | Maximum word count for summary |

## Permissions

- `inference_content` -- reads your questions and the answers

## Example

After 10 messages about Python optimization:

```
/summary
```

```
**Session Summary** (10 messages)

The conversation focused on Python performance optimization techniques.
Key topics included profiling with cProfile, memoization via functools,
and avoiding unnecessary list copies in hot loops.
```
