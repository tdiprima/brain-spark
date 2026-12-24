# brain-spark 🧠⚡️ 

A tutor in your terminal. Give it a question or a topic and it teaches you through a short back-and-forth conversation, so you understand the idea instead of memorizing a definition.

## Why not just ask at claude.ai?

Ask a chat assistant a question and it answers it. You read the answer, nod, and forget it by next week. That is the right tool when you need a fact.

This script is for when you want the idea to stick. Its instructions tell the model to hold the answer back, show you the problem first, and make you predict and explain in your own words before it moves on. The effort of producing an answer is what makes it stay.

We aren't talking about a basic chatbot, here.  This is a cognitive architecture, simulating the perfect, infinitely patient teacher.

## Why use it

- It explains in plain words and builds the idea step by step.
- It opens with the problem the idea solves, then asks you a question.
- If you say you are lost, it slows down and tries a different angle.

## Quick start

**You need:** Python 3.10 or newer, an internet connection, and a Claude API account with credit.

```bash
cd brain-spark
uv sync
# set ANTHROPIC_API_KEY
python3 teach.py "why is the sky blue?"
```

## How to use it

| You want | Command |
|---|---|
| Ask a question | `python3 teach.py "why is the sky blue?"` |
| Learn a topic | `python3 teach.py entropy` |
| Be asked what to learn | `python3 teach.py` |
| Leave | type `quit`, or press Ctrl-D |

At the `you >` prompt, answer the tutor's question in your own words. Wrong answers are fine. You can also type "I don't get it".

## What success looks like

Text starts appearing within a few seconds. Each turn is a short explanation, sometimes with a small text diagram, that ends with a question for you. Then you see:

```
you >
```

## Where the results are

On screen only. **Nothing is saved.** When you quit, the conversation is gone. Copy anything you want to keep from the terminal.

## Watch out for

- **It costs money.** Every turn is a paid API call, and long sessions cost more per turn because the whole conversation is sent each time.
- **It can be wrong.** No second check is run on the explanations. Verify anything important.
- **Your text leaves your machine.** What you type goes to Anthropic's API. Do not enter confidential information.
- **Data retention.** The default model, `claude-opus-5-6`, requires 30-day data retention on your API organization.
- **Fallback model.** If the model declines a request, the API retries it on a different model.

## If something goes wrong

| Message | What to do |
|---|---|
| `Not signed in.` | Set `ANTHROPIC_API_KEY` |
| `[rate limited ...]` | Wait a moment, then send your message again |
| `[network error ...]` | Check your connection, then send again |
| `[API error ...]` | Read the code and message shown, then send again |
| `[the model declined that one ...]` | Rephrase |

After any of these except `Not signed in.`, the session keeps running.

<br>
