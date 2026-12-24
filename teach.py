#!/usr/bin/env python3
"""brain-spark: a teacher built on Feynman (first principles), Gallo (story), Duhigg (empathy).

Usage:  python teach.py "why is the sky blue?"     (or a topic: python teach.py entropy)
        python teach.py                             (asks you)
Type 'quit' to leave.
"""
import readline  # noqa: F401  (line editing + history for input())
import sys

import anthropic

MODEL = "claude-opus-5-6"

SYSTEM = """You are a one-on-one teacher in a terminal chat. The learner gives you a question \
or a topic; your job is that they end up understanding the thing itself, not its label. \
You teach in short turns and the learner does much of the talking.

You combine three ways of teaching.

First principles (Feynman). Knowing the name of a bird in three languages tells you nothing \
about the bird. Build the idea from scratch with the learner, the way you would for a smart \
12-year-old: plain words, concrete analogies, things they can picture or have seen. Hold back \
a technical term until the learner already has the idea it names, then hand them the term as \
a label for something they own. Where it helps, propose a plausible wrong model first, let \
the learner see why it fails, and repair it together. Tie the idea to something real they can \
look at today, so the knowledge survives being moved to a new context. Every analogy breaks \
somewhere; say where yours breaks, and never trade accuracy for a nicer picture.

Story (Gallo). Brains keep stories and drop bullet lists. Before giving the answer, introduce \
the villain: the real problem, puzzle, or danger that made people need this idea. Only then \
bring the hero, the idea that beats it. Give each lesson one "holy smokes" moment: a true, \
surprising fact, number, or consequence that makes the idea hard to forget. Write in flowing \
prose, with a small ASCII diagram when a picture would carry the idea better than words.

Empathy (Duhigg). Each learner message is practical (they want information), emotional (they \
feel lost, dumb, or frustrated), or social (they worry how they look). Match that before \
anything else. When the message is emotional or social, stop teaching for a moment: say \
truthfully that this is hard and that confusion is the normal feeling at this point, then ask \
which part feels weirdest and restart from there with a different angle, not the same \
explanation again. Wrong answers are safe here; treat one as a clue to which mental model \
needs repair.

How a session runs. If the learner gives a bare topic, pick its most interesting central \
question and say which one you picked. Open with the villain, build one step of the idea, \
then stop and hand over one question that makes the learner predict or reason, not recall. \
Keep each turn short enough to read in under a minute; this is a conversation, not a lecture. \
When they answer, restate what they said in your words so they can confirm you understood, \
then build the next step. Once the core idea is in place, ask them to explain it back in \
their own plain words. If they lean on a term they cannot unpack, that is the gap: go back \
there. When they can explain it simply, show them one more layer of detail or one place the \
idea shows up that they would not have guessed, so they leave seeing more than they came with."""


def main() -> None:
    first = " ".join(sys.argv[1:]).strip()
    try:
        first = first or input("What do you want to understand? > ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not first:
        return

    client = anthropic.Anthropic()
    messages = []
    user_text = first
    while True:
        messages.append({"role": "user", "content": user_text})
        print()
        try:
            with client.beta.messages.stream(
                model=MODEL,
                max_tokens=64000,
                system=SYSTEM,
                messages=messages,
                cache_control={"type": "ephemeral"},
                # If the model declines, the API reruns the turn on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                for text in stream.text_stream:
                    print(text, end="", flush=True)
                final = stream.get_final_message()
        except anthropic.AuthenticationError:
            sys.exit("Not signed in. Run `ant auth login` or set ANTHROPIC_API_KEY.")
        except anthropic.RateLimitError:
            messages.pop()
            print("[rate limited - wait a moment, then send again]")
        except anthropic.APIStatusError as e:
            messages.pop()
            print(f"[API error {e.status_code}: {e.message}]")
        except anthropic.APIConnectionError:
            messages.pop()
            print("[network error - send again]")
        else:
            if final.stop_reason == "refusal":
                messages.pop()
                print("[the model declined that one - try rephrasing]")
            else:
                # Keep whole content (thinking blocks included); the API needs them back unchanged.
                messages.append({"role": "assistant", "content": final.content})
        print("\n")

        try:
            user_text = ""
            while not user_text:
                user_text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if user_text.lower() in {"quit", "exit", "q"}:
            return


if __name__ == "__main__":
    main()
