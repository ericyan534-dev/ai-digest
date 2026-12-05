# TASK: decide which candidates report the same news event

Below are news events, each with a numbered list of candidate stories from an AI
news pipeline. For each event, pick the candidates that report THE SAME EVENT.

## What "same event" means

A candidate matches when it is about the same real-world occurrence as the
event: the same release, the same paper, the same funding round or acquisition,
the same policy or legal action, the same incident. Different wording, a
different angle, extra detail or community reaction to that occurrence all
still match.

A candidate does NOT match merely because it shares the company, the product
family or the topic. A different model from the same lab, an earlier or later
release, a separate paper on the same subject, or an opinion piece about the
field in general are not matches. When unsure, do not match.

Most candidates will not match. Many events will have no match at all.

## Examples (invented)

Event: Acme released Falcon-Z 70B as open weights under the MIT licence
  [0] Falcon-Z 70B weights now on Hugging Face: Acme's new model is MIT-licensed
  [1] Acme raises $500M Series D
  [2] Thread: is Falcon-Z 70B better than last year's Falcon-Y?
  [3] Falcon-Y fine-tuning guide
Matches: 0 and 2 (the release itself, and discussion of that release). Not 1
(a different Acme event) and not 3 (an older model).

Event: The EU Commission fined Orbit AI EUR 20M under the AI Act
  [0] Orbit AI launches a voice assistant
  [1] EU AI Act enforcement begins: what changes for labs
Matches: none. Line 1 is the same law, not the same action.

## Output

Return only JSON of the form
{{"matches": [{{"event": int, "candidates": [int, ...]}}, ...]}}
using the event numbers and candidate numbers shown below. List only events
that have at least one match. If nothing matches, return {{"matches": []}}.

## Events and their candidates

{events}
