# ThoughtBuilder

Builder in thought space. A small frozen model develops an idea by **choosing operations**, while a sense of its own movement tells it when it is going round in circles.

Not run on real Qwen yet: only the tiny-model tests have passed. The first real run is the result.

## What it does

A question (the **goal**) is explored one thought at a time. Each step the model picks one of seven operations by scoring a single letter, then writes one sentence.

**Continue · Compare · Question · Recall · Zoom out · Change strategy · Conclude**

Three things persist at three speeds:

| | What | Where it lives |
|---|---|---|
| Slow | The goal | Pinned in every prompt |
| Medium | The last 4 thoughts | Text in the prompt. Older thoughts drop out |
| Fast | Every thought's hidden state | Vectors in the vestibule, never text |

The **vestibule** reads the model's own hidden states (block 2n/3, minus a neutral baseline):

- travel `L` = path length over the last 5 thoughts, displacement `D` = start to end
- circulation `C = 1 - D/L`: high means moving a lot and going nowhere
- new ground `N = 1 - max cosine to any thought that has left the window`
- **alarm** = `C >= 0.45` and `N < 0.35`. A candidate, not proof. Good mathematics returns to where it started too.

Giving up a route does not give up the goal. After *Change strategy*, the abandoned line is listed as "routes already given up", and the goal stays pinned.

## Run

    python -m unittest -v
    python -u tb.py                       # 4 goals x 2 seeds x 4 conditions, about 15 minutes on a 3060
    python -u probe.py runs\20261215-081352   # use your own run folder name (no < > signs in Windows cmd)

Open the `view.html` inside your run folder in a browser: scrub through each run and watch the path, the circulation curve, the window and the routes given up.

## Four conditions

| | |
|---|---|
| `blind` | sees the window only |
| `told` | also gets the vestibule reading as a line of text |
| `auto` | software forces *Change strategy* whenever the alarm is on (the ordinary-algorithm control) |
| `random` | operations drawn at random |

`report.txt` shows new ground, closeness to the goal, how many thoughts were spent in the alarm state, and how often the model zoomed out or changed strategy right after an alarm.

## The question that matters: sense or text?

A small model already says "I'm stuck, let me zoom out". That could be an internal operation, or it could be reading its own repeated sentences. `probe.py` separates the two without generating anything. For every recorded step it rebuilds the prompt:

- **history:** the full window, or only the newest thought (repetition gone)
- **reading:** none, the true vestibule line, or the line inverted

and measures P(Zoom out) + P(Change strategy), on alarm steps against calm steps.

Written before any run:

- **follows the text:** the alarm/calm gap is positive with the full window and shrinks by more than half when the history is cut
- **follows the sense:** with the history cut, the true reading gives a positive gap and the inverted reading a negative one
- **neither:** gaps near zero everywhere. It does not leave a loop by itself

The reading is text too, so "follows the sense" means it follows a number it was shown. It does not show that the model feels its own state. The model's selection effects from `ProprioceptionQwen` suggest where a real internal channel could be tried next.

## Limits

- Thoughts are sampled (temperature 0.7, seeded), so runs differ. 4 goals x 2 seeds is small; treat results as descriptive.
- Qwen 1.7B writes mediocre thoughts. Closeness to the goal and new ground are crude proxies for progress.
- *Recall* uses a vector lookup (the old thought closest to the goal), not the model.
- The alarm thresholds are my guesses, not tuned.

Built with Claude (Opus). Follows [ProprioceptionQwen](https://github.com/anttiluode/ProprioceptionQwen), [ConceptEye](https://github.com/anttiluode/ConceptEye) and [LilBuddy](https://github.com/anttiluode/LilBuddy).
