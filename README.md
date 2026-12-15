# ThoughtBuilder

Builder in thought space. A small frozen model develops an idea by **choosing operations**, while a sense of its own movement tells it when it is going round in circles.

**v2.** Version 1 was run once on real Qwen and its probe was audited (by ChatGPT and by me). It found real faults, listed under *What changed in v2*. v2 has only passed the tiny-model tests so far; the first real run is the result.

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
- **still**: `L < 0.25`. The same thing again and again (v1 scored this as circulation 1.0, which was wrong)
- **circling**: `C = 1 - D/L >= 0.45`. Moving a lot and going nowhere
- **progressing**: the rest
- new ground `N = 1 - max cosine to any thought that has left the window`
- **alarm** = still or circling, and `N < 0.35`. A candidate, not proof. Good mathematics returns to where it started too.

Giving up a route does not give up the goal. After *Change strategy*, the abandoned line is listed as "routes already given up", and the goal stays pinned.

## What changed in v2

- The probe now rebuilds the prompt from the state stored **before** the choice (v1 stored it after, so the probe saw the abandoned line and the recalled thought).
- Episodes are compared **paired**: only episodes that have both alarm and calm steps.
- Zoom out no longer counts as leaving. It repeated itself (E to E about 90%). The probe scores Change strategy and reports Zoom out separately.
- Menu letters and order are **shuffled every step**. Probabilities are keyed by operation, not letter.
- Conclude is blocked before step 8 in every arm, so one arm cannot look better by stopping early. Averages are taken after warm-up.
- *Continue* and *Zoom out* have new wording (`--wording a` brings back the old one). *Continue* asked for "one step further", which echoed the goal.
- The model's **hidden states while it writes**, with the goal and window in context (blocks 9, 15, 18, 24), are recorded next to the sentence-only vector. Only per-step scalars are stored. `report.txt` ends with a table of spoken against computed: words repeat but inside moves, or the reverse.
- New assisted arms, kept apart from the unassisted ones: `nostick` (the same operation cannot be picked twice) and `fresh` (a thought that repeats the last is redrawn, drafts are kept in the record).
- New `rewind.py`: take a stuck state and try every operation from that exact state.

## Run

    python -m unittest -v
    python3.13 -u tb.py                        # 4 goals x 2 seeds x 6 arms, longer than v1
    python3.13 -u probe.py runs\20261215-120000    # use your own run folder name (no < > signs in Windows cmd)
    python3.13 -u rewind.py                    # 4 goals x 6 seeds, stops each run at its first alarm

`probe.py` refuses v1 runs: they do not hold the pre-choice state. Open `view.html` inside a run folder to scrub through each run.

## Arms

| | |
|---|---|
| `blind` | sees the window only |
| `told` | also gets the vestibule reading as a line of text |
| `random` | operations drawn at random |
| `auto` | software forces *Change strategy* on alarm (assisted) |
| `nostick` | the same operation cannot be picked twice in a row (assisted) |
| `fresh` | a thought that repeats the last is redrawn, up to 3 times (assisted) |

`report.txt` shows length, new ground, closeness to the goal, share of thoughts spent in the alarm state, **escape** (alarm steps whose thought leaves the alarm state), and F and E usage.

## Sense or text? (probe.py)

For each recorded step the prompt is rebuilt with the history full or cut to the newest thought, and the reading none, true or inverted, then P(Change strategy) is measured over 4 shuffled menus. Pre-registered:

- **follows the text:** full/none alarm-minus-calm gap above 0 with CI above 0, and the cut/none gap under half of it
- **follows the sense:** cut/true gap above 0 with CI above 0, and cut/true minus cut/flipped above 0.5 nats

On v1 data, paired, the first passed and the second failed. v2 repeats it with the leaks fixed. "Follows the sense" still only means following a number it was shown.

## What the operations really do (rewind.py)

Preference is not consequence. At the first alarm of an unassisted run the state is frozen and every operation A to F is tried 3 times from that same state. For each: does the alarm clear, how much new ground, how many fresh words, is the goal kept. Pre-registered, 95% bootstrap over states:

- an operation **escapes** if its escape rate beats the mean of the others, CI above 0
- the model's pick is **informed** if its escape minus the all-operation mean is above 0, CI above 0
- the **intention is kept** if goal closeness stays within 0.1 of the mean

This can say Change strategy works while the model never picks it, or that nothing works.

## Limits

- Thoughts are sampled (temperature 0.7, seeded), so runs differ. 4 goals x 2 seeds is small; treat results as descriptive.
- Qwen 1.7B writes mediocre thoughts. Closeness to the goal and new ground are crude proxies for progress.
- *Recall* uses a vector lookup (the old thought closest to the goal), not the model.
- The alarm thresholds are my guesses, not tuned. The "repeating" threshold (0.1) in the spoken/computed table is a guess too.
- The hidden-state view is recorded, not used to steer. Whether it carries information the sentence lacks is read from the table, not assumed.

Built with Claude (Opus). Follows [ProprioceptionQwen](https://github.com/anttiluode/ProprioceptionQwen), [ConceptEye](https://github.com/anttiluode/ConceptEye) and [LilBuddy](https://github.com/anttiluode/LilBuddy).
