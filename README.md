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

## Results (Qwen3-1.7B; 4 goals x 2 seeds x 6 arms; two runs)

Run 1 (`20261215-084812`) had thoughts cut off at 40 tokens. Run 2 (`20261215-095434`, rewind `...-110059-rewind`) has the 80-token cap and first-sentence trimming. Same everything else, so the difference between them shows how much the findings depend on small changes.

### What held in both runs

- **Left alone, it zooms out.** `blind` picks Zoom out 91-92% of steps and Change strategy 0%. `told` 89-94% and 0%. This survives shuffled menu letters and new wording, so it is the model's preference, not a letter or phrase. Only `random`, `auto` and `nostick` (which block or override it) leave the attractor.
- **The model's choice is not informed.** In rewind (24 stuck states each run) it picked Zoom out 23 times of 24, both times. Its pick minus the average operation: +0.07 [-0.07, +0.22] in run 1, -0.06 [-0.21, +0.10] in run 2. No evidence that choosing helps.
- **Continue and Recall are the worst way out** of a stuck state (escape -0.12 to -0.19 below the others, CI excludes 0 in both runs). Recall (a vector lookup of an old thought) mostly brings back what it is stuck on.
- **The hidden-state view does not reveal a hidden loop.** Steps where the words change while the inside repeats: 0-1 of about 720. Steps where words repeat but the inside moves: 82-140. The inside moves a median 0.55-0.68 every step because its context shifts every step.
- **The alarm is not selective.** `random`, which picks varied operations, is "stuck" 79-83%. Thoughts on one goal stay close together in the sentence embedding, so "low new ground" mostly means "still on topic".

### What did not hold (do not quote run 1's probe)

| | Run 1 | Run 2 |
|---|---|---|
| follows the text, full/none gap | +1.31 [+0.69, +1.98] PASS | -0.28 [-0.67, +0.09] FAIL |
| follows the sense, cut/true gap | +0.04 [-0.41, +0.46] FAIL | +0.09 [-0.21, +0.41] FAIL |
| cut/true minus cut/flipped | +0.38 [+0.22, +0.54] | +0.32 [+0.15, +0.48] |
| Change strategy escape, rewind | +0.16 for Question only; F -0.00 | F +0.29 [+0.12, +0.46] |

The "follows the text" pass flipped sign when thoughts changed from truncated to complete. It was never a stable result. The one steady probe signal is small: inverting the reading lowers P(Change strategy) by about 0.3-0.4 nats relative to the true reading, in the right direction every time, under the 0.5 bar I set beforehand. That is a faint sensitivity to the numbers shown, nothing more.

### Why run 2's "Change strategy escapes" needs care

Look at what the thoughts actually are:

- 35 of 72 Change strategy samples (49%) are the goal question word for word ("What do clouds and blood circulation have in common?"). Restating the goal lands far from the recent thoughts, so the vestibule clears (0.80 of echoes escape) and goal closeness rises (+0.185). It is a reset, not a new idea.
- With goal echoes removed, Change strategy still beats the others: +0.21 [+0.02, +0.44], but on only 13 states where it ever wrote something else. Question: +0.11 [-0.01, +0.25]. Zoom out: 0.00. Compare also echoes the goal 19 of 72 times.
- The escape number can be earned by formatting. Zoom out writes a header-style artifact ("**GENERAL PRINCIPLE:** ...", "OPERATION CHOSEN: Zoom out.", "Next thought: ...") in 44% of its steps in run 2 (29% overall, up from 19% in run 1), and these repeat the previous line apart from the header.
- Forcing it (`auto`, 42% F) lifts new ground the most (0.224 vs 0.139 blind) and goal closeness (0.609 vs 0.379), and escape 0.35 vs 0.36 blind. In run 1 `auto` gave 0.179 vs 0.173. Arms have 8 episodes each; read these as direction, not result.

### Reading

1. A frozen Qwen3-1.7B has one dominant move when it is told to pick an operation, and the move does not escape a loop. That is solid: it repeated four times across two runs.
2. Some operations do work as ways out. Question and Change strategy are the best candidates; Continue and Recall are the worst. This is measured by rewind and it is the more useful result than the probe. Change strategy's gain is about half goal restatement.
3. Telling the model its vestibule state changes its preference by a few tenths of a nat at most, and the effect is not stable across runs. There is no result here that the model senses its own movement.
4. The instrument is the weak part. The alarm fires on most thoughts, the format artifacts distort the embedding, and escape can be won by restating the goal. Until that is fixed, nothing downstream (probe, arms) can be trusted to the level it is printed.

### What to do next (not done)

- Strip the artifact headers and "OPERATION CHOSEN" lines before embedding, and re-measure (cheap, uses existing traces).
- Count a goal restatement as a non-thought (retry or mark it) and score escape on content only.
- Set the alarm threshold from the thoughts themselves (e.g. literal repeats of the previous sentence) so `random` is not 80% stuck.
- Only then run more seeds. 8 episodes per arm is too few for the arm comparison.

## Limits

- Thoughts are sampled (temperature 0.7, seeded), so runs differ. 4 goals x 2 seeds is small; treat results as descriptive.
- Qwen 1.7B writes mediocre thoughts. Closeness to the goal and new ground are crude proxies for progress.
- *Recall* uses a vector lookup (the old thought closest to the goal), not the model.
- The alarm thresholds are my guesses, not tuned. The "repeating" threshold (0.1) in the spoken/computed table is a guess too.
- The hidden-state view is recorded, not used to steer. Whether it carries information the sentence lacks is read from the table, not assumed.

Built with Claude (Opus). Follows [ProprioceptionQwen](https://github.com/anttiluode/ProprioceptionQwen), [ConceptEye](https://github.com/anttiluode/ConceptEye) and [LilBuddy](https://github.com/anttiluode/LilBuddy).
