# ThoughtBuilder

**[Signal Atlas · construction experiment](CONSTRUCTION.md)** — run `python3.13 -u construct.py --live` to watch Qwen test hidden rules. Open [index.html](index.html) locally for the built-in random replay, or use [GitHub Pages](https://anttiluode.github.io/ThoughtBuilder/) after deployment.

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

- **Left alone, it zooms out.** `blind` picks Zoom out 91-92% of steps and Change strategy 0%. `told` 89-94% and 0%. This survives shuffled menu letters and new wording, so it is the model's preference, not a letter or phrase. Only `random`, `auto` and `nostick` (which block or override it) leave it.
- **The model's choice is not informed.** In rewind (24 stuck states each run) it picked Zoom out 23 times of 24, both times. Its pick minus the average operation: +0.07 [-0.07, +0.22] in run 1, -0.06 [-0.21, +0.10] in run 2. No evidence that choosing helps.
- **Continue and Recall are poor ways out** of a stuck state on raw escape (-0.12 to -0.19 below the others, CI excludes 0); on real escape (below) they are merely below average, and Zoom out is worse.
- **The hidden-state view does not reveal a hidden loop.** Steps where the words change while the inside repeats: 0-1 of about 720. Steps where words repeat but the inside moves: 82-140. The inside moves a median 0.55-0.68 every step because its context shifts every step.
- **The alarm is not selective.** `random`, which picks varied operations, is "stuck" 79-83%. Thoughts on one goal stay close together in the sentence embedding, so "low new ground" mostly means "still on topic".

### What did not hold (do not quote run 1's probe)

| | Run 1 | Run 2 |
|---|---|---|
| follows the text, full/none gap | +1.31 [+0.69, +1.98] PASS | -0.28 [-0.67, +0.09] FAIL |
| follows the sense, cut/true gap | +0.04 [-0.41, +0.46] FAIL | +0.09 [-0.21, +0.41] FAIL |
| cut/true minus cut/flipped | +0.38 [+0.22, +0.54] | +0.32 [+0.15, +0.48] |
| Change strategy raw escape vs others, rewind | -0.00 [-0.11, +0.10] | +0.29 [+0.12, +0.46] (real escape: +0.11, see correction) |

The "follows the text" pass flipped sign when thoughts changed from truncated to complete. It was never a stable result. The one steady probe signal is small: inverting the reading lowers P(Change strategy) by about 0.3-0.4 nats relative to the true reading, in the right direction every time, under the 0.5 bar I set beforehand. That is a faint sensitivity to the numbers shown, nothing more.

### Correction: rescoring the rewind branches (added after a review by ChatGPT, checked by me)

My first write-up of run 2 said 49% of Change strategy thoughts "restate the goal". That used a loose test (the thought contains the first 40 characters of the goal), which also catches real answers that begin with the question ("What links a river delta to a nervous system is hierarchical flow..."). Exact restatements are 19 of 72 (26%), not 35. The "+0.21 for Change strategy" computed from that test was therefore wrong.

`rewind.py` now scores **real escape**: the vestibule cleared AND the thought is valid (not the goal verbatim, not a copy of a sentence still in the window, not a bare format line such as "OPERATION CHOSEN: Zoom out."). A rejected thought counts as a failure. Recomputed from the two recorded branch files (24 stuck states, 3 samples per operation each):

| operation | raw escape run 1 | real run 1 | raw run 2 | real run 2 | valid thoughts run 1 / 2 |
|---|---:|---:|---:|---:|---:|
| Continue | 0.07 | 0.03 | 0.21 | 0.21 | 0.88 / 1.00 |
| Compare | 0.15 | 0.00 | 0.47 | 0.25 | 0.81 / 0.78 |
| **Question** | 0.31 | **0.29** | 0.40 | **0.38** | 0.99 / 0.97 |
| Recall | 0.04 | 0.00 | 0.21 | 0.21 | 0.96 / 1.00 |
| Zoom out | 0.28 | 0.00 | 0.31 | 0.12 | **0.35 / 0.40** |
| Change strategy | 0.17 | 0.12 | 0.61 | 0.35 | 0.96 / 0.74 |

- **Question is the only operation that escapes in both runs** (real escape above the others by +0.26 [+0.12, +0.41] and +0.15 [+0.01, +0.30]). It writes valid thoughts 97-99% of the time and keeps the goal. Its output is like "What is the role of gravity in the movement of clouds and blood circulation?": a new line of inquiry with the intention kept.
- **Change strategy escapes in run 2 only** (+0.11 [+0.01, +0.24]) and not in run 1 (+0.06 [-0.01, +0.14]). It is real but unstable, and a quarter of its run-2 thoughts are the goal verbatim.
- **Zoom out is the worst of the six on real escape, and it is what the model picks.** Only 35-40% of its thoughts are valid; the rest copy a sentence already in the window or are format lines. Of its 22 raw escapes in run 2, 5 were exact copies of window sentences: the vestibule measures new ground only against thoughts that have left the window, so it counts a copy of a visible sentence as leaving the loop. That is a bug in the instrument (movement, not achievement).
- **The model's pick is worse than the average operation**: -0.07 [-0.10, -0.05] in run 1 and -0.13 [-0.25, -0.02] in run 2 (real escape). Before the rescore it only read as "no evidence".
- A third rewind run (`20261215-121227-rewind`) is byte-for-byte the same states as run 2: generation is seeded, so rerunning it adds no evidence. A different seed set is needed for new data.

Reading, replacing the one above:

1. A frozen Qwen3-1.7B has one dominant move, Zoom out, and it is among the worst. Zoom out has a pull independent of letter position and wording; a likely reason is an abstraction attractor (each zoom out restates a more general version of the last), which is a hypothesis, not tested here.
2. Producing a useful different thought and choosing when to produce one are separable. The model can write good Questions and sometimes good strategy changes; it does not pick them.
3. Telling the model its vestibule state shifts its preference by a few tenths of a nat at most, unstably. The true-minus-inverted difference is +0.38 and +0.32 nats (CIs above 0) but both are under the 0.5 bar set beforehand, and it is text it reads, not sensing.
4. On spoken versus computed: at block 18, 107 of 119 steps that repeat in words still move inside (about 90%). This does not mean separate hidden routes to the same sentence; the encoding includes the changing context and operation instruction. It cannot yet be separated from that.
5. The alarm needs repair (copies of window sentences clear it; it fires on most thoughts anyway).

## Imagine 1: recognising useful thoughts (`imagine.py`)

Instead of asking Qwen to predict which operation will help, show it six anonymous candidate thoughts, one from each operation, in random order, and ask which would most advance the investigation. It uses the recorded branches, so no new generation:

    python3.13 -u imagine.py runs\20261215-110059-rewind --rank-file

Compared: random, the model's operation choice, highest novelty, highest goal similarity, Qwen after seeing the candidates, and an oracle ceiling, all on real escape. Pre-registered: Qwen recognises useful thoughts if its real escape beats random with CI above 0; recognition beats choosing if it beats the operation choice with CI above 0; it only follows the metric if it does no better than picking the highest-novelty candidate. Beating "choosing" alone is a low bar (Zoom out is worst), so the first test is the one that matters. `--rank-file` writes a blind sheet (anonymous candidates, no metrics) and a separate key, so a human can rank them; a machine score only measures what the instrument rewards.

## Imagine 1 result (`runs/20261215-110059-rewind/imagine.txt`)

| selector | real escape | valid thoughts |
|---|---:|---:|
| random | 0.25 | 0.81 |
| the model's operation choice | 0.12 | 0.40 |
| **Qwen after seeing the candidates** | **0.21** | **0.85** |
| highest goal similarity | 0.26 | 0.56 |
| highest novelty | 0.36 | 0.54 |
| oracle | 0.54 | 0.72 |

- **Primary hypothesis fails.** Qwen minus random: -0.04 [-0.09, +0.00]. Qwen minus novelty: -0.15 [-0.31, -0.01]. Recognition does not beat choosing either (+0.08 [-0.04, +0.22]).
- **Seeing candidates changed its behaviour, not its judgment.** Valid thoughts rise from 40% to 85%, because it stops picking Zoom out's copies. But real escape does not improve.
- **It never picks the question.** Of 72 sets it picked a Question-operation thought 0 times, and 1 pick ended in a question mark (the goal verbatim), while 140 of 432 candidates were questions. In 22 of the 39 sets that contain an escape, every escape was a question ending in "?". (Found by ChatGPT, verified by me from the recorded picks.) A random pick among non-question candidates scores about 0.19, close to Qwen's 0.21, so avoiding questions explains much of the shortfall.
- **Likely reading:** asked which thought "would most advance the investigation", a small instruction-tuned model hears "pick the best answer". Its picks were Recall 28, Zoom out 15, Continue 14, Change strategy 8, Compare 7, Question 0. 7 picks were exact copies of window sentences. This is a reading of the prompt, not shown yet.
- **Position bias:** letter A picked once, D 22 times of 72.
- **Subject differences** (four goals, too few to generalise): Qwen's pick escaped 0/18 on clouds-and-blood, 0/18 on cities-and-trees (an escape was available in 12 of 18 sets), 6/18 on forgetting, 9/18 on river-delta.
- **Caution on the metric:** a sentence that ends in a question is worded differently from the window, so the vestibule may reward questions for their form. Whether the Question operation's candidates are better *thoughts* needs a human (`--rank-file`).

## Imagine 2 (`imagine2.py`): what was it asked, and how long did it think?

Same recorded candidates, no new generation of thoughts. Three intentions (answer / investigate / discover) crossed with four amounts of computation before the letter (immediate, 32 filler dots, 128 filler dots, 32 explicit reasoning tokens), and each set scored under all six cyclic rotations of the candidate order, averaged, to remove the position bias.

    python3.13 -u imagine2.py runs\20261215-110059-rewind

It prints real escape, the share of picks that are questions and the share from the Question operation, next to random. Pre-registered (states are the unit): *intention matters* if discover or investigate beats answer (CI above 0); *thinking matters* if 128 dots or explicit beats immediate (CI above 0); *recognition* if any condition beats random (CI above 0). With 12 conditions the best one is chosen after the fact, so it is reported as an upper bound. Internal movement during the dots is not measured here. If the picks are all questions and the escape rises, it still needs a human ranking before it counts as better thinking.

## Imagine 2 result (`runs/20261215-110059-rewind/imagine2.txt`)

All 12 conditions (3 intentions x 4 amounts of thinking, six rotations each, so position bias is gone) land between 0.21 and 0.25 real escape; random is 0.25. **No condition beats random** (best: discover + explicit, -0.00 [-0.05, +0.04], chosen after the fact). Neither the dots (32 or 128) nor explicit reasoning gives a reliable gain.

The intention does change what it prefers, a lot:

- Picks that differ from answer/immediate: 5-15 for the Answer variants, 17-24 for Investigate, 27-36 for Discover (of 72).
- Probability mass on candidates that end in a question: 2.2% (answer) -> 7-10% (investigate) -> 21-24% (discover, except 14% with 128 dots). About elevenfold, same candidates, same history; only the instruction changed. Random is 32%.
- Thinking in dots does not move it monotonically (discover: 20.9%, 23.5%, 13.8%, 23.7%).

But the score does not move with it: in **68 of 72 sets the escape verdict of the pick is identical in all 12 conditions**. Picks change, the measure does not. Only 39 of 72 sets contain any escaping candidate at all. Two things follow:

1. The vestibule-based escape score is saturated: it cannot see most of the differences between candidates. It is the weak instrument again, not evidence about the model.
2. Escapes and questions are entangled. Question-ending candidates escape 33% of the time, others 22%. In the clouds and cities goals every available escape is a question (2 of 2 sets, 12 of 12), in the river-delta goal almost none are (1 of 12). The earlier "subject differences" mostly reflect which kinds of candidates each goal happened to produce.
- **Caution on discover:** its prompt tells the model that a question may be more valuable than an answer. That measures how well it follows an instruction, not curiosity.
- The explicit reasoning text and the hidden states during the dots were not saved, so what happened during the "thinking" is unknown.
- Reading the three extra escapes between answer/immediate and discover/explicit: one is a reworded question about the same idea, one ("role of forgetting in knowledge consolidation and cognitive flexibility") opens a direction, one is a "GENERAL PRINCIPLE:" header line that the instrument counts and a person would not.

Status: frame (intention) is steerable; judgment is not demonstrated; the instrument cannot tell them apart.

## Signal Atlas (`construct.py`, added by ChatGPT): what it is and is not

Seven relays hide AND / OR / XOR rules over four signals. Software offers six probes, software eliminates the rules that contradict the evidence, software scores 42 held-out predictions. Qwen's only jobs are to pick a letter among the offered probes and a letter among the surviving rules. It writes no thoughts, uses none of the operations, has no window and no vestibule. It is a good-looking puzzle, but not a test of anything in this repository.

The recorded run (`runs/20261215-160810-construction`, seed 42, one seed): Qwen mean correct over budget 25.0 of 42, random 30.4, software-split 27.8. Qwen chose the most informative probe 5 of 32 times where chance is 9.7, picked menu position B 15 of 32 times, and its forecast was right 14 of 32 times. All three policies end at 42/42 with 7/7 rules identified, because the software does the elimination. A single seed, so no ranking; but nothing here shows Qwen reasoning. The concern in CONSTRUCTION.md ("eventual success isn't evidence of model reasoning") is correct.

What a real version would need: the model writes its own hypotheses and predictions in words; the operations (Question, Change strategy, Compare) change what it does next; software only checks predictions against a hidden world. Then "progress" is prediction on unseen cases, and the vestibule can be calibrated against that instead of against itself.

## Discover (`discover.py`): thought operations with an outside measure

Signal Atlas let the software do the thinking. Here Qwen writes everything that matters and the software only checks.

A hidden function f(a,b) returns an integer (digits 0-9; 12 rules from `a+2*b` and `abs(a-b)` to `(a*b)%7` and `abs(a-2*b)`). Operations, chosen by Qwen from a shuffled menu or assigned by an arm:

| operation | what Qwen writes | what the software does |
|---|---|---|
| Test | the pair (a,b) it wants to try | reveals f for that pair |
| Revise | a new formula, shown the observations its current one gets wrong | stores it |
| Start over | a different kind of formula | stores it |
| Reflect | a sentence about the observations | nothing (the Zoom out of this world) |

Formulas are parsed safely (arithmetic only). **Progress = the share of 20 reserved pairs, which cannot be tested, that Qwen's current formula gets exactly right.** The software never proposes, eliminates or ranks hypotheses. Arms: `qwen` (chooses operations), `told` (also sees the vestibule line), `random` (operations at random), `cycle` (software rule: Revise if the formula contradicts an observation, else Test; assisted). The vestibule embeds each thing Qwen writes and its alarm is checked against the accuracy curve.

    python -m unittest -v
    python3.13 -u discover.py                  # 12 rules x 2 seeds x 4 arms x 16 steps
    python3.13 -u discover.py --rules 6 --seeds 1     # smaller first look

Pre-registered (paired by rule and seed, bootstrap over episodes): Qwen's operation choice is useful if its mean accuracy beats random with CI above 0; telling it the vestibule helps if told beats qwen; the vestibule is **calibrated** if P(accuracy rises within 3 steps) is lower at alarm steps than at calm steps with the CI of the difference below 0. If alarms are not followed by less progress, they never measured stuckness. `report.txt` also prints how accurate step-1 formulas are, as the chance level.

Fixed after the first look at a run: `cycle` could never write a formula (it tested for all 16 steps), so it now starts with Start over; and a formula followed by an explanation ("a + 2*b because...") was rejected whole, so the parser now keeps only the formula part. Accuracy 0.0 on early steps is mostly "no formula written yet", and 0.1 is 2 of 20 reserved pairs.

**First two Discover runs are void** (`...-162016-discover`, `...-163111-discover`). Every one of the 301 Test steps failed: Qwen wrote "Let's test a few sample values..." instead of naming a pair, so no episode ever received a single observation (`n_obs` 0 throughout). Revise then asked it to fit observations that did not exist (1 valid of 57), `cycle` tested forever, and the "accuracy" numbers are formulas guessed blind (always guessing `a*b` scores 19%, `a+b` 13%; Qwen 25%, random 24%). The printed calibration verdict ("alarm steps are followed by less progress", -0.12) is also void: it can only reflect repeated sentences, not failure to use evidence. Found by ChatGPT, checked by me in both traces. (Also, `Qwen` wrote "the observations suggest f is the product of a and b" with zero observations: justification after a guess.)

Fixed: **Test is now a motor channel.** Qwen picks a, then b, as the highest-probability allowed digit (no text to parse). The software only removes pairs already seen or reserved. The whole reply is kept (not just line 1) when searching for a formula. Each observation line now also shows what the current formula had predicted for that pair, the plain mismatch and nothing more elaborate. Tests check every Test step now produces an observation and never a reserved or repeated pair.

Third run (`...-170313-discover`): Test now works (78 of 78 valid, up to 7 observations), but Revise failed the same way Test had: 12 usable formulas of 151 tries. Qwen began "Let's analyze the observations..." and spent its tokens before writing any formula. Qwen's operation shares: Reflect 47%, Test 22%, Revise 22%, Start over 9%. Final accuracy (6 rules x 1 seed): qwen 0.13, told 0.06, random 0.07, cycle 0.13, no difference with CIs above 0 except cycle over random (+0.07 [+0.03, +0.13]), and the "alarm is followed by less progress" line (-0.14) still rests mostly on sentences that never reached a formula. Not usable yet. Fix: the formula reply is now started for Qwen ("f(a,b) =") and ends at the first line break, so it composes only the formula. Same lesson three times: whatever must be machine-readable gets a constrained channel.

Smoke test with the formula slot (`...-172956-discover`, 2 rules x 1 seed; an earlier smoke test, `...-172023-discover`, ran before this fix was pulled and shows the old prose): Revise 46 of 46 usable, Start over 18 of 19, no doubled `f(a,b) = f(a,b) =` prefixes, no Revise before any observation. Test and formula channels both work now. First real signal: the `cycle` arm solved `a*b` (accuracy 1.0 from step 12) by revising after seeing mismatches. On `a+2*b` it wrote the same wrong formula `(a + b) * (a + b - 1) // 2` for ten steps in a row while being shown what was wrong: a loop at the level of the formula, not the sentence. Qwen's own arm still spends 44% of steps on Reflect. Two rules and one seed prove nothing about the arms; the full run is the first real test.

### First full run (`20261215-173524-discover`: 12 rules x 2 seeds x 4 arms, 16 steps)

Channels work: Test 337 of 337 valid, Revise 97%, Start over 94%. Everything else is hard for a 1.7B model with no thinking tokens.

| arm | final | mean over steps | solved at the end | best ever | knowledge loss |
|---|---:|---:|---:|---:|---:|
| qwen | 0.11 | 0.09 | 0 of 24 | 0.18 | 0.07 |
| told | 0.08 | 0.10 | 1 | 0.20 | 0.11 |
| random | 0.05 | 0.07 | 0 | 0.20 | 0.14 |
| cycle (assisted) | 0.17 | 0.14 | 2 | 0.22 | 0.06 |

- **Almost nothing is solved.** Accuracy sits near chance (0.05-0.2) on 10 of 12 rules in every arm. The solves are `a*b` (cycle: both seeds; qwen, told, random: one each) and `(a+b)//2` (told, one seed). These are strong priors for a language model, so a solve is not shown to be driven by the observations.
- Arm comparisons (paired by rule and seed): qwen minus random mean +0.024 [-0.007, +0.056], not distinguishable; told minus qwen +0.011 [-0.064, +0.109]; **cycle minus random +0.074 [+0.019, +0.149], final +0.113 [+0.017, +0.229]**. Software-assisted retry-until-fixed beats random; Qwen choosing its own operations does not clearly beat random. `qwen` picks Reflect 44% of the time.
- **Retention.** 4 solves happened in the arms where the newest formula always becomes the belief (qwen, told, random); 3 of the 4 were overwritten again. The 2 solves in `cycle` were kept, because software refuses to Revise a formula with no mismatches. Numbers this small show a pattern, not a rate.
- **Correction to how this was first read** (a ChatGPT review described Qwen as "destroying its own discovery", with 99.9% on Revise at the step after the solve): the operation prompt never told Qwen whether its formula fit the observations, so it could not have chosen to keep it; and `random`, which has no judgment at all, also lost its solve. That is what the overwrite rule does, not evidence of an executive decision. It is open whether Qwen would keep a fitting formula if told it fits (`predictive`, below).
- **The vestibule detects repetition, including repetition of being right.** Calibration is now -0.12 [-0.18, -0.07] over 93 episodes: alarm steps are followed by less progress. But "the text is identical to the last step" gives -0.085 [-0.14, -0.02], the same effect; among steps where the formula changed the alarm gap is -0.03 [-0.13, +0.07], and among steps with a formula at accuracy 0 it is +0.03 [-0.08, +0.13]. The alarm adds nothing beyond "it said the same thing again", and it fired on 82% of the 50 steps where the formula was fully right. As a stuck detector it does not work, as expected for geometry of written actions.

### New arms and a mechanistic check

- `predictive`: like `qwen`, but the prompt says how many observations the current formula fits ("fits 3 of 3 observations"). Tests whether information alone stops it overwriting a good formula.
- `protected` (assisted): the belief is the best-fitting formula Qwen has ever written (earliest wins ties); a worse new one appears as "last tried" and cannot overwrite it. Tests whether software retention is what is needed.
- New report table: best accuracy ever, final, knowledge loss (best minus final), solves, solves lost, first solve step.

        python3.13 -u discover.py --arms qwen predictive protected cycle random --seeds 3

- `fitprobe.py` asks whether Qwen has any internal sense that a formula fits the evidence, with no software in the loop. Each rule formula is shown under evidence that fits it and evidence that contradicts it (so the signal cannot be a liking for "a*b"); a probe on the hidden state is trained on other rules' evidence and tested on a held-out rule; it is compared with asking the model "does it fit?". Pre-registered: an internal signal is present if the within-formula AUC has CI lower bound above 0.5 at some block and the probe beats the behavioural answer. Best block is chosen after the fact: an upper bound. A planted-signal test finds a planted signal and reports none on noise.

        python3.13 -u fitprobe.py

Not built: an "Aha" event signal (error drop x constraint satisfaction x representation change) and phase-coherence measures from a ChatGPT proposal. The first is arithmetic on quantities the software already computes (mismatches, agreement), so it would say nothing about Qwen; the second fires on any fluent token run unless heavily controlled. `fitprobe.py` is the version of that question that can come out negative.

Limits: 12 rules is small and 3 of them are easy for any model that guesses; invalid outputs (no parseable pair or formula, a repeated or unavailable pair) waste the step and are counted; the vestibule embeds short strings like "a=3, b=4", where it has little to read. Only the tiny-model tests have run.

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
