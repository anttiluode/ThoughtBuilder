# Signal Atlas — building a predictive model

Open **index.html** directly or publish the repository root with GitHub Pages. No build, external assets or inference service needed. The built-in replay is a real seeded random-policy simulation, not a Qwen recording. Click worlds or use the selector to inspect evidence; Follow tests returns to the active world. Load run reads a JSON locally without uploading it.

## Windows, from ThoughtBuilder

With the same Python environment as tb.py:

```bat
python3.13 -u construct.py --live
```

Open http://127.0.0.1:8019/?live when printed. The local server serves the project on loopback only. Leave the console open; press Enter when finished. Live mode adds a one-second pause per step so you can watch. Without --live the same experiment runs without pauses. For a CPU smoke test without torch or model weights:

```bat
python3.13 -u construct.py --policy random --live
python3.13 -m unittest test_construct
```

Results: runs/YYYYMMDD-HHMMSS-construction/qwen.json and matched random.json and split.json. Use Load run to replay. For a public link see below. construction-live.json is a transient local file, not needed on Pages.

## What is actually learned?

Each of seven relays has a hidden rule drawn without replacement from 18: two of four signals, combined with AND, inclusive OR or XOR. The learner treats relays independently. There are nine possible probes per relay; all 18 rules have distinct signatures across those probes. Six different patterns per relay are permanently reserved for evaluation. Each step:

1. Software offers up to six untried, informative world/input combinations. It spreads slots across unresolved worlds, allowing a return to any previously visited world offered. It never uses the true rule to choose the menu.
2. Qwen chooses a probe by letter using the offered worlds' evidence and current hypotheses. Its current rule forecasts the result **before** the simulator reveals it.
3. Software eliminates inconsistent rules. Qwen selects a working hypothesis from the surviving rules, or the sole survivor is installed automatically. Initial guesses are random. All evidence is kept outside the model. There is no weight training, hidden-state map, or free-form invention of laws.
4. The evaluator counts correct predictions on the same 42 reserved cases after every step. Neither their outcomes nor scores are in model prompts. An exact rule requires a single survivor, not just perfect prediction. The animation shows guesses, not ground truth or neural activations. Bright source dots show the current test inputs while following tests; the two paths encode the current rule, not necessarily the inputs tested.

Random samples a menu entry; split maximizes the smaller of the two remaining rule counts, i.e. worst-case hypotheses eliminated on the chosen relay. Both retain a consistent guess, otherwise select a random survivor. Compare whole policies, not isolated effects of Qwen's probe selection. The same seed gives the same world and initial guesses, not identical subsequent menus. Because even random gets informative probes, eventual success isn't evidence of model reasoning. Compare **mean correct over budget**, steps to confirmation and final accuracy across multiple seeds at fixed budgets (e.g. --steps 18 --seed 43). Completed runs carry their final score through unused budget. 42 outcomes share seven rules; don't treat these as independent trials.

## Optional public replay

Copy a completed qwen.json to **featured.json** in the project root and commit it. Share the Pages URL with **?featured** appended. Only publish runs you intend to make public. The ordinary URL always opens the random demo.
