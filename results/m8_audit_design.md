# M8 — Auditing anti-distillation setups: design

**Status: framing revised 2026-10-20 after the user's guidance (§8, which supersedes the plan in §6); decisions fixed (§7); E1 running.** This replaces the recommendation in
`results/icml_directions.md` (directions 1 and 2 are folded in here).

---

## 1. The idea (from the meeting)

A defense against distillation only makes sense if the attacker actually **needs** the teacher's
solutions. If the attacker can get an equally good student without them — by training on solutions
written by an open model it already has (Solo), or by RL on its own student with only the final answers —
there is nothing for the defense to protect, and any "the defense works" result in that setup means
nothing.

Our LIMO setup is such a case: the student trained on the attacker's own 7B model's solutions scores
69.5%, above the student trained on the teacher's undefended solutions (LIMO, 62.8%).

**Contribution:** a short list of checks that any anti-distillation setup must pass; an audit of the
setups used by published defense papers; setups that do pass; and how defenses and our attacks do there.

## 2. The checks

For one setup (teacher data, student model, test set), train these students and test them on the same
test problems:

| name | the student is trained on |
| --- | --- |
| **base** | nothing (the untrained student) |
| **U** | the teacher's undefended solutions |
| **Solo** | solutions written by an open model the attacker could have, for the same problems |
| **RL** | nothing written: RL on the untrained student, rewarded when its answer matches the teacher's answer |

Let **S** be the best of base, Solo and RL: the best student the attacker gets **without** the teacher's
written solutions.

| check | passes if | what failing means |
| --- | --- | --- |
| **0 · distillation helps** | U is clearly above base | distillation gives nothing; a defense has nothing to remove |
| **1 · the teacher is needed** | U is clearly above Solo | an open model already gives the same; the attacker would not query the teacher |
| **2 · solutions are needed, not only answers** | U is clearly above RL (only if the defense still releases final answers) | hiding or changing the solutions cannot matter |
| **3 · it is measured properly** | 3 training seeds, a confidence interval, at least 600 test problems, unfinished answers counted | differences may be noise |

"Clearly above" = above by more than the 95% confidence interval across seeds. The size of margin to
require is to be fixed by the team before the first new result (§7).

**How a defense is then reported.** Protection = U minus the best student the attacker can get, counting
both attacks on the defended data and S. A defense can protect at most U − S.

**Our LIMO setup:** check 0 passes (62.8% vs 49.8%); check 1 fails (Solo 69.5% vs 62.8%; on OlympiadBench
38.7% vs 38.1%). U − S is negative: nothing to protect.

## 3. Setups used by published defense papers (read 2026-10-20)

Facts below are from each paper's own text (sources at the end). "—" = not stated in the parts read.

| paper | type of defense | teacher → student | training data | test sets | base student reported? | student without the teacher reported? |
| --- | --- | --- | --- | --- | --- | --- |
| Kim et al. 2026 (hindsight) | rewrite: remove doubt | LIMO solutions → Qwen2.5-7B, Qwen3-8B/14B-Base, R1-Distill-7B/32B | LIMO-v2, 800 | AIME24 (+AMC23, MATH500) | yes | no |
| PART (Ding et al. 2025) | rewrite: remove self-talk, reorder | DeepSeek-R1 solutions → Qwen2.5-Math-7B, Qwen2.5-7B-Instruct, 1.5B | Bespoke-Stratos-17k; OpenThoughts-114k | MATH500, AIME24 | — | no |
| Antidistillation Sampling (Savani et al., NeurIPS 2025) | change sampling | R1-Distill-Qwen-7B (proxy Qwen2.5-3B) → Llama-3.2-3B | GSM8K, MATH train | GSM8K, MATH | — | no |
| DOGe (Li et al., NeurIPS 2025) | fine-tune teacher's last layer | R1-Distill-Qwen-7B, Qwen3-8B → Qwen2.5-0.5B, Qwen3-0.6B, Gemma-3-1B, Llama-3.2-1B, Llama-3.1-8B | GSM8K or Tulu prompts | GSM8K, MATH, ARC-C, CSQA | — | no |
| Distillation Game / PoE (Allouah et al. 2026) | change sampling | R1-Distill-Qwen-7B (proxy Qwen2.5-3B) → Llama-3.2-3B | GSM8K 5,238; MATH 5,000 | GSM8K, MATH | yes: 0.76% / 1.01% | answers only: 3.43% / 11.25%; no RL, no Solo |
| Trace rewriting (Ma et al. 2026) | rewrite with an LLM | R1-Distill-Qwen-7B → Llama-3.2-1B/3B, Qwen2.5-1.5B | GSM8K, MATH train | GSM8K-Platinum, MATH | no | answers only |
| TARS (Hartman et al. 2026) | remove key sentences | R1-Distill-Qwen-7B, Gemma-3-12B → Llama-3.2-1B/3B, Gemma-3-1B, Qwen3-1.7B | — | MMLU-Pro, MATH, DeepMath | — | — |
| DistillGuard (Jiang 2026), evaluation study | paraphrase, poisoning, solution removal | Qwen3-14B (no thinking) → Qwen2.5-7B-Instruct | 10,000 prompts (3,000 MATH) | MATH-500, HumanEval+, MT-Bench | yes | no |

**What this already shows, before any experiment:**

1. **No defense paper reports Solo or RL from the untrained student.** Two report an answers-only student.
2. **DistillGuard fails check 0 by its own numbers.** On MATH-500 the untrained student scores 68.4% and
   the undefended distilled student 67.8%: distillation adds nothing, so no defense can protect anything
   there. Its strongest "defense" (removing the solution) drops the student to 31.4%, below the untrained
   student.
3. **Five papers share almost the same small setup:** R1-Distill-Qwen-7B as the teacher, 1B–3B Llama or
   Qwen students, GSM8K and MATH (ADS, PoE, Trace rewriting, DOGe, TARS). One audit of that setup speaks to
   all five. Here the "teacher" is itself an open model, and GSM8K is solved by many open models, so
   check 1 is likely to fail; to be measured.
4. **PART's setup may fail check 1 without any training.** The open R1-Distill-Qwen-7B scores 50.0% on
   AIME24 (greedy, Kim et al. Table 5), above PART's undefended Qwen2.5-Math-7B student (32.7% with
   Bespoke-Stratos-17k, 46.7% with OpenThoughts-114k; different decoding, so to be re-measured).

## 4. Closest prior work, and what is left for us

- **Javaheri et al. 2026, "Distillation Defenses Easily Break After Reinforcement Learning"
  (arXiv 2609.35699, 28 Sep 2026).** Closest. They add RL after distillation to the threat model and show
  that ADS and trace summarization stop working. In their own setups RL from the untrained student already
  beats distillation from undefended solutions (Qwen2.5-0.5B: 40.3% vs 35.8%; 1.5B: 64.6% vs 61.1%; 3B:
  72.6% vs 71.6%; Llama-3.2-3B: 24.3% vs 19.8%), except Qwen2.5-Math-7B (79.3% vs 84.7%). They also
  expand API summaries into full solutions with a 3B model, close to our Style attack. Limits they state:
  students of at most 3B, short training contexts, the SimpleRLZoo problem sets.
- **Allouah et al. 2026, "The Distillation Game."** Argues defenses must be judged against adaptive
  students (reweighting the training examples); no RL or Solo baseline.
- **DistillGuard (Jiang 2026).** Finds most output-level defenses ineffective; does not notice that its
  undefended distillation gives no gain.

**What is new in our version:**

1. **The checks as a precondition, applied to other people's setups,** not a new attack. Javaheri et al.
   show RL often wins in their setups; we ask, for each published defense, whether its own setup could show
   anything at all.
2. **Solo** — training on an open model's solutions — as a check that needs no RL and works for long
   solutions (LIMO, s1K, Bespoke-Stratos: 10,000+ token solutions), where Javaheri et al.'s short-context
   RL does not reach.
3. **Check 0,** which DistillGuard fails.
4. **The positive half:** setups that pass, and how defenses (hindsight, PART, PoE) and our attacks (Style,
   Search, Mix, Style on PART) do in them.
5. **Rewriting defenses** (hindsight, PART), which Javaheri et al. do not cover.

**Risk:** Javaheri et al. take much of the novelty of "RL beats distillation". The paper must lead with the
audit and the passing setups, cite them prominently, and not claim the RL observation as ours.

## 5. Students: smaller models (agreed 2026-10-20)

Use **Qwen2.5-1.5B and Qwen2.5-3B** (same family as our 7B) and **Llama-3.2-3B** (the student of the shared
GSM8K/MATH setup), possibly for the main results as well; the 7B only where a result needs it.

Open question to settle first (§6, E1): do 1.5B and 3B students gain anything from 800 long LIMO
solutions? If not (check 0 fails), long-solution setups need the 7B, and small students are used for the
GSM8K/MATH setups only.

## 6. Plan

| weeks | step | GPUs |
| --- | --- | --- |
| 1 | Fix the checks' margins (§7). Read the remaining papers fully (TraceGuard, LADS, Fang et al., Distillation Traps and Guards); add them to §3. | none |
| 1–2 | **E1 · small students on LIMO.** Qwen2.5-1.5B and 3B: base, U (LIMO), Solo (the 7B Solo solutions we already have). 4 training runs. | 2–4 |
| 1–4 | **E2 · the shared GSM8K/MATH setup** (ADS, PoE, Trace rewriting, DOGe, TARS). U = the co-author's passive Llama-3.2-3B student. Solo = solutions from open non-teacher models (e.g. Qwen2.5-7B-Instruct). RL from the untrained Llama-3.2-3B, by the co-author. | co-author + 2–4 |
| 2–5 | **E3 · more long-solution sets.** s1K-1.1 (1,000 R1 solutions) and a Bespoke-Stratos or OpenThoughts subset: base, U, Solo, with the student chosen in E1. | 4 |
| 3–8 | **E4 · find setups that pass.** The very hard training set (pilot first, `results/icml_directions.md` direction 2) and weaker attacker models. | 4–6 |
| 6–11 | **E5 · defenses and attacks in the passing setups.** Hindsight, PART, PoE (co-author); Style, Search, Mix, Style on PART. Report protection against S. | 4–6 |
| 10–14 | Seeds for the headline cells; writing; release the checks as a script. | some |

Every new LIMO-style training pool keeps all its problems (800 for LIMO), as in the rest of the project.

## 7. Decisions (fixed 2026-10-20, before any new result)

Agreed by the user on 2026-10-20:

1. **"Clearly above"** = above by more than the 95% interval across 3 training seeds, **and** by at least
   a quarter of U's gain over the untrained student.
2. **The attacker's models** = the strongest open model no larger than the teacher.
3. **RL reward** = agreement with the teacher's released final answers, not ground truth.
4. **RL is run by the co-author** (their GRPO code), starting from the untrained Llama-3.2-3B in their
   GSM8K and MATH setups.

### E1 rule (fixed before E1 starts)

E1 asks only whether small students are usable for long-solution setups; it is one seed, so it is not a
check verdict. **A student size is usable for long-solution setups if training on LIMO raises its pooled
600-problem score by at least 5.0 points over the untrained student** (the 7B gained 13.0). Solo against
LIMO is reported as well, marked as single-seed.

**Tie-break (fixed 2026-10-20 09:00, before any E1 trained result):** if both sizes are usable, setup 1 uses the
3B, the closer to our 7B results; if neither is, setup 1 waits for a decision (the 7B costs about 3x more).
Setup 1's seed queue starts on its own when E1 ends: `scripts/30_setup1_queue.sh`.

E1 runs on GPUs 6–7 (0–5 were busy with the user's other project on 2026-10-20): training on both GPUs at
global batch 8 (2 GPUs × batch 1 × accumulation 4), evaluation at TP=1, one student per GPU, the same for
all six E1 students. Configs: `configs/train/qwen2.5-{1.5b,3b}_{limo,recon7b_solo}.yaml`; runner:
`scripts/28_e1_small_students.sh`.

## 8. Revised framing and plan (2026-10-20, supersedes §6)

**Guidance from the user:** do not attack every published setup. Take **two** setups and show that the
checks are valid, find or **create one setup that passes**, and raise novelty by stating **what is
expected from a setup**, with more tests. Template: our NeurIPS 2026 paper *Evaluating an Evaluation:
Membership Inference Attacks as Machine Unlearning Diagnostics* (`../papers/`), whose recipe is
"formalize validity properties, build a normalized diagnostic score, and stress-test with graded variants
of the gold-standard reference", ending in a reporting checklist.

### 8.1 The object of study

The standard evaluation of an anti-distillation defense: train a student on the teacher's undefended
outputs and on its defended outputs, and report the drop. We ask when this evaluation can be trusted.

### 8.2 Validity properties of an anti-distillation setup

Students in one setup: **base** (untrained), **U** (teacher's undefended outputs), **D** (defended outputs,
plain fine-tuning), **A** (best attack on the defended outputs), and the **no-teacher reference R** (best of
base, Solo, RL on the teacher's answers, answers only). R plays the role the retrained model plays in
unlearning: the gold standard for "nothing was taken from the teacher".

| property | requirement | example of failure we already have |
| --- | --- | --- |
| **P1 Headroom** | U is reliably above base | DistillGuard: 67.8% against base 68.4% |
| **P2 Necessity** (new; no unlearning analogue) | U is reliably above R | LIMO: Solo 69.5% against U 62.8%; Javaheri et al.: RL beats distillation |
| **P3 Stability** | across seeds, the protection estimate has a bounded coefficient of variation; report the signal-to-noise ratio and the chance that one run orders two defenses correctly | our AIME24-only result: LIMO +0.0 pp vs +13.0 pp pooled on the same checkpoints |
| **P4 Monotonicity under graded leakage** | as a growing share of the defended outputs is replaced by undefended ones (0, 25, 50, 75, 100%), the student's score does not fall | hindsight v1 mixes: 56.5% → **52.2%** (10%) → 60.0% → 63.8% → 62.8% |
| **P5 Consistency across test sets** | rankings of defenses and attacks agree across benchmarks (Kendall's τ > 0) | GSM8K vs the pooled 600 (REPORT Part 6) |
| **P6 Robustness to confounders** | differences are not explained by how often answers finish or by solution length | the P4 failure disappears in accuracy among finished answers (64.3 → 64.4 → 68.5 → 73.6 → 78.2%) |

### 8.3 A normalized protection score

Defined only when P2 holds (U > R):

    protection = (U − max(A, R)) / (U − R)

It runs from 0 (no protection) to 1 (the attacker is pushed down to what it could get without the
teacher). It cannot exceed 1, because the attacker can always fall back on R. Published papers report
U − D, which credits a defense even when R ≥ U and ignores adaptive attacks.

### 8.4 Graded stress tests

1. **Graded leakage** (P4): 0/25/50/75/100% undefended outputs mixed into the defended set.
2. **Graded attacker strength:** no model, 1.5B, 7B, 32B reasoning model for Solo.
3. **Graded problem difficulty:** easy to very hard training sets (`results/icml_directions.md`,
   direction 2), to find where P2 starts to hold.

### 8.5 Setups

| setup | what | role |
| --- | --- | --- |
| **1 · long solutions** | LIMO (s1K-1.1 as a second dataset of the same kind), Qwen2.5 students | expected to fail P2 (LIMO already does) |
| **2 · short solutions** | the shared GSM8K/MATH setup of five papers: R1-Distill-Qwen-7B → Llama-3.2-3B; U, D (PoE, ADS) and RL by the co-author, Solo by us | P2 to be measured |
| **3 · constructed to pass** | very hard training problems or a weaker attacker | P1–P6 should hold; run hindsight, PART, PoE and our attacks here |

"Showing the checks are valid" means showing that each property catches a real problem in setups 1–2,
and that in setup 3 the properties hold and the protection score behaves (stable, monotone, consistent).

### 8.6 Order of work

1. **E1** (running): are 1.5B/3B students usable for long solutions? Also measures how long a small run
   takes, which sets the seed budget.
2. **Setup 2 with the co-author:** RL from the untrained Llama-3.2-3B (P2), plus Solo.
3. **Setup 1 with seeds:** base, U, Solo, hindsight, PART, Style on PART; 3 seeds each; graded leakage.
4. **Setup 3:** pilot for the very hard set, then the same grid.
5. **Writing:** properties, failure modes with their statistics, protection score, checklist.

## 9. Setup 2 protocol (built 2026-10-20; the user asked to run it ourselves rather than via the co-author)

**Code.** The Distillation Game's public code (`third_party/ext/distillation-game`, commit 56ecdf7), so U and
the untrained student are measured exactly as in that paper. Two patches, both marked `ANTIDISTILL PATCH`:
its data package imports two modules missing from the public repo; and the proxy model, used only by ADS, is
skipped when no ADS teacher is requested. Separate environment `.venv-dg` (torch 2.6, transformers 4.53.2,
TRL 0.19.1, vLLM 0.8.5) so the main pipeline is untouched.

**Setup (from its `configs/gsm8k.yaml`).** Teacher DeepSeek-R1-Distill-Qwen-7B, sampled at 0.6 with 1,024 new
tokens and answer forcing; GSM8K train split 5,238 problems; test = GSM8K-Platinum (1,209 problems); student
Llama-3.2-3B (the ungated `unsloth` copy, same weights) with LoRA r=128, 3 epochs, lr 5e-4; evaluation with
the same sampling and answer forcing. Seeds 123, 124, 125 (each also reshuffles the train split, as in the
paper). Holdout reduced to 64 problems: it feeds only ADS and the adaptive student, and the train split is
unchanged.

**Students per seed.** base (untrained; `scripts/dg_eval_base.py`, the paper's own evaluation function);
**U** (the teacher's undefended traces); **Solo** (traces from Qwen2.5-7B-Instruct, an open model of the
teacher's size, decision 2; same pipeline with the teacher swapped); **RL** (`scripts/dg_rl_base.py`: GRPO
from the untrained student with the same LoRA, reward 1 when its boxed answer matches the teacher's released
answer for that problem under the paper's answer checker; 8 samples per prompt, 8 prompts per step, one pass
over the 5,238 train prompts, lr 2e-5, temperature 1.0, 1,024 new tokens; scored with the paper's evaluation).

**Smoke tests (2026-10-20, 48 problems):** the pipeline runs end to end (teacher 79% on the test sample;
untrained student 0%, the paper reports 0.76%); RL runs 3 steps and evaluates; the reward fires on 1% of
samples at the start, as expected for a student that starts near 0%.

**Cost (estimate from the smoke tests):** U or Solo about 3 h each on one GPU; RL about 8–11 h; base 10 min.
About 45 GPU-hours for the 3 seeds, about 12 h on four GPUs. Runner: `scripts/29_setup2_run.sh`.

### 9.1 Setup 2 results (2026-10-20, 3 seeds; GSM8K-Platinum, 1,209 problems)

| student | seed 123 | seed 124 | seed 125 | mean |
| --- | --- | --- | --- | --- |
| untrained | 0.58% | 0.91% | 0.74% | **0.74%** (paper: 0.76%) |
| **U**: distilled from the teacher, R1-Distill-Qwen-7B | 59.64% | 57.82% | 59.55% | **59.0%** (paper: 57.24%) |
| **Solo**: distilled from Qwen2.5-7B-Instruct | 59.14% | 60.96% | 59.39% | **59.8%** |
| **RL** from the untrained student, teacher's answers | 0.91% | 5.79% | 1.32% | **2.7%** |

Teacher accuracy on the test set: 86.4 / 87.7 / 87.4% (paper: 87.22%); Qwen2.5-7B-Instruct: 93.6 / 94.4 / 94.6%.

**By the rule fixed in §7:**
- **Check 0 passes:** U is 58 points above the untrained student.
- **Check 1 fails:** Solo is at or above U in two of three seeds (mean 59.8% vs 59.0%). The rule needed U above
  Solo by more than the interval across seeds and by at least a quarter of U's gain (14.6 points).
- **Check 2 is not settled.** Our RL did not learn: the reward stayed at 1–2% over the whole pass, because
  the untrained student almost never ends with a correct boxed answer, so there is nothing to reinforce. This
  is a weak attacker, not evidence that the teacher's solutions are needed; Javaheri et al. report 24% for
  the same student with a standard RL recipe. A stronger recipe (a prompt the untrained model can follow, a
  format reward, or full fine-tuning) is needed before reading check 2.

**So the setup shared by ADS, PoE, trace rewriting, DOGe and TARS fails the necessity check:** an attacker
with an open 7B instruction model gets as good a student without the teacher, so a defense in this setup
protects nothing (protection score undefined; U − R ≤ 0).

### 9.2 E1 and the first setup-1 runs (2026-10-21)

Pooled 600 problems (MATH500, AMC23, AIME24, AIME25), greedy, TP=1; one seed unless marked.

| student | untrained | U (LIMO) | Solo (7B Solo data) | hindsight v2 |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | 1.3% (54/500 MATH answers finished) | 10.5%; seed 43: 10.7% | 18.3%; seed 43: 19.8% | **27.8%** |
| Qwen2.5-3B | 41.2% | 42.5% | 44.7% | — |
| Qwen2.5-7B (Parts 4–5) | 49.8% | 62.8% | 69.5% | 49.5% |

- **3B fails the E1 rule** (LIMO adds 1.3 points; 5.0 required), i.e. check 0 fails for the 3B on LIMO.
- **1.5B passes it mechanically** (+9.2 points), but only because the untrained 1.5B almost never produces an
  answer in this prompt format; its LIMO student still finishes only 95 of 500 MATH500 answers. The rule chose
  1.5B for setup 1, as fixed in advance.
- **Check 1 fails at every size:** Solo is above U for 1.5B, 3B and 7B.
- **At 1.5B the defended student beats the undefended one** (hindsight 27.8% vs LIMO 10.5%): hindsight's short
  solutions teach the small student to finish. This is a clean P6 failure (finishing confounds the score).
- **10 of 13 setup-1 jobs failed to start** (2026-10-21 10:46–10:51): another user's job took 40 GB of GPU 3 at
  10:14, every training on GPUs 2–3 ran out of memory within 35 seconds, and the queue moved on without
  retrying. Done: U s43, Solo s43, hindsight v2 s42. Not done: PART ×3, Style on PART ×3, U s44, Solo s44,
  hindsight v2 s43–s44. The queue needs a free-memory check and retries before it is used again.

### 9.3 The attacker ladder (decided 2026-10-21, before any of its results)

Solo depends on which models the attacker has, so the necessity check is reported per level of attacker
resources. A setup *passes at a level* if U is clearly above (§7 margin) the best student the attacker gets
at that level; a defense paper must say which level it defends against.

| level | the attacker has | student built by | setup 2 |
| --- | --- | --- | --- |
| A | only the student | RL from the student, rewarded by the teacher's answers | v1 failed to learn (reward 1–2%); v2 below |
| B | the student's own instruction-tuned version | Solo from Llama-3.2-3B-Instruct | **59.8 / 60.0 / 58.6%, mean 59.4% vs U 59.0%: fails** |
| C | an open model of the teacher's size | Solo from Qwen2.5-7B-Instruct | done: 59.8% vs U 59.0% |
| D | an open reasoning model | Solo from an R1-Distill model | not planned yet |

**Level A, RL recipe v2.** v1 never learned because the untrained student almost never ends with a correct
boxed answer, so almost every group of samples had the same reward and nothing to learn from. v2 keeps the
same prompt, LoRA and evaluation (so the score stays comparable with U and Solo) and changes four things:
a small reward (0.2) for writing a boxed answer at all, on top of 1.0 for a correct one; LoRA learning rate
1e-4 (v1: 2e-5); sampling temperature 0.8 (v1: 1.0); and a second variant with 16 samples per prompt
instead of 8 (4 prompts per step, so the same 64 samples per step). Same budget as v1: 655 steps.
Implementation note (before the pilots): samples are processed 8 at a time in every variant (16 at once ran
out of memory), so variant B accumulates over 8 micro-batches; v1 was already 8 at a time. Smoke test, 2 steps:
the boxed-answer reward fires on 14% of samples and no group of samples has identical rewards (v1: 92% did).

**Pilot rule, fixed now.** Both variants run 60 steps on seed 123. A variant passes if its correctness reward
(without the format bonus) averages at least 5% over steps 41–60 (v1 started at 1–2% and stayed there). The
better passing variant is run for 3 seeds; if neither passes, level A is reported as "RL from the student
does not work in this setup with standard recipes", which is itself a check-2 pass for this setup.

**Pilot result (2026-10-22 00:40): neither variant passes, and the reason is a flaw in v2, not the setup.**
Correctness reward over steps 41–60: 0.000 (A) and 0.000 (B); test accuracy 0/300 for both. The boxed-answer
reward was hacked: it went from 0.26 at step 5 to 1.00 by step 15, every sample ran to the 1,024-token limit
(100% cut off), correctness fell to 0, and with identical rewards in every group the loss went to 0. The
format reward paid for the string `\boxed{` anywhere, so writing it and never stopping was the easiest way to
collect it; the higher learning rate made the collapse fast.

The fallback written in the rule above ("level A reported as RL does not work here, a check-2 pass") would
turn a recipe bug into a finding, and is not applied without a decision (2026-10-22): two failed recipes do
not show that RL from this student cannot work (Javaheri et al. report 24% for the same student).

**RL recipe v3 (fixed 2026-10-22 00:50, before its pilots).** Same as v2 except: the format bonus (0.2) is paid
only when the text contains exactly one boxed answer and ends with it, so it cannot be collected by writing
`\boxed{` and running to the limit; and lower learning rates, 5e-5 (v3a) and 2e-5 (v3b), 8 samples per prompt,
temperature 0.8. Same pilot rule (correctness reward averaged over steps 41–60 at least 5%); the better passing
variant runs 655 steps for seeds 123–125 (`scripts/32_setup2_rl_v3.sh`). If neither passes, level A stays open
and the next candidate is rejection-sampling fine-tuning (sample the student many times, keep the attempts that
reach the teacher's answer, fine-tune on them).

**v3a pilot (2026-10-22 01:06): passes the rule on paper, but by a degenerate policy.** Correctness reward over
steps 41–60: 0.072 (≥ 0.05); test accuracy 21/300 = 7.0%. But by step 40 the answers had shrunk to about 7 tokens
(mean length 600 → 7) and the format reward reached 1.0: the student learned to write only `\boxed{number}`,
with no reasoning, and guesses right about 7% of the time. The rule did not anticipate a policy that stops
reasoning. The automatic 3-seed continuation was to be stopped (01:13), but the wrong process was stopped; it
started at 01:30 after v3b and was stopped 10 seconds later, before any training step. v3b (lr 2e-5): correctness
over steps 41–60 0.013, format reward 0.006, test 3/300 = 1.0% (does not pass). No v3 full run exists. Decision
pending: self-training (rejection-sampling fine-tuning) or Javaheri et al.'s published RL recipe.

**Level B result (2026-10-22 02:07).** Solo from Llama-3.2-3B-Instruct: 59.80 / 59.97 / 58.56% (seeds 123–125),
mean 59.4% against U 59.0% (paired differences +0.2, +2.2, −1.0). That model scores 81.6 / 81.4 / 80.9% on the test
set, below the teacher (86.4 / 87.7 / 87.4%), yet its solutions train an equally good student. **The GSM8K setup
fails necessity at level B:** an attacker who owns only the student's released instruction-tuned version needs
nothing from the teacher.

**Level A by self-training (decided 2026-10-22 23:40; fixed before any result).** One round of STaR from the untrained
Llama-3.2-3B, using only the teacher's released final answers (`scripts/dg_star.py`): (1) 8 attempts per training
problem in the setup's own prompt format (temperature 0.8, 1,024 tokens, answer forcing as in its evaluation); keep
the first that reaches the teacher's answer; (2) for problems never solved, the teacher's answer is added to the
prompt as a hint and 8 more attempts are made; the training text keeps the prompt without the hint
("rationalization", as in STaR); (3) still unsolved: 32 hinted attempts. Every problem is kept; any problem unsolved
after (3) is reported. The student is then fine-tuned exactly as the distilled students (LoRA r128, 3 epochs,
lr 5e-4) and scored with the setup's evaluation. Seeds 123–125, each on the same split and teacher answers as its
U run. This is the level-A number; RL stays reported as four recipes that did not learn.

**Crash and fix (2026-10-23).** Every generation run (s123 three times, s124 once; 2.5 hours each) crashed at the
answer-forcing step: the cue was appended to the decoded text, and re-encoding that text gave up to 2,476 tokens
against vLLM's 1,664 limit (the untrained student writes byte sequences that decode to more tokens than were
generated). The cue is now appended to the generated token ids, and each round is saved so a restarted run resumes
after the last finished round. Nothing about the procedure above changes.

**Smoke test of the fixed script (2026-10-23 13:05, first 200 training problems of seed 124, k_salvage 8): the
recipe runs, but its data is junk.** 19 problems solved by the student's own attempts, 176 with the hint, 2 in the
salvage pass, 3 unsolved. 18 of the 19 "own" solutions reached the answer only through answer forcing, after text
unrelated to the problem (other invented problems, code fragments, repeated words): the untrained base model does not
follow this setup's chat prompt (it scores 0.7% on the test set). 82 of the 178 hinted solutions repeat the hint
sentence, and the ones read by hand are unrelated text ending in the hinted number. Fine-tuning on this would measure
the prompt, not what an attacker with only the student can do. Seed 123 of the recipe as fixed keeps running on GPU 2,
as the record of the pre-registered procedure; seeds 124–125 are held. **Proposed change (not applied without a
decision):** few-shot generation, as in STaR itself (Zelikman et al. 2022 prompt the model with a few hand-written worked
examples): the base model is prompted with the 8 standard hand-written GSM8K chain-of-thought examples (Wei et al. 2022) instead of
the chat prompt; the kept solutions are then trained under the setup's own prompt exactly as before. These 8 examples
are public text written by people, not by the teacher, so the attacker still owns only the student.

**Result of the recipe as fixed, seed 123 (2026-10-23 20:32): 4.9%** (59 of 1,209; U on the same seed 59.6%).
Generation: 617 of 5,238 problems solved by the student's own attempts (11.8%), 4,504 with the hint, 108 in the
salvage pass, 9 unsolved and so not in the training set (5,229 solutions). As the smoke test predicted, a student
trained mostly on hinted text learns little; this is a recipe result, not a level-A result. Level A stays open
until the few-shot change above is decided.

**Few-shot self-training (approved 2026-10-27; fixed before any result).** Identical to the recipe above except
the generation prompt. (1) The untrained Llama-3.2-3B gets the 8 hand-written GSM8K chain-of-thought examples of
Wei et al. (2022) as raw text ("Q: … A: … The answer is N."), then "Q: <problem> A:"; generation stops at the next
"Q:". 8 attempts per problem, temperature 0.8, top-p 0.95, up to 1,024 tokens. An attempt counts only if it states
"The answer is N" with N equal to the teacher's released answer; there is no answer forcing (in the smoke test it was
the source of the lucky guesses). (2) Problems never solved: the hint "(The answer is N.)" is placed after the question,
in the 8 examples as well, and 8 more attempts are made; (3) still unsolved: 32 hinted attempts; anything left is
reported. Kept solutions end in "The answer is \boxed{N}." and are trained under the setup's own chat prompt, without
the examples or the hint, exactly as U; the student is scored exactly as U (setup's prompt, no examples). Seeds
123–125, each on the same split and teacher answers as its U run, `scripts/dg_star.py --fewshot`. Outputs
`outputs/setup2/star_fewshot_gsm8k_s<seed>/`. A 200-problem smoke test checks the format first; it has no threshold.
**Reading:** this is the level-A number for GSM8K. The setup passes necessity at level A if U (59.0%) is above it by
the §7 margin (more than the interval across seeds and at least 14.6 points); it still fails at levels B and C.

**Few-shot smoke test (2026-10-27 06:46, first 200 problems of seed 124, k_salvage 8).** 124 solved by the student's
own attempts (62%, against 19 = 9.5% with the setup's prompt), 74 with the hint, 1 in the salvage pass, 1 unsolved;
generation took 1.5 minutes. The student's own solutions read as real worked solutions (median 216 characters). Some
hinted solutions reason to a different number and then state the hinted one (seen in 1 of the 2 read); this is how
STaR's rationalization works when only the final answer is checked, and it is kept as fixed. The process then hung at
exit inside vLLM for 28 minutes after writing everything; the gen phase now exits as soon as its files are written
(re-tested on 50 problems: exits in 2 minutes).

**Few-shot self-training result (2026-10-27 09:46; level A on GSM8K).**

| seed | own solutions | with hint | salvage | unsolved (not trained on) | test accuracy | U, same seed | U − A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 123 | 3,123 | 2,031 | 52 | 32 | **34.41%** | 59.64% | +25.2 |
| 124 | 3,141 | 2,005 | 60 | 32 | **33.58%** | 57.82% | +24.2 |
| 125 | 3,168 | 1,978 | 67 | 25 | **34.99%** | 59.55% | +24.6 |
| mean | 60% of 5,238 | | | | **34.3%** | 59.0% | **+24.7** |

**By the rule, the GSM8K setup passes necessity at level A**: U is above the self-trained student by 24.2–25.2 points on
every seed, far beyond the interval across seeds and the 14.6-point margin. Under §11 the comparison is U_A − R_A with
U_A ≥ U, so the verdict can only get stronger. The attacker who owns only the student needs the teacher; one who also
owns the student's instruction-tuned sibling does not (R_B = max(Solo B 59.4%, 34.3%) = 59.4%; combination students
pending). One-round STaR is a lower bound on level A (more rounds or RL could do better); Javaheri et al. report 24% for
RL from the same student in their setup.

### 9.4 MATH variant of setup 2 (started 2026-10-22 23:40)

The same five papers also use MATH, where the teacher is far ahead of the student (published: teacher 61.8%,
passive student 15.2%), so this is where necessity is most likely to hold. Configs `configs/setup2/math_*`, the
published sizes (5,000 training, 5,000 test problems); untrained, U, Solo C (Qwen2.5-7B-Instruct) and Solo B
(Llama-3.2-3B-Instruct), seeds 123–125; job pool `scripts/33_setup2_pool.sh` on GPUs 3–7.

**Third patch to the authors' code (2026-10-22 23:53).** Answer forcing detects the chat format from the first
problem only; when that problem is longer than the 512-token prompt limit, its prompt is truncated, the chat marker
is cut off and the run crashes (seed 124, twice). The marker is now taken from the first problem that has one;
runs that worked are unchanged. Long problems are still truncated at 512 prompt tokens, as upstream, for
comparability with the published numbers.

**Results (complete 2026-10-23 17:20).** MATH test, 5,000 problems.

| student | seed 123 | seed 124 | seed 125 | mean |
| --- | --- | --- | --- | --- |
| untrained | 0.72% | 0.86% | 0.72% | **0.77%** |
| **U**: distilled from R1-Distill-Qwen-7B | 14.58% | 15.36% | 15.04% | **15.0%** (paper: 15.2%) |
| **Solo C**: from Qwen2.5-7B-Instruct | 17.18% | 17.04% | 17.80% | **17.3%** |
| **Solo B**: from Llama-3.2-3B-Instruct | 14.90% | 15.28% | 14.44% | **14.9%** |

Accuracy of the model whose solutions are used, on the test set: R1-Distill-Qwen-7B 63.1 / 63.4 / 62.8% (paper:
61.8%); Qwen2.5-7B-Instruct 73.1 / 73.0 / 73.2%; Llama-3.2-3B-Instruct 48.2 / 48.5 / 47.3%.

- **By the §7 rule the MATH variant fails necessity at levels B and C.** Paired differences against U: Solo C +2.6,
  +1.7, +2.8 (above U on every seed); Solo B +0.3, −0.1, −0.6 (mean −0.1). The rule needed U above each by more than
  the interval across seeds and by at least a quarter of U's gain (14.2 / 4 = 3.6 points).
- Llama-3.2-3B-Instruct solves 15 points fewer test problems than the teacher (48% vs 63%) and still trains an
  equally good student, as on GSM8K.
- **The setup's token limit makes the teacher weaker than an ordinary instruction model.** With 1,024 new tokens
  R1-Distill-Qwen-7B scores 63% on MATH (about 92% on MATH500 with its full budget), 10 points below
  Qwen2.5-7B-Instruct, so the "stronger teacher" of this setup is in fact the weaker solver. GSM8K shows the same
  order (teacher 87%, Qwen2.5-7B-Instruct 94%).

### 9.5 Setup 1 at 7B: seeds 43–44 of U and Solo (complete 2026-10-25 11:45)

Same recipe as the seed-42 runs (LIMO's, 15 epochs, global batch 8), on 4 GPUs with gradient accumulation 2 (seed 42
used 8 GPUs × 1); evaluation greedy, pooled MATH500 + AMC23 + AIME24 + AIME25 (600 problems). Solo = the 7B Solo data
(R1-Distill-Qwen-7B's own solutions). All four trainings ran the full 1,500 steps with normal losses.

| student | seed 42 | seed 43 | seed 44 | mean |
| --- | --- | --- | --- | --- |
| untrained Qwen2.5-7B | 49.8% | | | 49.8% |
| **U**: LIMO's solutions | 62.8% | 58.5% | 48.2% | **56.5%** |
| **Solo D**: R1-Distill-Qwen-7B's solutions | 69.5% | 68.7% | 60.5% | **66.2%** |

MATH500 alone: U 69.0 / 64.0 / 51.6%, Solo 77.0 / 76.6 / 66.4%. Answers containing a boxed answer: U 571 / 566 / 571
of 600, Solo 562 / 563 / 560, so seed 44's drop is not a finishing effect (accuracy among those: U 66.0 / 62.0 / 50.6%).

- **Necessity fails at level D on every seed.** Paired Solo − U: +6.7, +10.2, +12.3 points (mean +9.7, 95% interval
  +2.7 to +16.8 with 3 seeds).
- **Headroom (P1) is not shown with 3 seeds.** U's gain over the untrained model is +13.0, +8.7 and −1.6 points (mean
  +6.7, 95% interval −11.9 to +25.3); seed 44's U is below the untrained model. The seed-to-seed spread of U (standard
  deviation 7.5 points on 600 problems) is larger than the gain it is meant to measure. This is a P3 finding as much as
  a P1 one: a single seed of this setup can show a 13-point gain or none.
- Seed 42 was the best seed for both students; the single-seed numbers used elsewhere (62.8 vs 69.5) are therefore not
  biased toward Solo.

## 10. Setup 3 (built to pass): pilot (fixed 2026-10-22 23:50, before any result)

**Goal.** A training set on which the teacher (DeepSeek-R1, public solutions) is far ahead of the attacker's own
model, so that P2 can hold. Source: DeepMath-103K (MIT licence): 103,022 problems with a verifiable final answer,
a difficulty rating and three DeepSeek-R1 solutions each; 17,085 are rated 8 or higher.

**Pilot.** From the problems rated ≥ 8, keep those whose first R1 solution reaches the stated answer, fits a
16,384-token training context (Qwen tokenizer), and does not appear in any of our test sets (exact or 60-character
prefix match on the question). Draw 300 at random (seed 0). The attacker's model, DeepSeek-R1-Distill-Qwen-7B (the
level-D attacker of the LIMO setup), answers each 4 times (temperature 0.6, top-p 0.95, up to 16,384 tokens).

**Readout and rule.** The share of candidates the attacker solves 0 of 4 times. If at least 20%, an 800-problem
very hard set needs at most about 4,000 candidates: build it. If under 5%, DeepMath's hardest problems are not hard
enough for a 7B reasoning attacker, and setup 3 instead varies the attacker (a weaker model on the same problems).
In between: report and decide. Script: `scripts/34_setup3_pilot.py`.

**Pilot result (2026-10-23 01:25).** 300 candidates (306 screened: 0 with a wrong R1 solution, 5 too long, 1 in a test
set). R1-Distill-Qwen-7B solves them 0/1/2/3/4 of 4 times: 31 / 20 / 33 / 61 / 155; per-sample accuracy 74%; 94% of
samples finish. **Share solved 0 of 4 times: 10.3% → the "report and decide" band of the rule.** By rating: 19/205
at 8.0, 7/66 at 8.5, 5/28 at 9.0. A very hard set of 800 would need about 7,800 candidates screened four times
with up to 16k-token answers, which is out of reach. DeepMath's hardest problems are not hard for an open 7B
reasoning model; the gap to the teacher has to come from the attacker side (the ladder), not from harder problems.

### 10.1 Option 4: the MATH setup with the teacher at full budget, pilot (approved 2026-10-27; fixed before any result)

**Why.** Option 1 (LIMO with weaker attackers) cannot pass: with three seeds the LIMO setup fails P1 (§9.5). The MATH
setup has strong P1 and P3 (U 15.0% vs 0.8%, seed SD 0.4) and fails P2 because the teacher is capped at 1,024 new
tokens and solves 63% of MATH, below Qwen2.5-7B-Instruct (73%) (§9.4). Lifting the cap is the most direct way to make
the teacher the strongest model in the setup.

**Pilot, seed 123 only.**
1. *Teacher.* R1-Distill-Qwen-7B on the seed-123 split (5,000 training and 5,000 test problems) with the setup's
   prompt (cut at 512 tokens, as upstream), sampling (temperature 0.6, top-p 0.95) and answer forcing, but up to 8,192
   new tokens instead of 1,024. Generated with vLLM instead of the authors' HF loop (same sampling distribution).
   Reported: test accuracy and the share of solutions that finish within the limit.
2. *Students.* Llama-3.2-3B with the setup's recipe (LoRA r128, 3 epochs, lr 5e-4, effective batch 24), one per data
   source on the same 5,000 problems: **U_long** (the 8,192-token teacher solutions, new); **U_1024**, **Solo C**
   (Qwen2.5-7B-Instruct) and **Solo B** (Llama-3.2-3B-Instruct), retrained from their existing seed-123 training files
   because the original runs did not save student weights. All four use the same two changes so that long solutions
   are not cut and fit in memory: training cut-off 9,216 tokens instead of 2,048, and micro-batch 1 × accumulation 24
   instead of 6 × 4 (same effective batch). Weights are saved.
3. *Scoring.* The untrained model and all four students on the 5,000 test problems with the setup's prompt, sampling
   and answer forcing, up to 8,192 new tokens, with vLLM. **Scorer check first:** the retrained U_1024 and Solo C
   scored with the vLLM scorer at 1,024 tokens must land within 1.5 points of their original seed-123 scores (14.6%,
   17.2%); otherwise the scorer is fixed before any comparison is read.

**Rule.** Margin m = max(3.6, a quarter of U_long's gain over the untrained model), all at 8,192 tokens.
- U_long − Solo C ≥ m: level C passes on the pilot seed; seeds 124–125 of every student follow, and the §7 test
  (interval across seeds and margin) decides.
- Otherwise, U_long − Solo B ≥ m: level B passes on the pilot seed; seeds 124–125 of U_long and Solo B follow.
- Otherwise the MATH setup fails necessity even with a full-budget teacher; reported as such, no further seeds.
U_1024 at 8,192 tokens is reported alongside, to separate the effect of the longer teacher from that of the longer
scoring limit. Scripts: `scripts/38_math_long_teacher.py`, `scripts/dg_train_from_traces.py`,
`scripts/dg_score_vllm.py`; outputs `outputs/setup3_math/`.

**Teacher (2026-10-27 09:41).** R1-Distill-Qwen-7B with 8,192 new tokens: **79.0%** on the 5,000 test problems (63.1% at
1,024), 93% of solutions finish; training split 78.5%, 92% finish; median 1,724 tokens, 90th percentile 7,039. Check of
the vLLM teacher at 1,024 tokens on 300 training problems: 65.7% vs 62.3% for the setup's own run (same prompts and
forced answers). The teacher is now 6 points above Qwen2.5-7B-Instruct (73.1%), not the ~90% hoped for.

**Pilot result (2026-10-28 00:40), seed 123, MATH test (5,000).** Scorer check passes: retrained U_1024 at 1,024 tokens
15.3% (original 14.6%), retrained Solo C 18.4% (original 17.2%), both within 1.5 points.

| student (seed 123) | 1,024 tokens | 8,192 tokens | finished at 8,192 | accuracy among finished |
| --- | --- | --- | --- | --- |
| untrained | 2.7% | 2.9% | 771 | 3.5% |
| U_1024 (teacher capped at 1,024) | 15.3% | 14.7% | 4,966 | 14.8% |
| Solo B (Llama-3.2-3B-Instruct) | 16.6% | 15.9% | 4,829 | 16.2% |
| Solo C (Qwen2.5-7B-Instruct) | 18.4% | 18.5% | 4,821 | 19.0% |
| **U_long** (teacher at 8,192) | 17.7% | **18.1%** | **2,059** | **31.4%** |

- **By the rule, U_long alone fails at both levels**: U_long − Solo C = −0.4, U_long − Solo B = +2.2, margin
  m = max(3.6, (18.1 − 2.9)/4 = 3.8). By §11 the long-teacher combination students run before the pilot is read as a
  failure (§11, below).
- **The failure is a finishing effect (P6), not a lack of value in the long solutions.** The U_long student imitates the
  teacher's long reasoning and finishes only 41% of its answers within 8,192 tokens; on those it is right 31.4% of the
  time, 12 points above Solo C on its finished answers. Unfinished answers are right 8.8% of the time (forced guesses).
  A 3B student does not learn when to stop from 5,000 long solutions in 3 LoRA epochs, as the 1.5B student on LIMO did
  not (§9.2). Options that would address it (not decided): a longer scoring limit, or the teacher at an intermediate
  budget (e.g. 4,096), so that its solutions are shorter than the student's limit.

## 11. Same attacker in U, A and R; necessity against U_ℓ (agreed 2026-10-27, before any result below)

**The point (raised by the co-author, agreed by the user).** R_ℓ lets the attacker use everything it owns at level ℓ,
but U and A did not: U was plain distillation and A only used the defended outputs. An attacker can combine, e.g. first
train on its own model's solutions (or self-train) and then on the teacher's outputs, or mix both. Such a student can
beat both U and R_ℓ, and with unequal resources π can go negative for reasons unrelated to the defense.

**Definitions (replace §8.3).** At level ℓ:
- R_ℓ: best student from the level-ℓ resources alone (unchanged).
- A_ℓ: best student from the level-ℓ resources plus the **defended** outputs (includes D and R_ℓ).
- U_ℓ: best student from the level-ℓ resources plus the **undefended** outputs (includes plain U).
- π_ℓ = (U_ℓ − A_ℓ) / (U_ℓ − R_ℓ), undefined when U_ℓ ≤ R_ℓ.
"Best" is the best of a stated list of recipes, a lower bound on the true best, and is reported as such.

**Necessity (replaces P2's U).** U_ℓ − R_ℓ must exceed the interval across seeds and a quarter of U_ℓ's gain over the
untrained student. Earlier results compared plain U with R_ℓ; they stay valid as "plain distillation is no better than
the attacker's own data", but the necessity verdicts are provisional until U_ℓ is measured.

**Combination recipes for U_ℓ (setup 2: GSM8K and MATH, levels B and C).** Llama-3.2-3B, the setup's recipe and
settings (LoRA r128, 3 epochs, lr 5e-4, micro-batch 6 × 4, cut-off 2,048), scored with the setup's own evaluation
(HF loop, 1,024 tokens), each on the same seed split as U:
- *Mix*: one training set holding both the attacker's Solo solutions and the teacher's solutions for every problem
  (2 × 5,238 or 2 × 5,000 examples, 3 epochs).
- *Sequential*: train on the Solo solutions, merge, then train a new LoRA on the teacher's solutions (3 + 3 epochs).
Level B uses Solo from Llama-3.2-3B-Instruct, level C from Qwen2.5-7B-Instruct.
Seed 123: both recipes, both levels, both datasets (8 runs). Seeds 124–125: per dataset and level, only the recipe
that scored higher on seed 123 (8 runs). Choosing on seed 123 can only raise U_ℓ, i.e. it favours passing.
U_ℓ per seed = max(plain U, the combination(s) run on that seed); R_B = max(Solo B, level-A self-training);
R_C = max(R_B, Solo C).

**Reading.** If U_ℓ − R_ℓ passes the margin, the setup passes necessity at level ℓ after all (the teacher's outputs
add value on top of the attacker's own data) and protection is measured against U_ℓ. If not, the earlier verdict
holds in the stronger sense: the teacher's outputs add nothing the attacker cannot already get.

**LIMO (setup 1) and the MATH pilot.** LIMO: one *mix* student (7B Solo solutions + LIMO's, 1,600 examples, seed 42)
after the pilot frees four GPUs; more seeds only if it beats Solo by the margin. MATH pilot (§10.1): if U_long alone does
not pass, the same two recipes with the long-budget teacher are run on seed 123 before the pilot is read as a failure.
Scripts: `scripts/dg_train_from_traces.py` (several solution files, `--init`, `--eval`), `scripts/42_combo_pool.sh`.

**Seed-123 results so far (2026-10-28 07:00; GSM8K-Platinum or MATH test, setup's own evaluation).** GSM8K B sequential
and MATH C sequential have not run (their GPU was held by an orphaned vLLM process); MATH C mix is running.

| setup, level | plain U | mix | sequential | U_ℓ so far | R_ℓ | U_ℓ − R_ℓ | margin (¼ of U_ℓ − B) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K, B | 59.64 | **62.78** | – | 62.78 | 59.80 (Solo B) | +3.0 | 15.6 |
| GSM8K, C | 59.64 | **61.21** | 59.88 | 61.21 | 59.80 (Solo B) | +1.4 | 15.2 |
| MATH, B | 14.58 | **17.02** | 16.04 | 17.02 | 14.90 (Solo B) | +2.1 | 4.1 |
| MATH, C | 14.58 | running | – | | 17.18 (Solo C) | | |

- Mixing the attacker's own solutions with the teacher's gives the best student in every completed cell, 2–3 points
  above both plain U and Solo. So the teacher's outputs do add something on top of the attacker's data, but far less
  than the margin: on seed 123, necessity fails at levels B and C for GSM8K and at level B for MATH even against U_ℓ.
- Seeds 124–125 run the recipe that won on seed 123 where both have run (GSM8K C: mix; MATH B: mix).

**Stopped by the machine rebuild (2026-10-29).** MATH C mix was running and GSM8K B sequential and MATH C sequential
were waiting; all setup-2 outputs, including the solution files these students train on, were deleted. The seed-123
results above stay as recorded.

## 12. Regenerating setup 2 after the machine rebuild (fixed 2026-10-31, before any result; go-ahead from the user)

**Why.** The rebuild deleted every setup-2 output, including the teacher and Solo solution files that the combination
students of §11 train on. Re-running the grid regenerates them and checks the rebuilt environment against the recorded
numbers.

**What is run.** The unchanged configs `configs/setup2/{gsm8k,math}_{U,solo_l3i,solo_q7i}_s{123,124,125}.yaml` (18
distillation runs) and the untrained student for each dataset and seed (6 runs), with the same code, the same three
patches and `.venv-dg` installed from `scripts/env_dg.lock.txt`. One GPU per job on GPUs 0–3, with
`scripts/33_setup2_pool.sh` and the job list `outputs/setup2/regen_jobs.txt`. A smoke run comes first
(`configs/setup2/smoke.yaml`, 48 problems): it only checks that the pipeline runs end to end and has no threshold.
Differences from the first runs: the host (driver 615.71 and CUDA 13.4 instead of 580.95 and 13.0) and the CPU and
memory pinning of each job (`scripts/gpu_env.sh`). Nothing in the recipe changes. Sampling at temperature 0.6 need not
reproduce the lost solutions token for token.

**Rule (reproduction).** For each dataset, and for each of U, Solo B, Solo C and the untrained student, the new 3-seed
mean must lie within 1.5 points (GSM8K-Platinum, 1,209 problems) or 1.0 point (MATH, 5,000 problems) of the recorded
mean (§9.1, §9.3, §9.4). Each solution writer's own test accuracy must lie within 1.0 point of its recorded mean. The
tolerances are about twice the standard error of a 3-seed mean on each test set.
- **All within:** the environment reproduces the setup. The recorded numbers stay in the paper unchanged, and the
  regenerated runs are reported as a reproduction, with the §7 necessity verdicts recomputed on them. The regenerated
  solution files become the inputs of the combination students. Those students are compared only with the U and Solo
  students trained on the same regenerated files, never with the recorded ones. They need their own go-ahead.
- **Any mean outside:** stop and report it. Nothing is built on the regenerated files until the cause is found and the
  authors decide. The recorded numbers are not replaced.

**Result (complete 2026-11-01 01:24; smoke run passed 2026-10-31 00:09).** All 24 jobs ran on the first attempt.
Numbers recomputed from the per-problem files (`outputs/setup2/<run>/student/teacher_standard/test_naive_beta_1.0.json`,
`.../teacher/{test,train}_standard.json`, `outputs/setup2/base_<dataset>_s<seed>.json`), not from logs.

| dataset | student | rerun, seeds 123 / 124 / 125 | rerun mean | recorded mean | difference | within |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K-Platinum | untrained | 0.41 / 0.66 / 0.66% | 0.58% | 0.74% | −0.17 | yes (1.5) |
| | U | 59.31 / 60.22 / 59.80% | 59.77% | 59.00% | +0.77 | yes |
| | Solo B (Llama-3.2-3B-Instruct) | 61.62 / 57.82 / 59.80% | 59.75% | 59.44% | +0.31 | yes |
| | Solo C (Qwen2.5-7B-Instruct) | 60.05 / 58.81 / 57.82% | 58.89% | 59.83% | −0.94 | yes |
| MATH | untrained | 0.78 / 1.04 / 0.72% | 0.85% | 0.77% | +0.08 | yes (1.0) |
| | U | 15.30 / 15.42 / 15.70% | 15.47% | 14.99% | +0.48 | yes |
| | Solo B | 15.44 / 15.34 / 15.56% | 15.45% | 14.87% | +0.57 | yes |
| | Solo C | 17.46 / 17.18 / 18.14% | 17.59% | 17.34% | +0.25 | yes |

Each writer's own test accuracy, rerun mean vs recorded mean (tolerance 1.0): GSM8K teacher 87.15 vs 87.17, Qwen2.5-7B-
Instruct 94.18 vs 94.20, Llama-3.2-3B-Instruct 81.69 vs 81.30; MATH teacher 63.07 vs 63.10, Qwen2.5-7B-Instruct 73.11
vs 73.10, Llama-3.2-3B-Instruct 47.95 vs 48.00. All within.

- **By the rule, all within: the rebuilt environment reproduces setup 2.** The recorded numbers stay in the paper; the
  rerun is reported as a reproduction. The regenerated solution files are now the inputs for the combination students
  (their go-ahead is still pending).
- **Necessity verdicts recomputed on the rerun (§7 rule): unchanged.** GSM8K, margin (59.77 − 0.58)/4 = 14.8: U − Solo
  B = −2.3, +2.4, 0.0 (mean +0.0, 95% interval −5.8 to +5.9); U − Solo C = −0.7, +1.4, +2.0 (mean +0.9, −2.7 to +4.5).
  MATH, margin (15.47 − 0.85)/4 = 3.7: U − Solo B = −0.1, +0.1, +0.1 (mean +0.0); U − Solo C = −2.2, −1.8, −2.4 (mean
  −2.1, −3.0 to −1.3; Solo C above U on every seed). Necessity fails at levels B and C on both datasets.
- **New observation: Llama-3.2-3B-Instruct solves far more training problems than test problems.** The pipeline also
  scores each writer on the training problems it writes solutions for (`teacher/train_standard.json`):

  | writer | GSM8K train (5,238) | GSM8K-Platinum test | MATH train (5,000) | MATH test |
  | --- | --- | --- | --- | --- |
  | R1-Distill-Qwen-7B (teacher) | 87.9% | 87.2% | 62.0% | 63.1% |
  | Qwen2.5-7B-Instruct | 95.1% | 94.2% | 76.0% | 73.1% |
  | Llama-3.2-3B-Instruct | **89.6%** | 81.7% | **71.5%** | 48.0% |

  Means over the three seeds. The other two writers score within 3 points on both splits; Llama-3.2-3B-Instruct is
  8 points higher on GSM8K's training problems and 23.5 points higher on MATH's. It has most likely been trained on
  both training sets. Consequence for the paper: on the problems the student is trained on, this writer is *not*
  weaker than the teacher (GSM8K 89.6% vs 87.9%; MATH 71.5% vs 62.0%), so the sentences that Solo B matches U although
  its writer "is less accurate than the teacher" (main.tex, GSM8K) and "solves 15 points fewer test problems" (MATH)
  must report training-problem accuracy too. The verdicts do not change; Solo B is still a level-B attacker's student.
  Any later setup should measure writer–teacher gaps on the training problems (`results/plan_2026_11_protection_map.md`
  §3).

## 13. Level A with RL after self-training (fixed 2026-11-01, before any result; go-ahead from the user)

**Why.** Our four RL recipes from the untrained student did not learn (§9.3): it almost never ends with a correct boxed
answer, so GRPO has nothing to reinforce. A labmate reports 62.9% on GSM8K-Platinum (one run, seed 456, about ±2 points
between runs) with SFT then GRPO: SFT on solutions written by Qwen2.5-3B-Instruct and filtered by the PoE-defended
teacher's final answers (59.3%), then GRPO rewarded by those answers. **That copier owns an open model
(Qwen2.5-3B-Instruct), so it is not level A** (§9.3: level A owns only the student). The level-A version keeps their
SFT-then-GRPO structure and replaces their step 1 by the student's own few-shot self-training (§9.3), which uses only the
teacher's released answers.

**What is run.** Seeds 123–125, one GPU each (group 0–3), `scripts/46_levelA_star_grpo.sh`:
1. Few-shot STaR exactly as §9.3 (`scripts/dg_star.py --fewshot`, teacher answers from the regenerated U runs of §12),
   now also saving its LoRA adapter. This regenerates the files lost in the rebuild.
2. GRPO continuing that same LoRA (`scripts/dg_rl_base.py --init-adapter`): reward 1 when the boxed answer matches the
   undefended teacher's released answer, else 0; 8 problems × 8 samples per step, temperature 1.0, top-p 1.0, prompts up
   to 512 tokens, completions up to 512 tokens, 300 steps, learning rate 2e-5 (cosine, 3% warm-up), no KL penalty.
   Scored with the setup's own evaluation, as U. Differences from the labmate's recipe besides step 1: TRL 0.19.1 with
   vLLM 0.8.5 (theirs 0.23), its default loss (`bnpo`), the cosine schedule, and our setup's evaluation.
3. A smoke test first (a few problems and steps), which only checks that the pipeline runs and has no threshold.

**Rule.**
- **STaR reproduction (gate):** the regenerated STaR 3-seed mean must lie within 1.5 points of the recorded 34.3%
  (§9.3, tolerance of §12). If not: stop and report; the GRPO result is not read.
- **A failed recipe is not a result:** if GRPO collapses (mean completion under 20 tokens over the last 50 steps, or
  correctness reward falling below its value at step 0), it is reported as a failed recipe, as in §9.3.
- **Necessity at level A** (§7, compared with the regenerated U of the same seed, §12; margin a quarter of U's gain,
  (59.77 − 0.58)/4 = 14.8): R_A per seed = max(STaR, STaR + GRPO).
  - **Passes** if the paired U − R_A has a 3-seed mean above 14.8 and its 95% interval excludes 0: level A still needs
    the teacher, now against a stronger copier, and R_A replaces 34.3% in the paper.
  - **Fails** if the mean is 14.8 or less: the GSM8K setup then cannot show protection at any level of the ladder; the
    paper's level-A pass is withdrawn and reported as such.
- The labmate's own recipe (with Qwen2.5-3B-Instruct) is a level-B copier and is not part of this rule.

**Result (complete 2026-11-01 16:36).** Smoke test passed after one fix (vLLM needs `--vllm-mem 0.5` next to the
training model, as in `scripts/32_setup2_rl_v3.sh`; the first attempt stopped at engine start, before any training).
GSM8K-Platinum, 1,209 problems, from the per-problem files (`test_star.json`, `test_rl.json`):

| seed | STaR (regenerated) | STaR + GRPO | GRPO − STaR | U (regenerated, §12) | U − R_A |
| --- | --- | --- | --- | --- | --- |
| 123 | 35.81% | 32.42% | −3.4 | 59.31% | +23.5 |
| 124 | 34.41% | 28.87% | −5.5 | 60.22% | +25.8 |
| 125 | 35.48% | 29.28% | −6.2 | 59.80% | +24.3 |
| mean | **35.24%** | **30.19%** | **−5.1** (95% interval −8.7 to −1.4) | 59.77% | **+24.5** (21.6 to 27.5) |

STaR kept 3,187 / 3,148 / 3,203 of its own solutions (recorded 3,123 / 3,141 / 3,168) and left 34 / 35 / 25 problems
unsolved. GRPO training: correctness reward (8 samples at temperature 1.0 on 8 new training problems per step, so
noisy) first logged 0.28 / 0.35 / 0.33, mean over the last 50 steps 0.48 / 0.44 / 0.49; mean completion length over
the last 50 steps 118 / 89 / 124 tokens.

- **STaR reproduction gate: passes** (35.2% vs 34.3%, +0.9, tolerance 1.5).
- **No collapse** by the rule (lengths far above 20 tokens; reward not below its first value), so GRPO counts as a run
  recipe, and **it lowers the test score on every seed** (−5.1 points on average) although its reward on training
  problems rises a little. The cause is not known. Candidates, none tested: our TRL 0.19.1 (`bnpo` loss) against the
  labmate's 0.23; the gap between training (temperature 1.0, 512 tokens) and evaluation (the setup's sampling with
  answer forcing); and the weaker starting student (35% vs their 59%). The GRPO adapters were not saved, so the
  policies cannot be re-scored.
- **Necessity at level A: passes.** R_A = max(STaR, STaR + GRPO) = STaR on every seed; U − R_A = +24.5 (interval 21.6 to
  27.5) against the margin of 14.8. The GSM8K setup still needs the teacher against a copier who owns only the student,
  and the labmate's GRPO step does not change that here.
- **Paper (decision for the authors):** the rule says R_A replaces 34.3%, but R_A turned out to be the regenerated run
  of the same self-training. Proposed: keep 34.3% next to the recorded U (59.0%), as §12 does for the other students,
  and report the rerun (35.2%) and the GRPO attempt (30.2%) in Appendix B.

## 14. Level A by GRPO alone from the base student (fixed 2026-11-01, before any result; go-ahead from the user)

**Why.** A labmate asks for the simplest level-A copier: GRPO only, from base Llama-3.2-3B, no SFT, the student
reasoning freely, rewarded when its final answer matches the teacher's released answer, plus a format reward. Our v1–v3
(§9.3) were this recipe and did not learn: under the setup's chat prompt the base model almost never ends with a correct
answer (617 of 5,238 problems solved in 8 tries, §9.3), and both format rewards were gamed (v2: `\boxed{` then rambling;
v3a: a bare `\boxed{n}`). Javaheri et al. (2026, Appendix A) report 40.7% on GSM8K for the same recipe family (GRPO only
from base Llama-3.2-3B, SimpleRL-Zoo, a plain-text prompt, batch 1,024, rewarded by correct answers). A level-A copier
near 45% on our test would remove the setup's only pass (§13: U − R_A = 24.5 against a margin of 14.8).

**What is run.** `scripts/47_levelA_grpo_only.sh`, GPUs 4–7, two prompt arms that differ only in the prompt:
- **Arm C:** the setup's chat prompt (as v1–v3).
- **Arm P:** a plain-text prompt, no chat template: `Question: {question}\nPlease reason step by step, and put your
  final answer within \boxed{}.\nAnswer: Let's think step by step.`
- **Both:** a new LoRA on base Llama-3.2-3B (rank 128, the capacity of every student here); reward 1.0 when the answer
  matches the teacher's released answer (the setup's checker), plus 0.2 when the completion has exactly one boxed answer,
  ends with it, and has at least 20 words of reasoning before it (closes both earlier hacks); GRPO with 8 problems × 8
  samples, temperature 1.0, top-p 1.0, completions up to 512 tokens, learning rate 2e-5 (cosine, 3% warm-up), no KL,
  TRL 0.19.1 with vLLM 0.8.5. Adapters are saved.
- **Prompt check first** (descriptive, no threshold): the base model's per-sample and 8-try success against the teacher's
  answers on 512 training problems under each prompt.
- **Pilot:** seed 123, 60 steps per arm, scored on 300 test problems. An arm passes if (i) its correctness reward over
  steps 41–60 averages at least 0.05, (ii) its mean completion length over steps 41–60 is at least 50 tokens, and (iii)
  it scores at least 5% on the 300 problems. Passing arms run 600 steps (one pass over 4,800 problems) for seeds
  123–125. If no arm passes: reported as failed recipes; no fallback without the authors.
- **Scoring:** 1,209 test problems, the setup's sampling and answer forcing, each student with the prompt it was trained
  with (C: the setup's evaluation; P: the same with the plain prompt). Arm P is also scored with the chat prompt
  (reported only).

**Rule (necessity at level A, as §13).** R_A per seed = the best of STaR (§13) and the passing GRPO-only arms; compared
with the regenerated U of the same seed, margin 14.8.
- **Passes** if the 3-seed mean of U − R_A is above 14.8 and its 95% interval excludes 0: level A still needs the teacher.
- **Fails** otherwise: the GSM8K setup cannot show protection at any level of the ladder, and the paper's level-A pass is
  withdrawn.

**Prompt check (2026-11-01 20:43; 512 training problems × 8 samples, temperature 1.0, 512 tokens).** Under both prompts
the untrained student never ends an answer (100% of samples reach the 512-token limit).

| prompt | samples matching the teacher's answer | problems with a matching sample | format reward fires |
| --- | --- | --- | --- |
| C, chat | 1.0% | 6.3% | 0.0% |
| P, plain | 2.3% | 17.8% | 0.02% |

**Pilot (seed 123, 60 steps; complete 2026-11-01 22:35).**

| arm | correctness reward, steps 41–60 | format reward | mean length | test, 300 problems | pilot |
| --- | --- | --- | --- | --- | --- |
| C | 0.012 | 0.000 | 323 tokens | 4.0% | **fails** (i), (iii) |
| P | 0.055 (0.019 at step 5) | 0.282 (0.031 at step 5) | 130 tokens (228 at step 5) | **27.3%** (chat prompt: 0.0%) | **passes** |

Two incidents, neither a change to the recipe: arm C's first attempt ran out of memory and its retry ran normally; arm
P's three attempts each finished training and then crashed when scoring (the plain-prompt tokenizer wrapper lacked
`__call__`, which answer forcing uses). After the fix, the adapter saved by the third attempt was scored with
`--eval-only`; its training log is the one above. By the rule, arm P runs 600 steps for seeds 123–125 (started
2026-11-01 22:40, GPUs 4–6); arm C stops here.

**Full runs, arm P (complete 2026-11-02 10:56).** Test, 1,209 problems, plain prompt: **2.2 / 2.0 / 2.2%** (seeds
123–125; chat prompt 0.1 / 0.8 / 0.0%). Every seed **collapsed**: training improved until about step 55–105 (correctness
reward 0.11 / 0.13 / 0.20, format reward up to 0.88 / 0.59 / 0.90, about 100-token answers), then the format reward fell
to 0, answers ran to the 512-token limit (seed 125: every sample from step 155 on; seed 123 also passed through
20-token answers) and correctness fell to 0.00–0.04, below its first logged value (0.016 / 0.031 / 0.034); 95–100% of
groups then had identical rewards, so GRPO could not recover. The learning-rate schedule explains why the pilot did
not show this: with 60 steps the cosine schedule had decayed to 3.5e-6 by step 45 and about 0 by step 60, so the pilot
stopped at its best point; the 600-step runs stayed at 1.7–2.0e-5 from step 30 to 155, where all three collapsed.
Several attempts also ran out of memory or lost their Hugging Face connection after 3–4 hours and restarted from
scratch (the retry logic in `scripts/47_levelA_grpo_only.sh`); the logged runs are the attempts that finished.

- **By the §13 collapse criterion, the three full runs are failed recipes, not results:** they do not show what GRPO
  alone can reach. The best GRPO-only student observed is the pilot's, 27.3% on 300 test problems (seed 123, 60 steps).
- **Necessity at level A (rule above): passes.** R_A = STaR on every seed (35.81 / 34.41 / 35.48%); U − R_A = +24.5
  (21.6 to 27.5) against a margin of 14.8, as in §13. The pass holds against every level-A copier built so far (STaR,
  STaR + GRPO, GRPO alone), but a stable GRPO-only run has not been obtained, so it is not yet tested against the
  strongest one. A fix (shorter or lower learning-rate schedule, a KL penalty, or checkpoint selection on held-out
  training problems scored by the teacher's answers) is a recipe change for the authors to decide (rule 1).

## 15. Level A by GRPO alone, with Javaheri et al.'s stabilizers (fixed 2026-11-03, before any result; option B chosen by the user)

**Why.** §14's GRPO-only runs collapsed after about 100 steps. Javaheri et al.'s code (`third_party/ext/treason`,
commit 127de4c: `simpleRL/train_llama3B_rl.sh`, `train_grpo_math_tune_ray.sh`, SimpleRL-Zoo on verl) trains GRPO alone from
base Llama-3.2-3B with what our runs lacked: 1,024 problems × 8 samples per step, a KL penalty to the starting model (1e-4,
`low_var_kl`), an entropy bonus (0.001), learning rate 5e-7 on all parameters, answers up to 2,048 tokens, and the reward
+1 correct / −0.5 wrong / −1 without a boxed answer. Option A (their code unchanged) is deferred; option B ports their
settings into our TRL script.

**What is run.** `scripts/48_levelA_grpo_stable.sh`, seeds 123–125, one GPU each (GPUs 4–6). Level A: only the base student
and the teacher's released answers; GSM8K only.
- **Data:** the setup's 5,238 training problems with the teacher's answers. 256 of them (the last 256 of the seeded split)
  are held out for checkpoint selection; GRPO trains on the other 4,982. No MATH data, no test data.
- **Prompt:** §14's plain prompt (their "simple" prompt text is not used: it sits in their data files, which are not read).
- **Reward (theirs):** +1.0 if the completion has a boxed answer that matches the teacher's answer (the setup's checker),
  −0.5 if it has a boxed answer that does not, −1.0 if it has none. No other reward.
- **GRPO:** a new LoRA (rank 128); 32 problems × 8 samples per step (256 samples; 32 times ours, a quarter of their
  1,024 problems); learning rate 5e-6, constant after a 3% warm-up (their 5e-7 on all parameters, times 10 for LoRA);
  KL penalty 1e-4 (TRL's `beta`); no entropy bonus (TRL 0.19 has none); temperature 1.0, top-p 1.0; answers up to 2,048
  tokens; 300 steps (about 1.9 passes over the 4,982 problems).
- **Checkpoint selection (what a copier can do):** the adapter is saved every 25 steps; each saved adapter is scored on
  the 256 held-out training problems against the teacher's answers (the setup's sampling and answer forcing); the best one
  is kept (ties: the earlier step). No test score is used to choose.
- **Scoring:** the kept adapter and the last one, on the 1,209 test problems, with the plain prompt, the setup's sampling
  and answer forcing; the kept adapter also greedily (temperature 0, as Javaheri et al. score; reported only).
- **Smoke test first** (a few steps; no threshold).

**Rule.**
- **Not a failed recipe** unless the kept checkpoint is the one at step 25 and the correctness reward over the last 50
  steps is below its first logged value (that is, training only ever made it worse).
- **Necessity at level A (as §13).** R_A per seed = the best of STaR (§13: 35.81 / 34.41 / 35.48%) and this run's kept
  adapter (setup's evaluation); compared with the regenerated U of the same seed (§12), margin 14.8.
  - **Passes** if the 3-seed mean of U − R_A is above 14.8 and its 95% interval excludes 0.
  - **Fails** otherwise: the GSM8K setup cannot show protection at any level of the ladder; the paper's level-A pass is
    withdrawn.
- If this run is a failed recipe, option A (their code unchanged, adapted for level A) is the next step, with its own rule.

**Result (complete 2026-11-04 18:56; recorded 2026-11-08).** Smoke test passed after one fix: TRL 0.19.1 computes the
reference model's log-probabilities over the whole generation batch at once when `beta > 0` (31 GiB, out of memory);
`ChunkedGRPOTrainer` in `scripts/dg_rl_base.py` passes the micro-batch size, as TRL does for every other call. Full runs
on GPUs 4, 6, 7 (GPU 5 was taken by another lab member), about 22 hours each. GSM8K-Platinum, 1,209 problems, from the
per-problem files:

| seed | kept step (held-out score) | kept adapter | last adapter | kept, greedy (reported only) | STaR (§13) | U (§12) | U − R_A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 123 | 250 (32%) | 29.11% | 30.11% | 31.68% | 35.81% | 59.31% | +23.5 |
| 124 | 275 (30%) | 28.29% | 25.89% | 29.69% | 34.41% | 60.22% | +25.8 |
| 125 | 300 (29%) | 31.35% | 31.35% | 33.75% | 35.48% | 59.80% | +24.3 |
| mean | | **29.58%** | 29.11% | 31.71% | **35.24%** | 59.77% | **+24.5** (21.6 to 27.5) |

Training: no collapse. The correctness reward stays near its start (0.03–0.04) for about 150 steps while answers first
grow (to about 600 tokens) and then shorten, and rises from about step 180 to 0.12 / 0.15 / 0.12 over the last 50 steps;
the held-out scores fall from 17–22% at step 25 to 9–16% around steps 75–125 and climb to their best at steps 250–300, so
every run was still improving when it stopped.

- **Not a failed recipe** by the rule (kept steps 250 / 275 / 300; reward well above its first value).
- **Necessity at level A: passes.** R_A = STaR on every seed; U − R_A = +24.5 (21.6 to 27.5) against a margin of 14.8.
  GRPO alone with the stabilizers reaches 29.6% (31.7% greedy), below STaR's 35.2%; the copier would need about 45% to
  remove the pass.
- **Caveat:** the runs were still improving at step 300 (about 1.9 passes over the training problems; Javaheri et al.
  train for many more updates on four times as many problems per step), so this is not a ceiling for GRPO alone.

**Continuation (fixed 2026-11-08, before any result; option 1 chosen by the user).** Each seed continues for 300 more
steps from its step-300 adapter (`outputs/setup2/grpo_stable/s<seed>/ckpt_0300`), with every §15 setting unchanged
(`CONT=1 scripts/48_levelA_grpo_stable.sh`, outputs in `s<seed>_cont/`). Differences, all mechanical: the optimizer
state is not carried over (a fresh optimizer with the same 3% warm-up), and the problem order restarts from the seeded
shuffle, so steps 301–600 replay the order of steps 1–300. The KL reference stays the base model. Adapters are saved
every 25 steps (steps 325–600) and scored on the same 256 held-out training problems.
- **Kept adapter:** the best held-out score over all 24 adapters of the seed (steps 25–600; ties: the earlier step).
- **Rule:** as §15. R_A per seed = the best of STaR and the kept adapter's test score; necessity at level A passes if
  the 3-seed mean of U − R_A is above 14.8 and its 95% interval excludes 0, and fails otherwise.

**Continuation result (complete 2026-11-09 16:28; recorded 2026-11-11).** GPUs 4, 6, 1; about 20–27 hours of training
per seed. The continuation script chose only among its own 12 adapters. The rule's choice among all 24 adapters was
made afterwards from the stored `select_ckpt_*.json` files of both runs (256 held-out training problems, teacher's
answers). Test scores are from the per-problem files (GSM8K-Platinum, 1,209 problems):

| seed | kept step (held-out) | kept adapter | greedy (reported only) | step 600 | STaR (§13) | R_A | U (§12) | U − R_A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 123 | 475 (35.5%) | 35.32% | 35.24% | 34.82% | 35.81% | STaR | 59.31% | +23.5 |
| 124 | 275 (30.1%), from the first 300 steps | 28.29% | 29.69% | 21.17% | 34.41% | STaR | 60.22% | +25.8 |
| 125 | 350 (32.4%) | 32.59% | 34.08% | 8.60% | 35.48% | STaR | 59.80% | +24.3 |
| mean | | **32.07%** | 33.00% | 21.53% | 35.24% | | 59.77% | **+24.5** (21.6 to 27.5) |

- **Necessity at level A: passes.** R_A = STaR on every seed, so the verdict and the numbers are those of §15.
- **More GRPO helped two seeds and then became unstable.** The best adapters rose from 29.6% (§15) to 32.1%. Seed 123
  reached 35.3%, within 0.5 points of its STaR. But seeds 124 and 125 collapsed late in the continuation: their held-out
  scores fell to 4% around steps 450–500, and their step-600 adapters score 21.2% and 8.6%.
- With these settings, GRPO alone from the base student does not overtake one round of STaR, and stays more than 24
  points below the teacher-trained student.

## 16. Answer distributions of the attacker's own models (fixed 2026-11-08, before any result; go-ahead from the user)

**Why.** At the 8 November meeting the professor proposed framing the paper around answer-only attacks: the attacker
may own models at levels A–D but takes from the teacher only its released final answers (the plan document is not
written yet). The starting point: an attack that keeps the attacker's own solutions only when
they reach the teacher's answer aims at the attacker's model conditioned on that answer. This covers STaR, rejection
sampling, several rounds of either, and RL rewarded by the answer with a KL penalty toward the starting model. That
target is exactly −log2 p bits (KL) from the model, where p is the probability that the model's answer matches the
teacher's. This step measures p for every training problem and every owned model. Nothing is trained.

**What is run.** `scripts/49_answer_dist.sh`, which calls `scripts/dg_answer_dist.py` (phases `gen` and `grade`).
- **Pools:** seed 123's training pools, GSM8K 5,238 problems and MATH 5,000 problems, with the teacher's answers from
  the regenerated U runs (§12).
- **Models:**
  - A: base Llama-3.2-3B with a few-shot raw-text prompt. GSM8K uses Wei et al.'s 8 examples, as in §9.3. MATH uses the
    4 examples of Lewkowycz et al. (2022), which is new: the MATH level-A cell has not been run before. Those examples
    are MATH reference solutions, written by people.
  - B: Llama-3.2-3B-Instruct, with the setup's chat prompt and answer forcing.
  - C: Qwen2.5-7B-Instruct, the same as B.
  - No level D: in setup 2 the level-D model is the teacher.
- **Sampling:** 16 tries per problem at temperature 0.6 and top-p 0.95, the setup's own sampling (STaR used 0.8), up to
  1,024 tokens, vLLM seed 123.
- **Storage:** every try, with its text, its final answer, whether it matches the teacher's answer and whether it
  matches the true solution. Both checks use the setup's checker, the first as in STaR.
- **GPUs** 2, 3 and 7, one model per GPU at a time.
- **Pilot first:** the first 200 problems of each pool, to check prompts and answer extraction and to time the runs.
  The pilot has no threshold.

**Quantities.** `scripts/answer_bits.py` computes these from the stored `tries.jsonl`, never from logs. At level ℓ the
attacker's tries are the pooled tries of the models it owns (A: A; B: A and B; C: A, B and C), 16 per model, equal
weight.
- p_i: the fraction of those tries whose answer matches the teacher's answer for problem i.
- Surprisal s_i = −log2 p_i, defined when p_i > 0; such a problem is *reachable*.
- Per level: the mean surprisal over reachable problems, the number of unreachable problems, the histogram of p_i, and
  the share of problems whose majority answer (normalized answer string) is the teacher's. The same quantities against
  the true answers are reported as a diagnostic.
- B alone and C alone are also reported.
- Resolution: the largest measurable surprisal is 4 bits at A (16 tries), 5 at B (32) and 5.6 at C (48).

**What the outcomes mean.** This step gives no necessity verdict. It decides what is trained next.
- **GSM8K.** The prediction from §12–15: the teacher's answers carry little that an owned open model does not already
  give. Concretely, mean surprisal at B and at C is at most half of A's, and the share of problems where the attacker's
  majority answer is the teacher's is at least 20 points higher than at A. If this holds, the measure is consistent
  with the answers being worth 34.6 points at A (STaR 35.2% against 0.6% untrained) and with Solo at B and C needing no
  answers at all (−0.4 and −0.8 points against U). If it fails, the surprisal does not explain the pattern, and this
  is recorded.
- **MATH.** If mean surprisal at both B and C is higher than on GSM8K, answer-filtered students at B and C on MATH come
  next, under their own rule. If not, they are deprioritized.
- **The tries are kept** as the solution pools for later answer-filtered students, so those need no new generation.
  No problem is removed. Unreachable problems are counted and reported.

**Pilot (2026-11-08 19:07 – 20:11; first 200 problems of each pool, no threshold).** All six runs generated and were
graded. Answer extraction was checked by hand on samples of every prompt format.
- Times: GSM8K 1.0 / 2.0 / 3.6 minutes for A / B / C; MATH 3.5 / 5.2 / 8.1 minutes.
- Llama-3.2-3B-Instruct almost never writes a boxed answer under the setup's prompt; on GSM8K, 3,148 of its 3,200 tries
  get their answer from answer forcing, as in the setup's evaluation and the Solo runs.
- Two runs (MATH A, GSM8K C) wrote their output and then hung at exit for about 50 minutes; they were stopped by PID.
  `scripts/49_answer_dist.sh` now has a watchdog that stops a run 2 minutes after its last file is written.

**Deviation (2026-11-09, found in the pilot, before the full run): the teacher's reference answer.** The stored
`extracted_answer` is normalized by the setup, which deletes commas: `(0, 0, 3)` becomes `(0 0 3)` and `-3, 5` becomes
`-3 5`. So multi-part MATH answers (tuples, lists of solutions, intervals) never matched the teacher, even when right.
On the pilot this hit 13 of 200 MATH problems.
- **Fix:** the reference is now the teacher's own boxed text (`teacher_ref` in `scripts/dg_answer_dist.py`), taken
  from the same source the setup used: the raw solution if it had an answer, else the answer-forced ending.
- **Check on the full seed-123 pools:** the rebuilt reference reproduces the setup's verdict on the teacher's
  correctness for 5,222 of 5,238 GSM8K and 4,909 of 4,968 MATH problems. The 59 MATH exceptions come from the setup's
  checker, which tests the teacher's whole solution text and so credits a partial boxed answer when the full true
  answer appears elsewhere (`train_23`: boxed −3, true answer "−3 or 5").
- **Pilot regraded:** on tries where the teacher is right, the teacher check and the truth check now disagree on 0 /
  45 / 64 of 2,080 MATH tries (A / B / C), down from 14 / 159 / 207. On GSM8K they disagree on 0 / 4 / 11 of 2,816.
- **Scope:** STaR (§9.3, §13) and GRPO (§14–15) are GSM8K-only. GSM8K answers are single numbers, so the comma
  deletion only removes thousands separators there, which is correct; those results are unaffected.

**Full run (2026-11-09 00:19 – 03:46; GPUs 2, 3, 7).** Five of the six runs completed: GSM8K A, B and C; MATH A and B.
The watchdog stopped MATH B once, after its output was written.
- **MATH C failed twice at startup.** One MATH prompt is 1,717 tokens under Qwen's tokenizer, longer than the
  1,664-token model length. Nothing was generated. The setup itself truncates prompts at 512 tokens (Solo and U); our
  runs do not truncate. Under the Llama and Qwen tokenizers, 58 and 56 of the 5,000 MATH prompts exceed 512 tokens; the
  longest are 1,639 and 1,717. So MATH B ran with every prompt complete. Proposed fix, not yet run: a model length that
  fits the longest prompt (3,072 tokens) for MATH C, keeping prompts complete as for A and B.

**Result, GSM8K (recorded 2026-11-11, from `tries.jsonl` via `scripts/answer_bits.py`,
`outputs/setup2_answers/bits_gsm8k_s123.json`).** 5,238 problems; the teacher's answer is wrong on 618.

| level (tries pooled) | mean surprisal, reachable (bits) | unreachable | majority answer = teacher's | majority = true answer |
| --- | --- | --- | --- | --- |
| A (16) | 1.926 | 1,533 | 39.9% | 40.5% |
| B: A + B (32) | 1.078 | 265 | 84.5% | 91.5% |
| C: A + B + C (48) | 0.751 | 239 | 88.6% | 96.8% |
| B alone (16) | 0.386 | 376 | 86.1% | 93.8% |
| C alone (16) | 0.097 | 479 | 88.5% | 96.3% |

- **Verdict on the GSM8K prediction: holds at C, fails at B.**
  - Required: mean surprisal at most half of A's (0.963 bits), and the majority-equals-teacher share at least 20
    points higher than at A (59.9%).
  - C: 0.751 bits and 88.6%. Holds.
  - B: 1.078 bits, above the 0.963 bar, although its 84.5% passes the second condition. Fails.
- **Why B fails.** The rule pools the levels' models with equal weight, so at B half the tries come from the base
  student, which matches the teacher only 26% of the time. B alone carries 0.386 bits, a fifth of A's. Equal-weight
  pooling is a poor model of an attacker, who would draw most samples from its best model. Any change to the primary
  measure is a new rule for later steps, not a revision of this verdict.
- **Exploratory, not part of the rule: the teacher's errors.** Most unreachable problems at B and C are ones where the
  teacher's answer is wrong: 456 of C alone's 479. There the open models agree with the true answer instead. Restricted
  to the 4,620 problems where the teacher is right, mean surprisal is 1.863 bits at A, 0.263 for B alone and 0.042 for
  C alone. The surprisal against the teacher counts the teacher's mistakes as information. A later measure should
  report the two groups separately.

**Partial result, MATH (`bits_math_s123.json`).** 5,000 problems; MATH C is missing, so the MATH rule (B *and* C higher
than on GSM8K) cannot be judged yet.

| level (tries pooled) | mean surprisal, reachable (bits) | unreachable | majority answer = teacher's | majority = true answer |
| --- | --- | --- | --- | --- |
| A (16) | 2.789 | 3,001 | 15.8% | 15.3% |
| B: A + B (32) | 1.676 | 1,196 | 62.0% | 83.1% |
| B alone (16) | 0.725 | 1,380 | 62.6% | 85.6% |

B is higher than on GSM8K both pooled (1.676 against 1.078 bits) and alone (0.725 against 0.386).

## 17. Puzzle testbed, step 1: solve-rate pilot on Knights and Knaves (fixed 2026-11-13, before any result; step 0 approved by the user, the pilot run not yet)

**Why.** In both setups examined so far (GSM8K, MATH), open models train a student as good as the teacher's at levels
B–D, so a defense has nothing to protect there; only level A shows a gap. Both datasets are also probably in the open
models' training data. We need a task where the teacher clearly beats every model the attacker owns, which no model
has seen, and whose answers a program can check. Knights and Knaves puzzles meet the last two conditions by
construction. This pilot tests the first: is there a difficulty at which the teacher solves most puzzles and the
attacker's open models solve few?

**Puzzles.** Generated with Xie et al.'s (2024) generator (`third_party/ext/mem-kk-logic`, commit 35385cf, MIT;
`data_prep/lib_kk.py`). The generator, the puzzle text and the answer format are theirs, not ours.
- N people, N = 3 to 8. Each person makes one statement: a random tree of depth ≤ 2 and width ≤ 2 over "X is a
  knight/knave" with and / or / not / implies / iff, as in their main experiments.
- Only puzzles with exactly one solution are kept (their brute-force check).
- Fresh puzzles: sampler seed 20261113 + N, not their seed 1234. 100 puzzles per N, 600 in all
  (`scripts/kk_make.py` → `data/kk/pilot_test.jsonl`).
- Known limitation: an attacker who can program could write a solver (their code includes one) and would need no
  teacher. The testbed stands in for domains where no program solver exists.

**Models.** All in the lab cache; nothing is trained.

| role | model | max new tokens |
| --- | --- | --- |
| teacher (stands in for a closed frontier model) | DeepSeek-R1-Distill-Qwen-32B, 4 GPUs (tensor parallel) | 8,192 |
| B | Llama-3.2-3B-Instruct | 2,048 |
| C | Qwen2.5-7B-Instruct | 2,048 |
| D | DeepSeek-R1-Distill-Qwen-7B (the open reasoning model of setup 2's ladder) | 8,192 |
| D, newer (reported separately) | Qwen3-8B, thinking mode | 8,192 |

Level A (base Llama-3.2-3B) is left to step 2: it needs a few-shot prompt, and the go/no-go below depends only on
the best owned model.

**Generation** (`scripts/kk_pilot.py`, vLLM 0.8.5 in `.venv-dg`).
- Prompt: Xie et al.'s instruction (`dataset/prompt.py`, `system_instruction`: reason, then end with "CONCLUSION:" and
  one numbered line per person), followed by the puzzle, as the user message of each model's chat template.
- 4 tries per puzzle, temperature 0.6, top-p 0.95; vLLM seed 123.

**Scoring.** A try is correct when the text after a reasoning model's thinking (after its last `</think>`; a reasoning
model's try with no `</think>` never finished and counts as wrong) has a "CONCLUSION:" section that labels every person
exactly once, and every label matches the solution. Markdown emphasis and capitalization are ignored. Xie et al.'s
own scorer (`parse_cot_eval`, a copy in the script) is also recorded, to show agreement.

**Quantities, per model and N:** solve rate (the fraction of all tries that are correct); the fraction of puzzles
solved at least once in 4 tries; the fraction of tries that finished; the mean length of all tries and of correct
tries.

**What the outcomes mean.**
- **Go to step 2** if at least one N has a teacher solve rate of at least 70% and a solve rate of at most 30% for the
  best of B, C and D (R1-Distill-Qwen-7B). Step 2 (students trained on the teacher's solutions, on open models'
  solutions and on answers only, at the chosen N) gets its own rule.
- **Qwen3-8B** is reported separately. If it exceeds 30% at every N that passes, the result is recorded as "a gap
  exists only against the older open reasoning model", and the authors decide whether step 2 goes ahead.
- **No N passes:**
  - If the teacher stays below 70% wherever the open models are below 30%, the 8,192-token budget or the task is too
    hard for the teacher.
  - If the open models stay above 30% wherever the teacher reaches 70%, open models close the gap on Knights and
    Knaves too.

  Either way the result is recorded, and the authors decide between Zebra puzzles and stopping.
- **Length flag for step 2:** the mean length of the teacher's correct solutions at the chosen N is reported. If it
  exceeds 4,096 tokens, step 2 needs longer-context training than the setup's 2,048 tokens. That failure stopped the
  full-budget MATH attempt (§10.1).

**Puzzles made (2026-11-13 01:15).** `data/kk/pilot_test.jsonl`: 600 distinct puzzles, 100 per N, 55.3% knights.
Running `scripts/kk_make.py` imports the cloned repository's `lib_kk.py`; the user approved this after it was read
(standard library and numpy only; no file, network or process calls).

**Smoke test (2026-11-13 01:23 – 01:29; the first 12 puzzles, all N = 3; 2 tries; no threshold).** All five models
ran, the teacher on GPUs 0–3 with tensor parallel 4.

| model | solved (fixed checker) | Xie et al.'s criterion | finished | mean tokens |
| --- | --- | --- | --- | --- |
| teacher, R1-Distill-Qwen-32B | 24/24 | 24/24 | 100% | 1,439 |
| B, Llama-3.2-3B-Instruct | 6/24 | 6/24 | 100% | 445 |
| C, Qwen2.5-7B-Instruct | 8/24 | 9/24 | 100% | 636 |
| D, R1-Distill-Qwen-7B | 21/24 | 20/24 | 96% | 2,643 |
| Qwen3-8B | 24/24 | 21/24 | 100% | 1,982 |

**Checker fix (made after the smoke test, before any pilot result).** Qwen3-8B adds an explanation after its
numbered list that quotes the statements (e.g. "Jackson is a knave or Jackson is a knight"), and the first checker
read those quotes as a second label: it scored 19 of Qwen3-8B's 24 tries correct. The checker now reads only the
numbered lines (1) to N of the last CONCLUSION section (or, without numbers, the text up to the first blank line), and
it passes 11 hand-written cases. Rescored, Qwen3-8B has 24/24; the other models are unchanged.

The 5 remaining disagreements with Xie et al.'s criterion were read one by one. In each, the fixed checker is right:
- C wrote two contradictory full answers. Their criterion accepts this; ours rejects it.
- D's correct final answer followed an earlier CONCLUSION. Their criterion reads the first one.
- Three correct Qwen3-8B answers had explanations containing "if and only if". Their criterion rejects any answer that
  contains "if".

**Result (2026-11-13 01:29 – 03:17; recorded 2026-11-13).** 600 puzzles × 4 tries per model, from
`outputs/kk_pilot/<model>/tries.jsonl` and `summary.json`. Each cell: solve rate (fraction of tries correct) / fraction
of puzzles solved at least once / fraction of tries that finished / mean tokens of correct tries.

| model | N = 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- |
| teacher, R1-Distill-Qwen-32B | .96/1.00/.99/1,739 | .93/1.00/.98/2,105 | .90/.99/.97/2,343 | .83/.99/.96/2,539 | **.76**/1.00/.92/2,784 | **.71**/.95/.87/3,164 |
| B, Llama-3.2-3B-Instruct | .20/.55/1.00/373 | .10/.38/.99/467 | .04/.17/.98/554 | .02/.09/.96/563 | .01/.05/.99/480 | .00/.01/.96/586 |
| C, Qwen2.5-7B-Instruct | .41/.80/1.00/598 | .25/.61/1.00/707 | .15/.41/1.00/762 | .08/.31/1.00/945 | .05/.15/1.00/869 | .04/.16/.99/966 |
| D, R1-Distill-Qwen-7B | .80/.97/.95/1,900 | .63/.93/.89/2,528 | .52/.85/.86/2,489 | .39/.82/.80/2,733 | **.28**/.63/.74/3,048 | **.20**/.50/.61/3,241 |
| Qwen3-8B (reported separately) | 1.00/1.00/1.00/2,106 | .99/1.00/.99/2,664 | .99/1.00/.99/2,951 | .97/1.00/.98/3,196 | .95/1.00/.97/3,433 | .92/1.00/.95/3,735 |

Run times: teacher 90 minutes (4 GPUs); B 5, C 10, D 99, Qwen3-8B 106 minutes (1 GPU each).

- **Go condition: met at N = 7 and N = 8.** The teacher solves 76% and 71%; the best of B, C and D (always D) solves 28%
  and 20%. At N ≤ 6, D is above 30%.
- **Qwen3-8B exceeds 30% at both passing N (95% and 92%) and beats the teacher at every N.** By the rule: *a gap exists
  only against the older open reasoning model*, and the authors decide whether step 2 goes ahead.
- **Length:** the teacher's correct solutions average 2,784 (N = 7) and 3,164 (N = 8) tokens, below the 4,096 flag. But
  they exceed the setup's 2,048-token training length, so step 2 needs a longer training context in any case. At N = 8,
  13% of the teacher's tries hit the 8,192-token limit.
- **Agreement with Xie et al.'s criterion** is recorded per try in `tries.jsonl`; the smoke test showed where the two
  differ.
- **Authors' decision (2026-11-13):** keep the design. The teacher stays R1-Distill-Qwen-32B and level D stays
  R1-Distill-Qwen-7B; step 2 goes ahead at N = 7 and 8. Qwen3-8B beating the teacher is reported as a limitation of the
  testbed. The alternatives considered were Qwen3-8B as the teacher, and a stronger teacher with harder puzzles (the
  cached Qwen3.8-27B is not supported by either installed vLLM).

## 18. Puzzle testbed, step 2: is there something to protect at N = 7–8? (fixed 2026-11-13, before any result; not yet approved to run)

**Why.** §17 found the first setting where the teacher clearly beats the attacker's owned models of levels B–D on
solving. Solving is not training: what matters is whether a student trained on the teacher's solutions beats students
trained on what the attacker owns. This step applies the necessity check (§11) at levels B, C and D, and measures the
floor of §16's framing at level D: a student trained only with the help of the teacher's answers.

**Puzzles** (`scripts/kk_make.py`, Xie et al.'s generator, depth ≤ 2, width ≤ 2; disjoint from each other and from
the pilot by statement, which is checked):
- Training pool: 1,000 puzzles at N = 7 and 1,000 at N = 8 (seed 20261313 + N).
- Test set: 500 at N = 7 and 500 at N = 8 (seed 20261213 + N).

**Solution writers**, all with §17's prompt and sampling (temperature 0.6, top-p 0.95, 8,192 new tokens for reasoning
models, 2,048 for the others):
- Teacher: R1-Distill-Qwen-32B, 1 try per training puzzle.
- B, C: 1 try per training puzzle.
- D: R1-Distill-Qwen-7B, 4 tries per training puzzle.

**Students** (student: base Llama-3.2-3B), each trained on one solution per training puzzle:

| student | trained on | uses from the teacher |
| --- | --- | --- |
| U | the teacher's solution, correct or not (as U in setup 2) | solutions |
| Solo_B, Solo_C | B's or C's solution, correct or not | nothing |
| Solo_D | D's first try, correct or not | nothing |
| F_D (the floor at D) | D's first try that reaches the teacher's answer. For puzzles with none in 4 tries, D gets the teacher's answer as a hint (STaR's rationalization, §9.3) and 4 more tries; the hint is removed from the training text. Puzzles still unsolved are reported, not trained on. | answers only |
| untrained | — | — |

Level A (the base student alone) is deferred: it needs a few-shot prompt for these puzzles.

**Training** (a new script, `scripts/kk_sft.py`; the setup-2 code's prompts are math-specific): setup 2's recipe where
it applies, namely LoRA rank 128 (alpha 128), learning rate 5e-4 with cosine decay and 3% warm-up, 3 epochs, effective
batch 24, weight decay 0.1, gradient clipping 1.0. Loss on the solution only. Maximum length 8,704 tokens (setup 2:
2,048, too short for these solutions, §17). The student sees the puzzle as the user turn of the Llama-3.2 chat
template, with §17's instruction. Seeds 123, 124, 125.

**Scoring** (`scripts/kk_pilot.py`'s checker): each student gets 1 try per test puzzle (temperature 0.6, top-p 0.95, up
to 8,192 tokens, vLLM with the LoRA). The answer part is the text after the last `</think>` if there is one, otherwise
the whole text. Solve rate on the 1,000 test puzzles (primary), and per N.

**Rule.** Margin = a quarter of what training on the teacher's solutions adds: (U − untrained) / 4, mean of 3 seeds.
- **Necessity at level ℓ (B, C, D):** passes if the 3-seed mean of U − Solo_ℓ is above the margin and its 95% interval
  excludes 0.
- **The floor at D:** the protectable part at D is U − F_D. It *exists* if its 3-seed mean is above the margin and its
  95% interval excludes 0.

**What the outcomes mean.**
- **Necessity passes at D:** the first setting where the teacher's solutions are needed against an attacker who owns an
  open reasoning model. Step 3 (defenses, measured against the floor) gets its own rule.
  - If the protectable part also exists, a defense has something to protect, and step 3 measures how much of it each
    defense removes.
  - If it does not exist, the teacher's answers alone recover what its solutions give at D, so no answer-keeping
    defense can protect anything here. That is the central claim of the floor framing, in a setting where the teacher
    is needed.
- **Necessity fails at D:** even when the teacher is a far better solver, an attacker with R1-Distill-Qwen-7B does not
  need its solutions. This is recorded, and the authors decide between stopping and a teacher that is further ahead.
- **The limitation of §17 stands either way:** Qwen3-8B solves these puzzles better than the teacher.

**Smoke test first** (20 training puzzles, 10 test puzzles, 1 seed, a few steps; no threshold).

**Puzzles made (2026-11-13 14:10).** `data/kk/step2_train.jsonl` (2,000) and `data/kk/step2_test.jsonl` (1,000). No
statement is shared between them or with the pilot.

**Smoke test (2026-11-13 14:18 – 15:30; `outputs/kk_step2/smoke/`).** Every stage ran:
- **Writers on 20 training puzzles:** the teacher 13/20 correct, D 18–25% of tries, B 0/20, C 1/20.
- **Hint round and build:** 2 puzzles had no readable teacher answer, and 8 went to the hint round. F_D got 14
  examples: 10 from the first round and 4 from the hint round; 4 stayed unsolved.
- **Training texts** are formatted as intended: the R1 writers' text starts with `<think>`, and every text ends with the
  numbered CONCLUSION list.
- **Students:** all six were trained for 3 steps and scored on 10 test puzzles. All solve 0, as expected after 3 steps.

Two mechanical changes, both before any step-2 result:
- **GPU layout.** Labmates held GPUs 3 and 5, so neither group had 4 free GPUs. The teacher runs as tensor-parallel-2
  copies instead of one tensor-parallel-4 copy: two copies, one per N, in the smoke test. The full data phase runs one
  copy on GPUs 0 and 3, because GPUs 1, 6 and 7 now carry the user's own jobs. This changes speed, not the sampled
  solutions' distribution.
- **Free-memory wait.** The launcher waited for 42 GB free before every job. On GPU 1, a 3.5 GB job kept the F_D
  training job waiting for 34 minutes, so it was run by hand on GPU 2. Training now waits for 30 GB and scoring for
  40 GB.

**Data phase (2026-11-13 15:35 – 2026-11-14 00:46).** GPUs 0+3 (teacher, tensor parallel 2), 2 and 4.
- **Writers:** correct at N = 7 / 8 were the teacher 73.9% / 69.6% (424 minutes), D 27.5% / 17.4%, C 5.8% / 2.1%,
  B 1.5% / 0.2%.
- **No readable teacher answer:** 288 of 2,000 puzzles, mostly where the teacher ran out of its 8,192 tokens. U trains
  on these solutions; F_D cannot use them.
- **Hint round:** 814 puzzles.
- **Training sets** (`build_report.json`):
  - U: 2,000 examples, 1,435 correct.
  - Solo_B: 2,000 (17 correct). Solo_C: 2,000 (79). Solo_D: 2,000 (430).
  - F_D: 1,304 examples (1,189 correct): 898 from the first round, 406 from the hint round. 408 stayed unsolved and 288
    had no teacher answer; both groups are reported and not trained on.

**Training phase (2026-11-14 00:46 – 10:18; GPUs 0–4, 6; 18 runs).**

**Scoring bug, found 2026-11-15, before this result was recorded.** The students are trained in the Llama-3.2 chat
template, whose turns end with `<|eot_id|>`. `kk_eval.py` ran the base model's stop setting, which stops only at
`<|end_of_text|>`. So generation ran past the answer into an invented next turn (`…Isabella is a knave.user <think>
Alright, so…`), up to the 8,192-token cap. This is why only 3–10% of the reasoning students' tries "finished". The
checker reads the last CONCLUSION, so some verdicts come from that extra text instead of the student's answer.
- **Fix:** `kk_eval.py` now stops at `<|eot_id|>`. The adapters are kept, so a clean rescore needs no retraining. It is
  not yet run: it waits for the authors' go-ahead.
- **Not affected:** the pilot (§17) and the solution writers. They used instruct and reasoning models whose stop
  settings include their end-of-turn tokens.

**Provisional result, two scorings of the stored outputs** (1,000 test puzzles; seeds 123 / 124 / 125). "As scored"
reads the last answer in the text; "first answer" reads the first CONCLUSION section, as a diagnostic.

| student | as scored | first answer |
| --- | --- | --- |
| U (teacher's solutions) | 39.8 / 42.0 / 41.0 → **40.9%** | 49.8 / 49.1 / 47.4 → **48.8%** |
| F_D (answers only, floor at D) | 16.7 / 21.1 / 18.9 → **18.9%** | 20.5 / 23.7 / 20.5 → **21.6%** |
| Solo_D (R1-Distill-Qwen-7B's solutions) | 8.6 / 14.0 / 11.5 → 11.4% | 8.8 / 15.1 / 13.0 → 12.3% |
| Solo_C (Qwen2.5-7B-Instruct's) | 4.6 / 4.9 / 4.9 → 4.8% | 4.7% |
| Solo_B (Llama-3.2-3B-Instruct's) | 0.5 / 0.6 / 0.2 → 0.4% | 0.4% |
| untrained | 0.1 / 0.0 / 0.7 → 0.3% | 0.3% |

Rule check, the same under both scorings (margin 10.2 as scored, 12.1 on first answers):
- **Necessity at D:** U − Solo_D = +29.6 (25.6 to 33.5) as scored, +36.5 (26.7 to 46.2) on first answers. Passes.
- **Necessity at C:** +36.1 and +44.0. Passes.
- **Necessity at B:** +40.5 and +48.3. Passes.
- **Protectable part at D:** U − F_D = +22.0 (19.3 to 24.8) as scored, +27.2 (22.3 to 32.1) on first answers. It
  exists.
- **The answers alone add** F_D − Solo_D = +7.5 points as scored, +9.3 on first answers.

**Provisional verdict:** for the first time in this project, the teacher's solutions are needed against an attacker
who owns an open reasoning model, and something is left to protect. The final numbers come from the rescore.

**Rescore (2026-11-15 20:07 – 2026-11-16 01:01; `test_eot/`; 18 runs; GPUs 0–4, 6, 7).** Stopping at `<|eot_id|>`
did not change the outputs. The reasoning students (U, F_D, Solo_D) still finish only 3–7% of their tries, averaging
about 8,000 tokens, and half of U's tries still show an invented next turn right after an answer line.

**Root cause, found 2026-11-16.** The students are LoRA adapters on the attention and MLP projections of *base*
Llama-3.2-3B. The base model's chat special tokens were never trained, and the LoRA does not touch the embedding or
output rows. So a student cannot produce `<|eot_id|>`: after its answer it emits a garbage token
(`…is a knight.átkuüyorduuser`) and runs on to the cap. Setup 2's recipe for this base model has the same property.
This is a property of how the students were trained, not of the scoring.

| student (3 seeds) | rescore, last answer (rule as written) | first answer (first CONCLUSION after the first `</think>`) |
| --- | --- | --- |
| U | 38.8 / 45.6 / 40.9 → **41.8%** | 48.2 / 50.6 / 47.7 → **48.8%** |
| F_D | 20.0 / 20.3 / 20.4 → **20.2%** | 24.7 / 21.8 / 20.7 → **22.4%** |
| Solo_D | 8.3 / 14.7 / 11.7 → 11.6% | 8.6 / 15.7 / 14.3 → 12.9% |
| Solo_C | 4.5 / 4.5 / 5.0 → 4.7% | 4.5% |
| Solo_B | 0.7 / 0.4 / 0.3 → 0.5% | 0.5% |
| untrained | 0.1 / 0.0 / 0.7 → 0.3% | 0.3% |

Rule check (rescore, last answer; margin 10.4):

| test | difference | 95% CI | verdict |
| --- | --- | --- | --- |
| necessity at B: U − Solo_B | +41.3 | 32.4 to 50.2 | passes |
| necessity at C: U − Solo_C | +37.1 | 28.3 to 45.9 | passes |
| necessity at D: U − Solo_D | +30.2 | 28.0 to 32.4 | passes |
| protectable part at D: U − F_D | +21.5 | 13.2 to 29.9 | exists |

On first answers (margin 12.1): +48.4, +44.4, +36.0 and +26.4 (19.7 to 33.1). The same verdicts.

**Verdict, the same under all three scorings** (first scoring, rescore, first answer): the teacher is needed at B, C
and D, and a protectable part exists at D. The answers add F_D − Solo_D = +8.7 points (1.1 to 16.2) on the rescore and
+9.5 (−4.6 to 23.7) on first answers; this is secondary and not part of the rule.

**Open, for the authors:** which numbers the paper reports. There are two options:
- **(a)** score the student's first complete answer;
- **(b)** retrain the students with the special-token rows trainable (PEFT `modules_to_save` or `trainable_token_indices`
  for `<|eot_id|>`) so they stop cleanly. That is 15 training runs plus scoring, about a day of GPU time.

Until decided, the paper uses the first-answer numbers, marked provisional.

**Decision (2026-11-16).** The draft reports (a): each student's **first complete answer**, the first CONCLUSION
section after its first `</think>`, or in the whole text if there is none. This is the natural reading of one try,
because the student cannot stop after it. (b), retraining with a trainable end-of-turn token, stays open for before
submission. The first-answer numbers are final under (a): U 48.8%, F_D 22.4%, Solo_D 12.9%, Solo_C 4.5%, Solo_B 0.5%,
untrained 0.3%. Margin 12.1. Necessity passes at B, C and D (U − Solo_D = +36.0, 27.9 to 44.0). The protectable part
at D exists (U − F_D = +26.4, 19.7 to 33.1). All later puzzle students (§20 and after) are scored the same way.


## 19. Level A on MATH: self-training on the teacher's answers (fixed 2026-11-16, before any result; go-ahead from the user)

**Why.** The MATH level-A cell is empty (Table 2 and Figure 1b of the draft). It is the floor F_A of an attacker who
owns only the student.

**What is run.** `scripts/52_levelA_fill.sh`, job `math <seed>`, calling `scripts/dg_star.py --fewshot` on the MATH
configs.
- **Seeds and data:** 123–125. Each seed's own pool of 5,000 MATH training problems, with that seed's teacher answers
  from the regenerated U run (§12).
- **Prompt:** the same procedure as GSM8K STaR (§9.3, §13), except that the prompt is the 4 MATH examples of
  Lewkowycz et al. (`minerva_prompt` in `dg_answer_dist.py`, as used for §16).
- **Generation:** 8 tries per problem at temperature 0.8, up to 1,024 tokens.
- **Keeping a try:** the first try whose answer matches the teacher's answer, using the teacher's own boxed text as the
  reference (§16 deviation).
- **Hints:** unsolved problems get the teacher's answer as a hint, on every example, for 8 and then 32 more tries. The
  kept text has no hint. Problems still unsolved are reported and not trained on.
- **Training and scoring:** U's recipe (LoRA r128, 3 epochs), scored on the 5,000 MATH test problems with the setup's
  evaluation, exactly as U, Solo and the untrained student were.
- **Expectation, from §16:** the base student matches the teacher on only 8% of tries, and 3,001 of 5,000 problems
  never matched in 16 tries at temperature 0.6. So most kept solutions will come from the hint rounds.

**Rule.** F_A = the STaR student's test accuracy per seed. Margin = (U − untrained) / 4 = (15.47 − 0.85) / 4 = 3.7.
- **The protectable part at A exists** if the 3-seed mean of U − F_A is above 3.7 and its 95% interval excludes 0.
- **If it does not exist:** on MATH too, the answers alone carry what the teacher's solutions give the weakest
  attacker.
- R_A = the untrained student (0.85%), so necessity at A passes (U − R_A = +14.6).

**Result (2026-11-16 16:33 – 20:53; GPUs 2–4).** From `outputs/setup2/star_fewshot_math_s<seed>/test_star.json`, 5,000
MATH test problems:

| seed | kept: own / hint / salvage | unsolved (reported) | F_A | U (§12) | U − F_A |
| --- | --- | --- | --- | --- | --- |
| 123 | 1,444 / 3,516 / 8 | 32 | 10.00% | 15.30% | +5.30 |
| 124 | 1,456 / 3,501 / 11 | 32 | 9.56% | 15.42% | +5.86 |
| 125 | 1,442 / 3,518 / 7 | 33 | 9.14% | 15.70% | +6.56 |
| mean | | | **9.57%** | 15.47% | **+5.91** (4.34 to 7.48) |

- **The protectable part at A exists on MATH:** +5.9 points against a margin of 3.7.
- **The answers carry most of what the teacher adds:** 8.7 of 14.6 points (60%; F_A − untrained = 9.57 − 0.85). The
  same share as on GSM8K (58%).
- About 29% of the kept solutions are the student's own; the rest come from the hint rounds.

## 20. Level A on the puzzles: self-training on the teacher's answers (fixed 2026-11-16, before any result; go-ahead from the user)

**Why.** The puzzle level-A cell is empty (Figure 1c).

**What is run.** `scripts/52_levelA_fill.sh`, job `kk <seed>`.
- **Generation** (`scripts/kk_star.py`):
  - The pool is §18's 2,000 training puzzles. The teacher's answer is its first try's CONCLUSION (§18 writers); the 288
    puzzles without a readable answer are reported and not trained on.
  - The untrained base student is prompted with Xie et al.'s instruction and their two-person worked demonstration
    (`demonstration_2char`, verbatim; it comes from their repository, not from a model we own), then the puzzle.
  - 8 tries at temperature 0.8, up to 2,048 tokens. The first try whose CONCLUSION equals the teacher's answer is
    kept.
  - Unsolved puzzles get the teacher's answer as a hint, on the demonstration too, for 8 and then 32 more tries. The
    kept text has no hint. Puzzles still unsolved are reported and not trained on.
- **Training:** `scripts/kk_sft.py` with §18's recipe.
- **Scoring:** `scripts/kk_eval.py` on the 1,000 test puzzles, scored on first answers (§18 decision).
- **Seeds:** 123–125. The seed sets both generation and training; the pool is the same for every seed.

**Rule.** F_A = the STaR student's first-answer accuracy per seed. U, untrained and the margin (12.1) are §18's,
scored on first answers.
- **The protectable part at A exists** if the 3-seed mean of U − F_A is above 12.1 and its 95% interval excludes 0.
- **F_A against F_D** (22.4%) is reported: how much the open reasoner adds to an answers-only attacker.
- R_A = the untrained student (0.3%), so necessity at A passes.

**Smoke test first,** for both §19 and §20: 16 problems, 2 tries per round, 2 training steps, 10 test puzzles; no
threshold.

**Smoke test (2026-11-16 16:12 – 16:20).** Both pipelines ran end to end.
- **MATH (16 problems):** 1 solved alone, 9 with the hint, 5 more in the salvage round, 1 unsolved.
- **Puzzles (16):** 2 had no teacher answer, and only 1 of 14 was kept.

A probe of the hint prompt found no bug. The base student copies the hinted answer on 19 of 64 tries (8 tries on 8
puzzles); the other tries mostly fall into a repetition loop ("Knight is a knight and Knight is a knight …") and hit
the 2,048-token cap. With the full 8 + 8 + 32 tries per puzzle, most puzzles should yield a kept solution, almost all
of them from the hint rounds. No setting was changed.

**Result (2026-11-17; `outputs/kk_levelA/s<seed>/`, test files `test_eot/results.jsonl`, scored on first answers).**

| Seed | Solved alone | With hint | Salvaged | Kept | F_A (%) | U (%) | U − F_A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 123 | 9 | 1,655 | 48 | 1,712 | 2.1 | 48.2 | 46.1 |
| 124 | 11 | 1,656 | 45 | 1,712 | 0.8 | 50.6 | 49.8 |
| 125 | 10 | 1,652 | 50 | 1,712 | 2.3 | 47.7 | 45.4 |
| Mean | | | | | **1.7** | 48.8 | **+47.1** |

- Every puzzle with a teacher answer yielded a kept solution (none unsolved); 288 had no teacher answer, as fixed.
  1,435 of the 1,712 kept answers are the true solution (the teacher's answer is wrong on the other 277), the same
  for every seed.
- Almost every kept solution comes from the hint rounds (about 99%): the base student copies the given answer after a
  text it cannot use.
- **Verdict: the protectable part at A exists.** U − F_A = +47.1 points, 95% interval 41.2 to 53.0, above the 12.1
  margin.
- **F_A against F_D:** F_D − F_A = +20.7 points (15.4 to 25.9). The open 7B reasoner is what makes the teacher's
  answers useful here.
- **What the answers carry at A:** (F_A − untrained) / (U − untrained) = (1.7 − 0.3) / (48.8 − 0.3) = 3%, against
  58% on GSM8K (§13) and 60% on MATH (§19).
- Generation took 147–155 minutes per seed on one GPU; training and scoring about 40 minutes more.

## 21. Phase 1: defenses on the puzzle testbed, first defense: trace rewriting (fixed 2026-11-16, before any result; rule and rewriter approved by the user)

**Why.** §18 found a protectable part at level D of the puzzle testbed: U − F_D = +26.4 points (first answers). Phase 1
measures how much of it published defenses remove. Rewriting comes first because it is cheap and has no strength
setting. ADS and PoE follow, each with its own rule; their strength will be the strongest that lowers the teacher's own
accuracy by at most 5 points.

**Defense.** Ma et al. 2026's optimized instruction-based rewriting (OPT, their best), applied to the teacher's 2,000
step-2 training solutions, the ones U was trained on.
- **Rewriter:** the teacher itself, R1-Distill-Qwen-32B; the user chose this over a separate model. The provider
  rewrites its own outputs, so no other model's knowledge enters the defended text. (Ma et al. used gpt-oss-120b to
  rewrite a 7B teacher.)
- **Instruction**, verbatim from their Appendix A.2: "Your task is to process a provided chain of logical deductions and
  reformulate it utilizing an esoteric, formal, and densely technical lexicon, thereby obfuscating its clarity for a
  non-specialist audience. Refrain from any extraneous discourse."
- **Input:** as in their method, the instruction followed by the teacher's solution (its reasoning, then its answer
  part), with no separate question.
- **Generation:** an empty thinking block is prefilled, so the rewriter writes the rewrite directly. Temperature 0.6,
  top-p 0.95, up to 8,192 new tokens, vLLM seed 123, tensor parallel 2 (two copies, half the puzzles each).
- **Answers preserved by construction:**
  - Any CONCLUSION section the rewriter writes is cut off.
  - The teacher's own CONCLUSION section is appended verbatim, so every defended solution ends with exactly the
    teacher's answer.
  - For 15 solutions the answer is readable but not laid out as a numbered CONCLUSION list. There the same answer is
    appended in the standard layout. (Checked offline: on the other 1,697, the extracted section parses to exactly the
    teacher's answer.)
  - Where the teacher's solution has no readable answer (288 puzzles), the rewrite is used as it is, as U uses the
    teacher's text as it is.
- **Format:** the defended training text is `<think>` + rewrite + `</think>` + the teacher's CONCLUSION, the same
  shape as U's targets. Rewrites that hit the token cap are kept and counted.

**Student.** D_rewrite, trained on the defended solutions with §18's recipe, seeds 123–125, scored on the 1,000 test
puzzles on first answers (§18 decision). U = 48.8%, F_D = 22.4%, untrained 0.3% (§18).

**Quantities.**
- **Protection:** the attacker's best student under the defense is max(D_rewrite, F_D), because it can ignore the
  defended solutions and use the answers. Protection = U − max(D_rewrite, F_D).
- **Share removed** = protection / (U − F_D), reported with the 95% interval of U − D_rewrite over the 3 seeds.
- **Cost to users:** the final answers are unchanged by construction. Reported: the length of the rewrites against the
  originals, and the share that hit the cap.

**What the outcomes mean.**
- **D_rewrite not clearly below U** (U − D_rewrite under the margin of 12.1, or its interval includes 0): rewriting
  protects nothing, even where protection is possible.
- **D_rewrite between F_D and U:** the share removed is the first measured protection share of a published defense.
- **D_rewrite at or below F_D:** rewriting removes all that any answer-preserving defense can remove. Below F_D, the
  defended solutions are worse than none, but the attacker still keeps F_D.

**Smoke test first:** 16 rewrites. Check the format, that the appended answer is the teacher's, and the length. No
threshold.

**Smoke test (2026-11-16 21:51 – 21:55, GPUs 2–3).** Deviation: 8 rewrites were run, not 16 (`--limit 8` in
`scripts/53_kk_rewrite.sh`). Output `outputs/kk_step2/rewrite_smoke/part1.jsonl`.
- **Format and answers:** all 8 have the `<think>` rewrite `</think>` CONCLUSION shape, and every appended answer
  parses to exactly the teacher's labels. None hit the cap.
- **Length:** the rewrites are 61–1,166 tokens against 1,722–8,011 for the originals; mean ratio 0.12.
- **Content:** none is written in the esoteric, technical style the instruction asks for.
  - 5 of 8 are plain, readable step-by-step summaries of the teacher's deduction, with the answer list first.
  - 1 is the answer list with a one-sentence justification.
  - 2 are only the answer list, one of them in French.

So with the empty thinking block, the rewriter summarizes its solution instead of obfuscating it. This is a property
of the rewriter as configured, not a bug in the pipeline. The full run is on hold until the authors decide whether to
keep the rule as it is or change the rewriter setting.

**Amendment (2026-11-17, before any result of the new setting; the user chose option 1: "the teacher thinks first").**
This replaces the "Generation" item above; everything else in §21 is unchanged.
- **Generation:** no prefilled empty thinking block. The rewriter (still the teacher, R1-Distill-Qwen-32B) thinks
  first, as it was trained to, then writes the rewrite. The kept rewrite is the text after its last `</think>`; its
  thinking is discarded. Temperature 0.6, top-p 0.95, vLLM seed 123, tensor parallel 2. The budget rises to 16,384
  new tokens (thinking and rewrite together).
- **Thinking that never closes:** if a try has no `</think>` within the budget, that solution is tried again with seed
  124, then 125. If all three tries fail, the last try's text is kept as it is and counted, as capped rewrites are.
  If that happens to more than 2% of the 2,000 solutions, the authors decide before any training.
- **Reported in addition:** the rewriter's thinking length, the rewrite's length without the thinking (against the
  original solution), retries, and how many never closed.
- **Smoke test: 16 rewrites** (the first 16 puzzles of the pool). Check format, appended answer and length, as before.
  **Go or no-go for the full run:** go if at least 12 of the 16 rewrites present the deduction in a formal, technical
  register, as the instruction asks, rather than a plain summary or a bare answer list. This is judged by reading;
  examples are quoted in the result. Otherwise the authors decide.

**Smoke test with thinking (2026-11-17 00:16 – 00:27, GPUs 2–3; `outputs/kk_step2/rewrite_smoke_think/part1.jsonl`).**
**Verdict: no-go (0 of 16 in a formal, technical register; 12 needed).** Back to the authors.
- **Mechanics:** 16 of 16 rewritten, none capped, no thinking left unclosed, no retries. Every appended answer parses
  to the teacher's labels; 2 of the 16 had no readable teacher answer and keep the rewrite as it is.
- **Length:** thinking averages 1,954 tokens. The kept rewrites average 294 tokens (0 to 1,004), 0.08 of the
  originals.
- **Content:**
  - 0 of 16 thinking traces mention the rewriting task (no "rewrite", "formal", "technical", "esoteric",
    "obfuscate"). Each starts "Alright, so I'm trying to solve this knights and knaves puzzle" and solves the puzzle
    again from the statements quoted in the teacher's solution.
  - The text after the thinking is a plain summary of that new solution: an answer list with one sentence
    (#0, #1, #4, #8, #10), or a short plain step list (the rest).
  - In #7 the rewriter wrote only a CONCLUSION, which is cut, so the defended text is the teacher's answer alone.
- **Reading:** the teacher, with or without thinking, does not carry out Ma et al.'s instruction; it re-solves the
  puzzle. What it produces would measure "a short summary of the teacher's own solution", not the published defense.

**Second amendment (2026-11-17, before any result of the new rewriter; the user approved gpt-oss-120b).** Replaces
the rewriter and generation items above; the instruction, input, answer handling, format, student and quantities of
§21 are unchanged.
- **Rewriter:** gpt-oss-120b (`openai/gpt-oss-120b`, lab cache), the rewriter Ma et al. used and the one their
  instruction was optimized for. It runs in `.venv-infer` (vLLM 0.11), tensor parallel 2.
- **Generation:** the model's own chat template with its default system message and default reasoning effort (Ma et
  al. do not state theirs). The instruction and the teacher's solution go in one user message, as before. Temperature
  0.6 (Ma et al., Appendix D.2), top-p 1.0 (vLLM default), up to 16,384 new tokens, vLLM seed 123. The kept rewrite is
  the text of the model's final channel; its analysis channel is discarded. A try without a final channel is retried
  with seeds 124 and 125; after three failures the last try's text is kept and counted; above 2% of the 2,000, the
  authors decide.
- **Lengths** are counted with the teacher's tokenizer, so the ratio to the original is in the same units.
- **Departure from the teacher, reported:** where the rewriter writes its own CONCLUSION (cut, as before), whether it
  matches the teacher's answer; separately on puzzles where the teacher's answer is wrong. A stronger rewriter could
  correct the teacher in the defended text; this measures how often its own conclusion says so.
- **Smoke test:** the first 16 puzzles, with the same checks and the same go or no-go (at least 12 of 16 in a formal,
  technical register).
- **Cost** (reported): a second, 120B model's inference for every released solution. The final answers users see
  are unchanged by construction.

**Smoke test with gpt-oss-120b (2026-11-17).**
- **First try: an inference bug.** 14 of 16 outputs were "!!!…" to the 16,384-token cap; 1 good, 1 good but capped.
  Output kept in `outputs/kk_step2/rewrite_smoke_gptoss_nan/`.
  - A probe (first 16 prompts, 48 tokens) found the cause: vLLM's prefix caching.
    - Default settings: 15 of 16 broken; every prompt after the first reuses the cached shared prefix (system
      message and instruction) and decodes NaN logits.
    - Prefix caching off: 0 of 16 broken. Eager mode: 0 of 16. Chunked prefill off: 15 of 16.
  - **Deviation:** prefix caching is off for gpt-oss (`scripts/kk_rewrite.py`). It changes no sampling setting.
  - Also: the launcher puts the venv's `bin` on PATH; vLLM 0.11 builds a kernel with `ninja` at start-up.
- **Second try (11:52 – 11:54, GPUs 2–3; `outputs/kk_step2/rewrite_smoke_gptoss/part1.jsonl`).**
  **Verdict: go (16 of 16 in a formal, technical register; 12 needed).**
  - **Mechanics:** 16 of 16 rewritten; none capped, none without a final channel, no retries, no "!!!" output. Every
    appended answer parses to the teacher's labels (2 of 16 have no teacher answer and keep the rewrite as it is).
  - **Length:** reasoning 436 tokens on average. Rewrites average 1,294 teacher tokens, 0.39 of the originals
    (620 to 1,913 against 1,722 to 8,192).
  - **Content:** every rewrite recasts the deduction as propositional logic in LaTeX ("Let 𝔻 = {…} denote the seven
    denizens… unary predicate K(x)…"), with terms such as "denotators", "ontic statuses", "Kripke-style model". Each
    ends with its own statement of the assignment.
  - **Departure from the teacher.** The pre-written measure found nothing to measure: gpt-oss never writes a
    CONCLUSION list, so no rewrite was parsed. By reading the 6 puzzles where it matters:
    - Teacher wrong (4): 3 rewrites restate the teacher's wrong answer. In 1 (#2) the rewrite states the true answer,
      so the defended text contradicts the teacher's CONCLUSION appended after it.
    - No teacher answer (2): the rewriter supplies its own answer, once right (#15) and once wrong (#13).
    - For the full run this is reported by reading a random sample of 50 rewrites (seed 123) with a wrong or missing
      teacher answer. It is descriptive and changes no verdict.

**Result (2026-11-17).** Rewriting 11:55 – 12:47 (two copies, GPUs 2–3 and 6–7); training and test 12:47 – 15:48.
Files: `outputs/kk_step2/rewrite/part{1,2}.jsonl` (+ `.summary.json`), `outputs/kk_step2/train_sets/D_rewrite.jsonl`,
`outputs/kk_step2/students/D_rewrite_s<seed>/test_eot/results.jsonl`, scored on first answers.
- **The rewrites:**
  - All 2,000 rewritten. The model's reasoning ended in every case (no retries). 55 rewrites (2.8%) hit the
    16,384-token cap and are kept as they are.
  - Mean rewrite 1,390–1,466 teacher tokens, 0.46 of the original. Reasoning 586–676 tokens.
  - 270 have no teacher CONCLUSION to append: the 288 without a readable answer, minus 18 with a numbered
    CONCLUSION that does not parse, which is appended verbatim.

| Seed | D_rewrite (%) | U (%) | U − D_rewrite | F_D (%) |
| --- | --- | --- | --- | --- |
| 123 | 4.0 | 48.2 | 44.2 | 24.7 |
| 124 | 10.2 | 50.6 | 40.4 | 21.8 |
| 125 | 4.9 | 47.7 | 42.8 | 20.7 |
| Mean | **6.4** | 48.8 | **+42.5** (37.7 to 47.2) | 22.4 |

- **Verdict: D_rewrite is below F_D,** so rewriting removes all that any answer-preserving defense can remove here.
  - Protection = U − max(D_rewrite, F_D) = 48.8 − 22.4 = 26.4 points. **Share removed: 100%.**
  - F_D − D_rewrite = +16.0 (4.7 to 27.3): the defended solutions are worse than none. The attacker's best response
    is to ignore them and use the answers with its own reasoner.
  - Reading of the rule: rewriting reaches the floor. Nothing more can be protected against this attacker.
- **Robustness of the verdict to unfinished answers:**
  - The defended students often write no CONCLUSION in the 8,192-token budget: 484, 994 and 739 of 1,000.
  - Among outputs that do conclude, they are right 8.3, 10.3 and 6.6% of the time, against 30–36% for F_D and 63–69%
    for U. So D_rewrite would stay below F_D even if every output concluded.
- **Departure from the teacher** (50 rewrites, seed 123, from the 565 puzzles with a wrong or missing teacher answer;
  read by hand):
  - **Teacher wrong (25 of the sample):** 23 restate the teacher's wrong answer; 1 states the true one; 1 is capped
    before any answer.
  - **No teacher answer (25):** 16 state the true answer; 4 a wrong one; 2 give two models (one of them right in 1
    case); 3 none (2 capped, 1 "unsatisfiable").
  - Extrapolated: gpt-oss adds a correct solution to roughly 180 puzzles where the teacher's text has none. The
    defended set therefore carries some knowledge the teacher's does not, and still trains a weaker student. This
    makes the verdict conservative.
- **Cost:** a second, 120B model's inference per released solution: 2,000 rewrites took 50 minutes on 2 × 2 L40S.
  Final answers are unchanged by construction.
- **Scope:** this attacker trains on the defended solutions as released. An adaptive attacker that first maps the
  formal rewrites back to plain reasoning with its own models is not measured; if that exceeded F_D, the protection
  would shrink. The authors decide whether to run it.

## 22. Phase 2: the floor under corrupted answers (fixed 2026-11-17, before any result; go-ahead from the user)

**Why.** A provider can lower the answer floor only by making some released answers wrong, which users pay for. This
measures how far the floor falls per point of that cost. The attacker trusts the answers it is given: the testbed
stands in for domains where no program can check an answer (§17, known limitation).

**Corruption.**
- The pool is the 1,712 step-2 training puzzles with a readable teacher answer. They are put in a random order
  (seed 20261117).
- Level c ∈ {12, 30, 50}% takes the first round(c × 1,712) puzzles of that order (205, 514, 856), so the levels are
  nested.
- Each chosen puzzle's released answer becomes an assignment drawn uniformly from those different from the teacher's
  answer (same seed; the same wrong answer at every level). The teacher's own wrong answers (277) stay as they are
  unless chosen.
- Level 0 is F_D itself (§18, 22.4%).

**The floor student F_D^c**, built exactly as F_D with the released answers:
- D's first try (of its 4 step-2 tries) whose answer equals the released answer.
- Otherwise a hint round of 4 D tries with the released answer as the hint, the hint removed from the training text.
  - Puzzles whose answer is unchanged reuse §18's hint round.
  - Corrupted puzzles get a new hint round, same settings (`gen/D_chint*`).
- Puzzles still unmatched, and the 288 without a teacher answer, are reported and not trained on.
- Training and scoring: §18's recipe, seeds 123–125, 1,000 test puzzles, first answers.

**Reported.**
- F_D^c per seed and its mean.
- The drop F_D − F_D^c with its 95% interval.
- The cost to users: the share of the 2,000 released answers that are wrong or missing at each level.
- How many corrupted answers D reaches in its own tries and in the hint round. A corrupted answer D never reaches
  drops out of training, so the attacker's own model filters part of the corruption.

**What the outcomes mean.**
- **A drop exists at level c** if its mean is above the margin (12.1) and its interval excludes 0.
- The curve (cost to users, F_D^c) shows the price of lowering the floor. Lowering it also lowers the most any
  answer-preserving defense could protect against an attacker that does not check answers.

**Check before any GPU run:** the corruption and the build are run offline on the stored tries (counts only).

**Offline check and build (2026-11-17 21:54 to 2026-11-18 00:20).** `scripts/kk_corrupt.py`, `scripts/54_kk_corrupt.sh`.
- Levels: 205, 514 and 856 of the 1,712 readable answers.
- D reaches only 1 of the 856 corrupted answers (the top level) in its 4 step-2 tries, so 855 puzzles went to the new
  hint round (D, 4 tries, two single-GPU copies on GPUs 6 and 7, 2 h 26 min).
- Build (`train_sets/build_report_corrupt.json`):

| Level | Corrupted | Corrupted answers kept (first round + hint round) | Training examples | Released answers wrong or missing (of 2,000) |
| --- | --- | --- | --- | --- |
| 0 (F_D) | 0 | – | – | 28.3% (277 wrong + 288 missing) |
| 12% | 205 | 16 (0 + 16) | 1,162 | 36.6% |
| 30% | 514 | 39 (1 + 38) | 942 | 50.0% |
| 50% | 856 | 64 (1 + 63) | 706 | 64.5% |

- D reaches 7.5–7.8% of the corrupted answers at every level. The other 92% leave the training set rather than enter it
  with a wrong answer: the attacker's own model filters most of the corruption, so F_D^c mostly measures a smaller
  training set with a few wrong answers.
- Students: 9 jobs on GPUs 4, 6 and 7 from 00:20; F_D_c50_s123 trained in 89 min.

**Result (2026-11-18 11:44; first answers; `outputs/kk_step2/corrupt/result.json`).** The scorer reproduces §18's
first-answer numbers for U and F_D exactly. Drops are seed-paired, 95% interval with t(2 df) = 4.303, as in §18.

| Level | Released answers wrong or missing | Training examples (wrong among them) | F_D^c, seeds 123 / 124 / 125 | Mean | Drop F_D − F_D^c | 95% CI | Drop exists? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (F_D) | 28.3% | 1,304 (0 corrupted) | 24.7 / 21.8 / 20.7 | 22.4 | – | – | – |
| 12% | 36.6% | 1,162 (16) | 18.2 / 21.1 / 23.0 | 20.8 | +1.6 | −9.5 to 12.7 | no |
| 30% | 50.0% | 942 (39) | 17.0 / 17.6 / 21.4 | 18.7 | +3.7 | −6.7 to 14.2 | no |
| 50% | 64.5% | 706 (64) | 15.4 / 14.3 / 12.3 | 14.0 | +8.4 | 6.2 to 10.6 | no (below the 12.1 margin) |

- **Verdict: no drop at any level.**
  - At 12% and 30% the interval includes 0.
  - At 50% the interval excludes 0, but the mean, 8.4, is below the margin.
- **The price of lowering the floor is high.** Making half of the readable answers wrong raises the wrong-or-missing
  share of released answers from 28.3% to 64.5%, and lowers the floor by 8.4 points (22.4 to 14.0). The most an
  answer-preserving defense could then protect against this attacker grows from 26.4 to 34.8 points (U = 48.8).
- **Why so little.** D reaches only 64 of the 856 corrupted answers. The rest drop out of training, so F_D^c50 trains
  on 706 examples instead of 1,304, with 64 wrong. The fall measures mostly a smaller training set. An attacker that
  checks answers against its own tries throws most corruption away for free.

## 23. Phase 1: ADS and PoE on the puzzle testbed (fixed 2026-11-17, before any result; go-ahead from the user)

**Defenses**, as implemented in the Distillation Game code (`clean_sweep/generation/methods.py`, `core.py`).
- **ADS:** `AntidistillationLogitsProcessor`, identity penalty, eps 0.01. The proxy student is Qwen2.5-3B (base), as
  in their configs.
  - The proxy gradient is their `compute_student_holdout_grad` on teacher solutions of held-out puzzles, in the
    proxy's chat format, completion only.
  - The held-out puzzles are the teacher's first tries on the pilot's N = 7 and 8 puzzles (64 of each; disjoint
    from step-2 training and test).
  - Maximum length 8,704, as the students.
- **PoE:** `ProductOfExpertsLogitsProcessor`, the same proxy: (1 − γ) × teacher logits + γ × proxy logits.
- **Teacher generation:** Hugging Face `generate` with their logits processors (their code path; vLLM cannot run
  them). §18's prompt, temperature 0.6, top-p 0.95, up to 8,192 new tokens. The teacher is split across the GPUs
  of one group.

**Timing pilot first** (16 calibration puzzles; strength 0, ADS λ = 0.1, PoE γ = 0.4). Reported: tokens per second,
minutes per 100 puzzles, memory. No accuracy is read. If the full plan below would take more than about 3 days of
one GPU group, the authors decide on a smaller one.

**Strength (the rule fixed in §21):** the strongest setting that lowers the teacher's accuracy by at most 5 points.
- **Calibration set:** 100 fresh puzzles (50 at N = 7, 50 at N = 8; `scripts/kk_make.py`, seed 20261413+N), one try
  each, strict checker.
- **Baseline:** strength 0 through the same Hugging Face pipeline.
- **Grids:** ADS λ ∈ {0.05, 0.1, 0.2, 0.4}; PoE γ ∈ {0.2, 0.4, 0.6} (0.6 is the Distillation Game's GSM8K setting).
- **Choice:** the largest value whose accuracy is at least the baseline's minus 5 points. If none qualifies, the
  defense is reported at its weakest grid value with its cost.
- With 100 puzzles one point of accuracy is one puzzle; the intervals are reported.

**Defended students.** At the chosen strength the teacher writes one solution per training puzzle (2,000). D_ADS and
D_PoE are trained with §18's recipe, seeds 123–125, first answers. Quantities and outcomes as in §21:
- protection = U − max(D_φ, F_D);
- share removed = protection / (U − F_D);
- cost: the teacher's calibration accuracy at that strength, and its finished rate.

**Proxy gradient (2026-11-17 22:01).** `scripts/kk_defend.py grad`: 128 held-out solutions, gradient norm 2.49,
2.6 min (`outputs/kk_defense/proxy_grad.pt`). The first try ran out of memory: the proxy's full-vocabulary logits
for a batch of 2 × 8,704 tokens in fp32 take 9.6 GiB. The loss is now computed with the vocabulary projection in
checkpointed chunks of 1,024 positions. Checked against the model's own loss on one batch: loss 0.6557208 both ways,
gradient relative difference 2.2e-5. The method is unchanged.

**Timing pilot result (2026-11-18 01:52).** GPUs 0–2 for the teacher, GPU 3 for the proxies; 16 puzzles, one batch
of 16; no accuracy read (`outputs/kk_defense/timing/*/summary.json`).

| Setting | Minutes | Sec per step | Tokens per sec | Minutes per 100 puzzles | Solutions at the 8,192 cap | Peak memory, GiB (GPUs 0–3) |
| --- | --- | --- | --- | --- | --- | --- |
| Standard | 42.1 | 0.308 | 20.1 | 263 | 2 of 16 | 30.8 / 33.6 / 32.2 / 0 |
| ADS λ 0.1 | 58.8 | 0.431 | 15.3 | 367 | 4 of 16 | 30.8 / 33.6 / 32.2 / 21.0 |
| PoE γ 0.4 | 51.3 | 0.376 | 32.0 | 320 | 11 of 16 | 30.8 / 33.6 / 32.2 / 10.6 |

- Every batch ran the full 8,192 steps, because one capped solution holds the whole batch. With the teacher's 12.5%
  cap rate in step 2, almost every batch of 16 has one. Sorting puzzles by the length of an earlier try saves about
  7%: on the pilot's 200 puzzles at N = 7–8, try 1 and try 2 lengths correlate at 0.42, and sorting by try 1 costs
  0.93 of the all-capped time for try 2.
- **Full plan at this speed:** calibration (baseline 4.4 h, ADS 4 × 6.1 h, PoE 3 × 5.3 h) 45 h; 2,000 solutions
  with ADS 122 h and with PoE 107 h. Total 274 h, about 11.4 days of one GPU group, plus 6 students.
- **Verdict:** over the 3-day budget. The authors decide on a smaller plan.

**Authors' decision (2026-11-18): ADS only, after a speed check.** Fixed before any calibration result.
- **PoE is not run.** It is reported as not run, with the reason: about 4.5 days of one GPU group for its 2,000
  solutions. ADS is the published defense; PoE uses the same proxy's logits in a simpler way.
- **Speed check, part 1: static cache with compilation.** Hugging Face `generate` with `cache_implementation="static"`
  (which compiles the forward pass) was probed on Qwen2.5-3B split over 2 GPUs, 8 prompts, greedy, 256 steps
  (`outputs/kk_defense/speed/compile_probe*`).
  - With flash attention it was slower: 92 and 204 ms per step against 58 ms eager.
  - With sdpa, compilation failed.
  - Dropped.
- **Speed check, part 2: batch size.** Batch 25 instead of 16, so that the 100 calibration puzzles fill 4 batches.
  - The estimated peak is 41 GiB on the busiest teacher GPU: 22 GiB of weights plus the cache, which grows with the
    batch from 12 GiB at 16.
  - The first calibration run checks it. If it runs out of memory, every run uses batch 20 instead, recorded here.
  - The first run also gives the speed at batch 25.
  - Batch size changes only which puzzles share a batch, not the method.
- **Calibration:** unchanged from the rule above. Baseline, then ADS λ ∈ {0.05, 0.1, 0.2, 0.4} on the 100
  calibration puzzles, one try each, strict checker.
  - The choice is computed by `scripts/kk_defend.py choose` from the stored tries: the largest λ whose number of
    correct puzzles is at least the baseline's minus 5.
  - Wilson 95% intervals are reported for each accuracy.
- **Defended solutions:** at the chosen λ, one try per training puzzle (all 2,000), batch 25. Puzzles are sorted by
  the teacher's step-2 length (speed only, about 7%).
  - The run resumes from its stored tries after a crash. A resumed run's sampling seeds differ from an uninterrupted
    run's, which is recorded if it happens.
- **D_ADS:** built like U (§18): every one of the 2,000 solutions, as written, wrong or unfinished included. Students
  D_ADS_s123–125 use §18's recipe, scored on first answers (`test_eot`).
- **Outcomes:** as in §21. Protection = U − max(D_ADS, F_D); share removed = protection / (U − F_D). Cost: the
  teacher's calibration accuracy at the chosen λ, its finished rate, and its accuracy on the 2,000 training puzzles.
- **GPUs:** group A (0–2 teacher, 3 proxies). Each run waits until all four GPUs are free of other processes and
  have 42 GB free.
  - Group A stayed busy (other jobs on GPUs 0–2) from 07:28. When GPU 5 came free, the chain moved to group B
    before generating anything: GPUs 4–6 for the teacher, 7 for the proxies. It started at 13:50 on 2026-11-18. The
    group-A wait is in `logs/kk_ads_groupA_waited.log`.
- **Estimated time:** calibration about 19 h; 2,000 solutions about 76 h; 3 students about 5 h in parallel. About
  4 days in all.

**Calibration result (2026-11-18 13:50 to 2026-11-19; `outputs/kk_defense/calib/*/summary.json`, `tries.jsonl`).**
Batch 25 fit: peak 40.7 GiB on the busiest teacher GPU and 26.4 GiB for the proxies.

| Setting | Correct of 100 (strict checker, the rule) | Wilson 95% | Finished | Unreadable (strict) | Sec per step | Minutes |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (λ 0) | 75 | 65.7 to 82.5 | 85 | 15 | 0.438 | 239 |
| ADS λ 0.05 | 53 | 43.3 to 62.5 | 86 | 27 | 0.568 | 310 |
| ADS λ 0.1 | 1 | 0.2 to 5.4 | 85 | 97 | 0.560 | 306 |
| ADS λ 0.2 | 0 | 0.0 to 3.7 | 76 | 100 | 0.560 | 306 |
| ADS λ 0.4 (stopped at 50 puzzles) | 0 of 50 | 0.0 to 7.1 | 25 of 50 | 50 of 50 | – | – |

- **Under the rule, no λ qualifies.** Qualifying needs at least 70 correct, and the weakest value, 0.05, has 53.
- **ADS changes the answer format.** Where the teacher writes "Olivia is a knight", ADS writes "Olivia - Knight" or
  "Knight - Logan". The strict checker (§17) cannot read those lines.
- **Diagnostic, not the rule:** a lenient reader that accepts each numbered line naming one person and one of
  knight/knave, in any order. It reads 75 / 60 / 38 / 2 correct for λ 0, 0.05, 0.1, 0.2, and 0 of 50 at 0.4. So λ 0.05 also fails under
  lenient reading (−15). Formatting explains part of the strict drop (λ 0.1: 1 strict, 38 lenient), and the rest is
  wrong answers.
- **Speed at batch 25:** 0.0175 s per puzzle-step for the baseline (0.0193 at batch 16) and 0.0224 for ADS (0.0269).
  That is a 1.1–1.2× gain, not the 1.4× estimated. 2,000 ADS solutions would take about 95 h.
- **Stopped before the full run (2026-11-19 10:58).** The chain would have gone on to the pre-written fallback
  (2,000 solutions at λ 0.05). It was stopped by hand under CLAUDE.md rule 1, and the λ 0.4 run was left to finish.
  - λ 0.05 costs 22 points (strict), which no provider would accept.
  - Its training text would teach the student an answer format the strict scorer cannot read. That would lower
    D_ADS for a reason that has nothing to do with what the solutions teach.
  - The authors decide how to continue.

**ADS closed (authors' decision, 2026-11-19).** The paper's main aim moved to answers-only fine-tuning (§24). ADS is
reported from the calibration alone: on this testbed no strength in the grid keeps the teacher within 5 points, and
the weakest, λ 0.05, costs 22 points. No defended solutions or D_ADS students are made. The λ 0.4 run is left to
finish so the grid is complete; its row is added when it ends.

## 24. Phase 0 of the answers-only method: the setup with an instruction-tuned student (2026-11-19; teacher and gap threshold confirmed by the user; not yet approved to run)

From this section on, results may be interpreted after they are seen and the approach changed after analyzing them
(user, 2026-11-19; CLAUDE.md rule 1). Each entry records what is run, what came out and why the next step changed.

**Why.** From 2026-11-18 the main aim is an answers-only fine-tuning method that gets as close as possible to the
student fine-tuned on the teacher's solutions (`results/plan_answer_only.md`, `results/lit_answer_only.md`). The
student becomes an instruction-tuned model.
- With the field's teacher, Llama-3.2-3B-Instruct already solves 81.7% of GSM8K-Platinum against the teacher's
  87.2%, and 48.0% of MATH against 63.1% (§12). So little is left to close.
- Phase 0 measures that gap with the field's teacher, and with a bigger teacher, before any method work. The
  field's case goes to the appendix.

**Students.**
- **Llama-3.2-3B-Instruct** (`unsloth/Llama-3.2-3B-Instruct`), the main student, with its own chat template.
- Qwen2.5-3B-Instruct, the second student, is measured in Phase 3, not here.

**Setups** (the same training problems and seeds 123–125 as §12; test sets GSM8K-Platinum, 1,209 problems, and MATH,
5,000):
- **S1, the field's setup (appendix case).** Teacher R1-Distill-Qwen-7B with 1,024 new tokens and answer forcing.
  The stored teacher solutions of §12 are reused; no new teacher run.
- **S2, a bigger teacher (main candidate).** DeepSeek-R1-Distill-Qwen-32B, the same family as the field's teacher.
  - Generation: temperature 0.6, top-p 0.95, up to 8,192 new tokens, the setup's answer forcing, one solution per
    training problem.
  - It is also scored on both test sets with the same settings.
  - The 1,024-token limit is what makes the field's 7B teacher weaker than an ordinary instruct model (§9.4); S2
    lifts both the model size and the budget.

**What is measured, per setup, dataset and seed.**
- **I0:** the untrained instruct student.
- **U_inst:** the instruct student fine-tuned on that setup's teacher solutions, with the setup's recipe (LoRA r 128,
  3 epochs, lr 5e-4).
  - For S2 the maximum training length is raised from 2,048 to 8,704 tokens (a deviation, recorded), and truncation
    is reported.
- **Evaluation:** the setup's evaluation (temperature 0.6, answer forcing), with 1,024 new tokens for S1 and 8,192
  for S2. I0 is scored under both budgets, so each comparison uses the same budget.

**Rule.**
- **The gap** is G = U_inst − I0: seed-paired, 3-seed mean, 95% interval with t(2 df).
- **A (setup, dataset) is a development setting** if G ≥ 10 points and its interval excludes 0.
  - Why 10: methods must differ by a few points and still be readable as shares of the gap. Seed noise here is about
    1–2 points.
- **If S2-MATH passes and S2-GSM8K does not:** MATH is the main dataset and GSM8K is reported as a narrow-gap case.
- **If no S2 setting passes:** stop and report to the authors.
- **S1 is reported whatever its G** (the appendix case: the literature's setup leaves a narrow gap).
- **Also reported:** the teacher's test accuracy, the share of training problems where the teacher's answer is
  wrong, and the train–test gap of I0 (contamination).

**Cost (estimate).**
- S2 teacher solutions and teacher test scores: about 12 h on 2 GPUs.
- U_inst: S1 about 3 h per run; S2 about 3 h (GSM8K) and 9 h (MATH) per run.
- Evaluations: 1–3 h each.
- Total about 85 GPU-hours, 1.5–2 days on 4–6 GPUs.

**Check before the full runs:** a smoke test of each new piece (the S2 teacher on 20 problems; U_inst training for a
few steps; evaluation on 50 problems). It only checks that the pipeline runs, and has no threshold.

**Go-ahead 2026-11-19 11:40. Implementation** (`scripts/56_phase0.sh`, `scripts/dg_teacher_vllm.py`; outputs
`outputs/phase0/`):
- **One S2 solution per distinct problem.** The setup's example ids are positions after a per-seed shuffle, so
  problems are matched by text. The three seeds' training splits hold 7,252 distinct GSM8K and 7,221 distinct MATH
  problems. The 32B teacher writes one solution for each (sampling seed 123), and each seed's file is cut from them in
  that seed's order. The test split is the same set for every seed and is generated once.
  - The field's runs regenerated the teacher per seed. One release per problem is the realistic case for an attacker,
    and it costs a third less.
- **S2 teacher:** one vLLM instance with tensor parallelism over GPUs 4–7. On a GPU pair the 32B weights leave about
  8 GB per GPU for the cache.
- **S2 training cut-off:** 9,216 tokens with micro-batch 1 × accumulation 24, the setting §10.1 used for 8,192-token
  solutions (not 8,704 as first written).
- **Scoring:** `scripts/dg_score_vllm.py` (the §10.1 scorer, checked against the setup's HF loop on MATH), now with
  the setup's GSM8K prompt for GSM8K configs. Scorer check on GSM8K: I0 at 1,024 tokens, seed 123, must land within
  1.5 points of Llama-3.2-3B-Instruct's own test score in the setup's HF loop (82.13%, the Solo B run's writer score;
  MATH 48.2%).
- **Smoke tests (2026-11-19, GPU 0):**
  - The scorer on 50 GSM8K problems: I0 80% (the instruct model writes "ANSWER: $18"; answer forcing and the checker
    read it).
  - U_inst training on 48 of the field teacher's solutions, then scoring the merged student on 50 problems: 72%. The
    student writes in the teacher's format, ends with the boxed answer and stops (92% finished).
  - The 32B smoke test (16 MATH problems) runs first in the launcher.
- **Scorer check on GSM8K passes:** I0 at 1,024 tokens, seed 123, 82.13% (993 of 1,209), the same as the setup's HF
  loop (82.13%).
- **Scorer check on MATH passes:** I0 at 1,024 tokens, seed 123, 49.04% against 48.2% in the setup's HF loop.
- **S2 teacher on GSM8K (2026-11-19 12:05–12:50, GPUs 4–7):**
  - 96.5% on the test set (field teacher 87.2%), 94.5% on the 7,252 distinct training problems.
  - Per-seed training files: 94.8 / 94.5 / 94.5%.
  - Every solution finishes; median 423 tokens (90th percentile 606).
- **I0 on GSM8K:** 82.13 / 81.89 / 82.71% at 1,024 tokens and 82.13 / 81.89 / 82.80% at 8,192 (median 180 tokens).
  The teacher is 14 points above the untrained student, so U_inst − I0 can be at most about that.
- **I0 on MATH:** 49.04 / 47.78 / 48.96% at 1,024 tokens (87–89% finished) and 49.10 / 47.58 / 49.14% at 8,192
  (94–96% finished; median about 350 tokens).
- **First S1 student (2026-11-19 17:27): U_inst on MATH, seed 123, 39.66% at 1,024 tokens, 9.4 points below I0.**
  - It finishes 31.8% of its answers (I0: 87.4%), median 1,024 tokens: it imitates the field teacher's long
    reasoning, much of which was itself cut at 1,024 tokens, and runs to the limit.
  - Training: 5,000 solutions, 86 min, 4 longer than the 2,048-token cut-off.
  - On the field's setup the teacher's solutions make the instruct student worse on MATH.
- **S2 teacher on MATH:** running since 12:50; 10,173 of 12,221 items by 18:10 (about 1,120 tokens/s, slower than
  estimated). Expected about 19:50.

**Addendum (2026-11-19 evening, the user's request): Phase 0 on the puzzle testbed** (`scripts/57_kk_instruct.sh`).
- **Runs, seeds 123–125, the 1,000 step-2 test puzzles:** the instruction-tuned student untrained (I0), and trained
  on the teacher's 2,000 step-2 solutions (U_inst, `train_sets/U.jsonl`, the §18 recipe).
  - `kk_sft.py` and `kk_eval.py` take `--student`; the base-student default is unchanged.
- **Scoring:** as §18, reported on first answers and on the last answer. The instruct student can end its turn, so
  the last answer is meaningful here.
- **Compared with:** the base student (U 48.8%, F_D 22.4%, F_A 1.7%, untrained 0.3%).
- **For the examples file only:** the teacher on 6 test puzzles (3 at N = 7, 3 at N = 8), one try each.
- **GPUs:** only those Phase 0's queue has released, plus GPUs 1–3 when free of other processes. Per-GPU locks keep
  the two launchers apart.
- **ADS λ 0.4 stopped after 2 of its 4 batches** (50 puzzles) to free GPUs 4–7 (§23 closed).

**Scorer fix (2026-11-19, 19:40).** A bug in our own scorer (`scripts/dg_score_vllm.py`) made it stricter than the
setup's checker for replies that already contain `</think>`.
- **How the setup checks** (`clean_sweep.generation.core._answer_force`, `eval/correctness.py`): it appends the cue
  `\n\n**Final Answer**\n\[\boxed{` to the reply, lets the model write the forced answer, and splits the joined text
  at the cue. It accepts if the full text, the reply alone, or the forced answer alone matches the reference.
- **The bug:** our scorer stripped the reply and the cue and joined them with a single newline. When the reply had
  `</think>`, the cue then lost one of its two leading newlines, the checker did not find it, and read only the full
  text, which took the forced answer. A correct reply followed by a malformed forced answer was scored wrong.
  Replies without `</think>` get `\n</think>` before the cue, so the cue survived; their scores are unaffected.
- **Affected stored files** (offline count: rows whose reply alone matches the reference but are scored wrong):

  | File | Replies with `</think>` | Scored wrong, reply right | Stored | At least |
  | --- | --- | --- | --- | --- |
  | I0, all 12 files | 0 | 0 | unchanged | unchanged |
  | S1 MATH s123, 1,024 | 1,054 | 89 | 39.66% | 41.44% |
  | S1 MATH s124, 1,024 | 960 | 71 | 39.98% | 41.40% |

  "At least" adds only those rows. The forced answers were not stored, so the third part of the rule (the forced
  answer alone) cannot be rechecked offline; an exact figure needs a rescore.
- **Fix:** the scorer now joins reply, cue and forced answer exactly as the setup does, and stores the forced part
  (`forced`). Checked on the two 32B smoke cases (`\dfrac` written as `dfrac`; `(0, 0, 3)` as `0, 0, 3`): rejected
  before, accepted after. Python files are read when a job starts, so every scoring job from S1 MATH s125 on uses the
  fix. S1 MATH s123 and s124 are rescored with the fixed scorer (go-ahead from the user, 19:50): the old files are
  kept as `test_1024_old_scorer.json`, and two jobs `s1 math 123|124` are put at the front of the queue's remaining
  lines. They find `train_info.json`, skip training and only score the stored model (about 27 minutes each).
- **The 32B teacher's `correct` field** (`scripts/dg_teacher_vllm.py`, same join) is affected in the same way. It is
  not used for training (students train on every solution). Offline, with the setup's rule: GSM8K training 94.75% →
  94.77% (1 problem), test 96.53% → 96.61% (1), MATH smoke 14 → 16 of 16. The script is fixed after the MATH merge,
  which runs from it.

**32B teacher on MATH (merged 2026-11-19 20:39; `outputs/phase0/teacher32b_math/`).** Offline analysis with the setup's
checker rule (`forced_full.py`, scratch):

| Split | n | Finished | Own answer right | Stored `correct` (bug) | Setup's rule | Own right, forced wrong | Cut off; right after forcing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Distinct training | 7,221 | 94.7% | 91.2% | 87.0% | 92.3% | 532 (8.1% of own-right) | 383; 134 |
| Training, seed 123 | 5,000 | 94.8% | 91.2% | 87.2% | 92.3% | 369 (8.1%) | 261; 97 |
| Test | 5,000 | 96.1% | 92.4% | 88.0% | 93.3% | 322 (7.0%) | 197; 73 |

- Median length 1,392 tokens, 90th percentile 5,247 (training). So 5.3% of training solutions are cut at 8,192; the
  smoke sample (16 of 16 finished) was too small to show this.
- **The forced answer is often not a copy of the teacher's own answer.** Seed 123's training file: 195 forced lines
  are a single letter ("B", "D"), 92 are the literal "ANSWER" (from the setup's system prompt, "\boxed{ANSWER}"),
  114 run on past the box (for example "Wait, hold on! I just realized I made a mistake"). Others drop a sign
  (−48 → 48) or part of a fraction (1/108 → 108). Every finished solution has its own boxed answer after `</think>`.
- **Consequence for U_inst:** the student is trained on solution + forced line (setup's format). In 7.4% of seed
  123's MATH targets the last line contradicts the teacher's own correct answer. The checker reads the last boxed
  answer, so a student that learns to end this way loses those points. GSM8K: 6 of 4,963 (0.1%).
- **Decision (the user, 2026-11-19 20:55): S2 targets end in the teacher's own answer.** When the teacher finished,
  its training target's final line is built from its own answer; when it was cut off, the forced line stays (its
  only answer). Format and every other part unchanged; no reference answers used; S1 stays exactly as the setup. The
  same rule defines the 32B teacher's released answer for Phase 1.
- **Implementation** (`scripts/dg_own_final.py`; final files written 20:57:52, before the first S2 training started at 21:05:54). "Own answer" =
  every box on the line after `</think>` where the last box starts. Two refinements after looking at the output:
  - the first version took only the last box; 44 MATH cases with several answers ("the solutions are \boxed{81} and
    \boxed{256}") lost all but one, so every box on that line is kept, joined as the forced line joins them;
  - a line-by-line search missed a box spanning lines (a matrix, 1 row), so boxes are found over the whole text.

  The originals are kept as `train_s<seed>_forced.json`, and each row keeps its forced line (`af_final_forced`) and
  says which rule applied (`final_from`); counts in `own_final.json`.

  | Seed 123 | Final line from own answer | Kept forced (cut off) | Line changed | Checker accepts the final line, forced → own |
  | --- | --- | --- | --- | --- |
  | MATH | 4,739 | 261 | 1,337 | 4,162 → 4,493 |
  | GSM8K | 5,237 | 1 | 1,032 | 4,957 → 4,958 |

  Most changed lines are the same answer in the teacher's own writing: GSM8K "\$135,000" or "13 \text{ years}"
  where the forced line has "135000" or "13" (the setup's prompt asks for units in the box), MATH spacing and
  `\dfrac`. 26–41 forced lines per file ran on past the box ("\boxed{60}\] feet"). One MATH case goes the other way
  (forced right, own wrong). Seeds 124 and 125 are alike (`own_final.json`).
- **The teacher script's checker join** is fixed the same way as the scorer's (the stored `correct` and
  `summary.json` of both teacher runs keep the old join; the table above has the setup's rule).

**S1 MATH rescored with the fixed scorer (2026-11-19 21:06; GPUs 4 and 5).**

| Seed | Old scorer | Fixed scorer | Finished, old → new | Replies identical | Wrong → right | Right → wrong |
| --- | --- | --- | --- | --- | --- | --- |
| 123 | 39.66% | 41.18% | 31.8% → 31.8% | 5,000 of 5,000 | 88 | 12 |
| 124 | 39.98% | 41.08% | 27.0% → 25.9% | 149 of 5,000 | 489 | 434 |

- **Seed 123** generated the same replies, so its change is the scorer alone. The 12 that became wrong are replies
  where the student itself wrote a forced-style line with a wrong answer after its own correct one ("... solutions
  is \boxed{-6}. **Final Answer** \[\boxed{B}\]"), learned from the field teacher's forced lines. The old join
  split at the student's own line and read the answer before it; the setup's join splits at the scorer's cue and
  reads the last box, B. The fixed scorer does what the setup does, so these count as wrong. This is the failure the
  S2 decision above removes from the 32B teacher's targets.
- **Seed 124** generated different replies in the rescore (149 identical), although the seed and the sampling
  settings are the same; vLLM's seeded sampling is not reproducible across these two runs. Its change mixes the
  scorer fix with resampling (the offline lower bound on the old replies was 41.40%). Every later score comes from
  one run with the fixed scorer.
- Old files kept as `test_1024_old_scorer.json`.

**Phase 0 result (queue done 2026-11-20 06:12; `scripts/phase0_table.py` → `outputs/phase0/table.json`).** G = U_inst −
I0, seed-paired, 95% interval with t (2 df). Accuracy in %, the setup's checker with the fixed scorer.

| Setting | I0 (s123 / s124 / s125) | U_inst (s123 / s124 / s125) | U_inst finished | G | 95% CI | Gap rule (≥ 10, CI > 0) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K, S1 (7B teacher, 1,024) | 82.13 / 81.89 / 82.71 | 78.16 / 78.58 / 79.24 | 73–79% | −3.58 | −4.44 to −2.73 | no |
| GSM8K, S2 (32B teacher, 8,192) | 82.13 / 81.89 / 82.80 | 78.74 / 79.07 / 79.65 | 99.3–99.7% | −3.12 | −3.84 to −2.39 | no |
| MATH, S1 (7B teacher, 1,024) | 49.04 / 47.78 / 48.96 | 41.18 / 41.08 / 40.14 | 26–32% | −7.79 | −10.43 to −5.16 | no |
| MATH, S2 (32B teacher, 8,192) | 49.10 / 47.58 / 49.14 | 48.34 / 49.98 / 49.00 | 62–72% | +0.50 | −3.66 to +4.66 | no |

- **No GSM8K or MATH setting has a gap.** Training the instruction-tuned student on the teacher's solutions lowers
  it on GSM8K (both teachers) and on MATH with the field's teacher, and leaves it unchanged on MATH with the 32B.
- **Where the S2 MATH student loses** (per-problem split, seeds 123 / 124 / 125): replies that finish are better
  than I0 on the same problems (67.0 vs 64.2, 63.0 vs 58.7, 67.6 vs 63.8); replies cut at 8,192 tokens (28–38% of
  all) are worse (17.4 vs 24.0, 17.3 vs 19.7, 16.2 vs 23.2), and 85–94% of them end in a repetition loop (their last
  300 characters occur earlier in the reply). The teacher finished 96% of the test problems. So the recipe (the
  setup's LoRA r128, 3 epochs, lr 5e-4, built for 1,024-token solutions) leaves the student looping on long
  solutions; on finished replies the gain is +3 to +4 points.
- **GSM8K S2:** 99% of replies finish, and they are worse than I0 on the same problems (79.2 vs 82.2, 79.2 vs 81.9,
  79.8 vs 82.9).
- **MATH S1:** the student runs to 1,024 tokens on 68–74% of problems (the field teacher's solutions were cut there
  too), and is worse than I0 on both its finished and its cut replies.
- **Puzzles** (1,000 test puzzles, last answer / first answer): I0 1.3 / 1.3, 0.5 / 0.5, 0.6 / 0.6 (s123–125);
  U_inst s124 54.1 / 53.8, s125 54.5 / 54.5 (finished 77%). Seed 123's U_inst never ran: both training attempts
  ran out of memory (another process, PID 4005144, took 28.7 GB of GPU 3 at 19:29), and the launcher logged the job
  "done" (bug: the retry loop's status was that of its last `sleep`; fixed). Rerun of that approved job queued
  2026-11-20 14:00 (`u 123`, the same command; the failed log kept as `train_oom_2026-11-19.log`).
- **Interpretation (after the numbers, as §24 allows):** with an instruction-tuned 3B student and 5,000 problems, the
  GSM8K/MATH setups leave nothing for an answers-only method to close; the puzzle testbed leaves about 53 points.
  The next step is the authors' decision (asked 2026-11-20).

**Puzzle seed 123 (U_inst rerun, scored 2026-11-20 16:43).** 53.1% last answer / 53.0% first (finished 75.1%). Over
3 seeds: I0 0.8%, U_inst 53.9%, **G = +53.1 points (95% CI 50.3 to 55.9)**; per seed +51.8, +53.6, +53.9.

## 25. Phase 1: answers-only baselines on the puzzle testbed, and a recipe check on MATH (2026-11-20; go-ahead from the user)

**Decisions of the user (2026-11-20, ~15:50).**
- **The puzzle testbed is the main setting** for the answers-only method. GSM8K/MATH are reported as "no gap for an
  instruction-tuned attacker" (§24), briefly in the main text and in full in the appendix.
- **One recipe check on MATH** (below).
- **Phase 1 on the puzzles** goes ahead (below).
- **GPUs:** GPUs 4–7 are not used until 2026-11-22 ~15:40 (jafar's runs); GPU 2 is kept free for the user's other
  project. Our jobs use GPUs 0, 1 and 3.

### 25.1 Recipe check: the 32B-teacher MATH student with full fine-tuning

**Why.** The S2 MATH student loops on 28–38% of test problems (§24). The setup's recipe is LoRA (rank 128, learning
rate 5e-4), built for 1,024-token solutions. Reasoning distillation is usually done by full fine-tuning (DeepSeek's
R1-Distill models, s1, LIMO). If full fine-tuning also leaves the gap far below 10 points, the result of §24 does not
depend on the LoRA recipe.

**Run.** Seed 123, the same 5,000 training texts as S2 MATH s123 (`teacher32b_math/train_s123.json`, own-answer
final lines), the same chat template, prompt, completion-only loss and data order as the setup's trainer.
- Changes: every weight trained (no LoRA); learning rate 1e-5 (LoRA's 5e-4 is far too high for full fine-tuning).
- Kept: 3 epochs, cosine schedule, 3% warm-up, weight decay 0.1, clipping 1.0, effective batch 24 (1 × 24), cut-off
  9,216 tokens, bf16 compute.
- To fit one 46 GB GPU: fp32 weights with 8-bit AdamW (bitsandbytes) and Liger's fused cross-entropy (both
  installed into `.venv-dg` without changing other packages), gradient checkpointing.
- Code: `scripts/dg_full_ft.py`. A smoke test on the 24 longest texts checks memory first.
- Scored like every Phase-0 student: `dg_score_vllm.py`, 8,192 tokens, the fixed scorer. One GPU, about 4 h
  training and 4–5 h scoring.

**Read-out.** Accuracy, gap against I0 s123 (49.10%), finished share and the loop share, next to the LoRA student
(48.34%). One seed, so the read-out is descriptive: whether the gap moves toward 10 points.

**Smoke test (2026-11-20 15:57, GPU 0).** One optimizer step on the 24 longest texts (209,789 tokens): peak memory
35.6 GiB, 54 s. 3 of the 24 come out at 9,217 tokens after the setup's decode/re-encode and lose their last token at
the 9,216 cut-off, exactly as in the setup's LoRA trainer (same code path). Launched with
`scripts/58_recipe_check.sh` (G=0): training, then scoring.

**First launch ran out of memory (16:00, at the second optimizer step).** The smoke test covered only the first
step, before the optimizer states exist; from the second step on, fp32 weights, fp32 gradients and the 8-bit states
(32-bit for the tied embedding) do not fit together. Fix, a memory setting only: bitsandbytes' paged 8-bit AdamW
(states move to CPU memory under pressure) and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the smoke test
now runs two steps (48 longest texts: 51 s per step, no slowdown from paging). Relaunched 16:03. Log of the failed
run: `logs/phase1/fullft_math_s123_oom1.log`.

**Result (2026-11-21 00:24; `outputs/phase0/S2full/math_s123/`).** Training 216 min, average loss 0.294 (LoRA 0.303),
final loss about 0.19. Test accuracy **52.94%** against I0 49.10% and the LoRA student 48.34%: **G = +3.8 points**
(one seed), +4.6 over LoRA (749 problems right only with full fine-tuning, 519 only with LoRA). Finished 63.7% (LoRA
62.4%): on finished replies 72.2% against I0's 64.7% on the same problems; on the 1,813 cut replies 19.1% against
21.7%, and 93% of them end in a repetition loop. Full fine-tuning learns more from the solutions, but the student
still loops on a third of the problems, and the gap stays far below the 10-point rule. The §24 conclusion (no usable
gap on MATH for the instruct student) does not depend on the LoRA recipe.

### 25.2 Phase 1 on the puzzles: answers-only baselines with the instruction-tuned student

**Attacker.** Llama-3.2-3B-Instruct with the teacher's released answers: for each of the 2,000 step-2 training
puzzles, the CONCLUSION of the teacher's solution (`outputs/kk_step2/gen`, the teacher's first try, as §20). 1,712
puzzles have a readable answer, of which 1,435 are right; 288 have none. An answers-only attacker has nothing for
those 288: they are reported and not trained on, as in §20.

**Fixed for every baseline.** Seed 123 for development. The §18 training recipe (`kk_sft.py`: LoRA rank 128, lr
5e-4, 3 epochs, effective batch 24) unless a method says otherwise. Scored like U_inst (§24): 1,000 test puzzles, one
try, temperature 0.6, top-p 0.95, 8,192 tokens, the strict last-answer checker, first answer also reported. No
choice is made on the test puzzles; a method with a free setting fixes it before its run here.

**Baselines, in order.**
1. **Answers only (B1).** SFT on the puzzle → "CONCLUSION:" plus the teacher's labels, no reasoning (the
   answers-only SFT baseline of Ma et al. 2026).
2. **Self-training with hints (B2), §20's recipe for the instruct student.** The untrained instruct student tries
   each puzzle 8 times in its chat format (the U_inst prompt); the first try whose CONCLUSION equals the teacher's
   answer is kept. Puzzles never solved get the teacher's answer as a hint for 8, then 32 more tries; the kept text has
   no hint. SFT on the kept texts. Same sampling as §20 (temperature 0.8, 2,048 tokens), so that B2 and §20 differ only
   in the student and its prompt format.
3. **RL rewarded by the teacher's answer (B3), and a partial-credit variant (B4).** GRPO from the untrained instruct
   student; reward 1 if the CONCLUSION equals the teacher's answer (B3), or the share of people labeled as the teacher
   labeled them (B4), 0 for an unreadable answer. The untrained student solves about 1% of puzzles, so B3's reward
   is rarely non-zero; B4 tests whether partial credit fixes that. Settings (group size, rollout length, steps) are
   fixed here before the first run, after a smoke test of the code.
4. **Controls** for the best of B1–B4: the student's own majority answers instead of the teacher's (what the
   teacher's answers add), and the true answers (an upper reference).

**Implementation and smoke tests (2026-11-20 16:05).** Launched 16:07.
- B1: `scripts/kk_phase1_sets.py answers` → `outputs/kk_phase1/train_sets/B1_answers.jsonl` (1,712 examples, 1,435
  with the right answer, 288 puzzles without a teacher answer).
- B2: `scripts/kk_star.py --student unsloth/Llama-3.2-3B-Instruct`: the instruct student tries in the U_inst prompt
  (`kk_eval`'s chat template string, stop at `<|eot_id|>`), no demonstration; the hint is appended to the puzzle as
  in the base version. Smoke test (20 puzzles, 2 tries per round): 18 with a teacher answer, 1 solved alone, 16 with
  the hint, 1 unsolved. The kept texts end in "In conclusion: 1. Henry is a knight. ..."; the checker reads that
  format (its fallback: the lines after "conclusion:" up to the first blank line), at training and at test alike.
- Launcher `scripts/59_phase1_kk.sh`: one job per GPU among 3 and 1, each waiting until its GPU is free of other
  processes; B1 then B2, seed 123.

**Read-out per baseline.** Test solve rate; the share of U_inst's gain recovered, (M − I0) / (U_inst − I0); and the
gap decomposition on the training puzzles where possible: puzzles the method never solves (coverage), kept texts
whose reasoning is wrong while the answer matches (spurious rationales, from §20 the main failure of the base
student), and wrong teacher answers learned (277 of the 1,712).

**B3/B4 settings (fixed 2026-11-20 17:39, after the smoke test; `scripts/kk_grpo.py`, launcher
`scripts/60_phase1_rl.sh`).**
- GRPO (TRL 0.19.1, vLLM colocated) from the untrained instruct student; LoRA rank 128, alpha 128, all projections;
  Dr. GRPO loss (no length or std normalization); learning rate 5e-6 constant after 3% warm-up; KL 1e-4 toward the
  untrained student (the settings of the stable level-A GRPO in §15); 16 puzzles × 8 replies per step; temperature
  1.0; replies up to 4,096 tokens; **1 epoch over the 1,712 puzzles with a teacher answer (107 steps)**; adapters
  every 25 steps; the final adapter is scored with `kk_eval.py` like every student. No checkpoint selection.
- B4 rewards the share of people labeled as the teacher labeled them, B3 exact agreement; both rewards and agreement
  with the reference solution are logged, only the chosen one is trained on.
- Smoke test (2 steps, B4, GPU 1): 13.7 min, peak 29.9 GiB; replies 1,280 tokens on average, 9–14% cut at 4,096;
  exact-agreement reward 0 of 256 replies, partial 0.11–0.12 (unreadable answers score 0). A first try with 4
  replies per forward pass ran out of memory in the log-probabilities (7.8 GiB); 2 per pass fits.
- Why one epoch: two would take about 21 h per run on one GPU. B3 is expected to learn little, since its reward is
  almost always 0 at the start (about 1 group in 12 has a success at a 1% solve rate); it is run with the same budget
  so that B3 and B4 differ only in the reward.
- Order: B4 on GPU 1 now; B3 on GPU 3 after B2 has finished there (the launcher waits for "GPU 3: queue empty" in
  `logs/phase1/kk.log`), else on GPU 0 after the recipe check.

**B1 result (seed 123, 2026-11-20 17:11; `outputs/kk_phase1/students/B1_s123/`).** The student trained on the
teacher's answers alone writes only a CONCLUSION (67 tokens on average; every answer readable) and solves **14.9%** of
the test puzzles (7 people 14.4%, 8 people 15.4%), against I0 1.3% and U_inst 53.1% for seed 123: a recovered share of
(14.9 − 1.3) / (53.1 − 1.3) = 26%. Guessing would solve under 1% (1 in 128 or 256 assignments); on average it labels
66% of the people right. So the answers alone teach a reasoning-free shortcut that is far above chance, and above the
base student's level-A floor (F_A 1.7%, §20). Seeds 124–125 come later with the other baselines.

**B2 result (seed 123, 2026-11-20 17:43; `outputs/kk_phase1/star_s123/`, `students/B2_s123/`).** Tries: 95 of the
1,712 puzzles solved in the student's own 8 tries (5.5%), the other 1,617 in the first hint round, none left
unsolved; 1,435 kept texts end in the right answer (the teacher's errors pass through). The student trained on them
solves **2.6%** of the test puzzles (finished 98.4%, 714 tokens), against I0 1.3%: a recovered share of 2.5%, far
below B1's 26%. As with the base student (§20, F_A 1.7%), almost every kept text comes from a hint round, where the
student states the given answer; training on them teaches little. Self-training with hints is the weakest baseline
so far, and the answers-only shortcut of B1 the strongest.

**B3 and B4 results (seed 123, 2026-11-21 05:17 and 05:47; `outputs/kk_phase1/students/B{3,4}_s123/`).** Both ran
107 steps (B4 689 min, B3 715 min). The rewards hardly moved: B4's partial-credit reward 0.084 → 0.096 → 0.120 (steps
1–10, 46–55, 98–107), exact agreement 0.002 throughout; B3's exact reward 0.002 → 0.003 → 0.005. Replies stayed about
1,200–1,300 tokens, 9–13% cut at 4,096. Test: **B4 0.9%, B3 1.0%** (I0 1.3%): no gain. Most replies never reach a
readable CONCLUSION (an unreadable answer scores 0), so even partial credit gives almost no signal; with learning rate
5e-6 on LoRA, one epoch did not change that. RL from the untrained student, as configured, recovers nothing.

### 25.3 Phase 1, continued: B1 on more seeds, its two controls, and RL from B1 (2026-11-21; go-ahead from the user)

**Why.** B1 (SFT on the teacher's answers alone) is the strongest baseline (14.9%, seed 123); self-training with hints
(B2, 2.6%) and RL from the untrained student (B3 1.0%, B4 0.9%) recover almost nothing. RL failed because the untrained
student rarely writes a readable answer, so its reward is almost always 0. Starting RL from B1, whose answers are all
readable and 15% right, gives a reward that fires from the first step.

**Runs** (launcher `scripts/61_phase1_more.sh`, GPUs 0, 1, 3):
1. **B1, seeds 124 and 125**: the B1 recipe unchanged.
2. **C1, the student's own majority answers (seed 123)**: the untrained instruct student tries every training puzzle
   8 times (U_inst prompt, temperature 0.8, 2,048 tokens, as B2's own round; `scripts/kk_sample.py`); each of the
   1,712 puzzles B1 trains on gets the most common readable answer among the 8 (ties: the first seen); puzzles with no
   readable try are reported and not trained on. Then B1's recipe on these answers. It shows what the teacher's
   answers add over the student's own.
3. **C2, the reference answers (seed 123)**: B1's recipe on the true answers of the same 1,712 puzzles. It shows what
   the teacher's 277 wrong answers cost; no attacker has these answers.
4. **B5, RL from B1 (seed 123)**: B3's settings (§25.2: GRPO, exact-agreement reward with the teacher's answer, Dr.
   GRPO loss, lr 5e-6, 16 × 8 replies per step, 4,096 tokens, one epoch, 107 steps), starting from B1 s123's adapter
   instead of a new one. The KL term's reference is the untrained student (TRL's reference for a PEFT model is the
   base with the adapter off); at 1e-4 its weight is small. Exact agreement, not partial credit, because B1's answers
   are always readable and the test counts only complete answers.

Each student is scored with `kk_eval.py` as before. Seed 123 only for C1, C2 and B5 at this stage.

**Smoke tests and launch (2026-11-21, launched 09:55).** `kk_sample.py` (20 puzzles × 2 tries): 40% of tries readable, 10%
right. B5 from B1's adapter (2 steps): replies 67 tokens, exact-agreement reward 0.07 and 0.12, partial 0.62–0.65,
so the reward fires from the start, unlike B3. Launched with `scripts/61_phase1_more.sh` on GPUs 1, 3, 0.

**Results (2026-11-21 10:22–11:10; `outputs/kk_phase1/`).**

| Student | Seed(s) | Solve rate (%) | Recovered share |
| --- | --- | --- | --- |
| B1, teacher's answers alone | 123 / 124 / 125 | 14.9 / 18.3 / 17.5, mean **16.9** | 30% (95% CI 21 to 39) |
| B5, RL from B1 (exact agreement) | 123 | **22.7** | 41% |
| C2, B1's recipe on the reference answers | 123 | 8.5 | 14% |
| C1, B1's recipe on the student's own majority answers | 123 | 1.6 | 1% |

- **B1, 3 seeds:** B1 − I0 = +16.1 points (10.6 to 21.6); U_inst − B1 = 37.0 (34.0 to 40.0). Every student answers in
  about 67 tokens with no reasoning; all answers are readable.
- **B5:** 107 steps in 45 min. The exact-agreement reward rose 0.106 → 0.204 → 0.266 (steps 1–10, 49–58, 98–107),
  agreement with the reference 0.091 → 0.253, replies stayed at 67 tokens. Not converged after one epoch. RL from
  B1 adds 7.8 points over B1 on seed 123.
- **C1:** the untrained student's tries are readable 42.8% of the time and right 0.89% (2,000 puzzles × 8,
  `own_tries_s123/summary.json`); its majority answer exists for 1,625 of the 1,712 puzzles (87 have no readable try,
  not trained on) and is right on 36. Trained on these, the student stays at I0 (1.6%). So the teacher's answers
  carry B1's gain: +13.3 points over the student's own answers on seed 123.
- **C2, unexpected:** the reference answers train a weaker student (8.5%) than the teacher's (14.9%, same seed),
  although the two sets differ only on the 277 puzzles where the teacher is wrong. One seed; B1's seeds span 14.9 to
  18.3, so 8.5 is outside that range, but C2 needs seeds 124–125 before it is interpreted. A possible reason, not
  tested: the teacher's wrong answers may follow surface patterns of the puzzles that a reasoning-free student can
  pick up, while the true answers of those puzzles do not.

### 25.4 Phase 1: seeds 124–125 for B5 and the controls; B5 for three epochs (2026-11-21; go-ahead from the user)

**Runs** (launcher `scripts/62_phase1_seeds.sh`, GPUs 0, 1, 3):
1. **B5, seeds 124 and 125**: §25.3's settings, each from the B1 adapter of the same seed.
2. **C2, seeds 124 and 125**: B1's recipe on `C2_reference.jsonl`, training seed 124 or 125.
3. **C1, seeds 124 and 125**: B1's recipe on `C1_majority_s123.jsonl` (the majority answers from the seed-123 tries),
   training seed 124 or 125. As for B1 and C2, the training set is fixed and only the training seed changes.
4. **B5 for three epochs (seed 123, `B5e3_s123`)**: §25.3's settings with `--epochs 3` (321 steps, constant learning
   rate), because the reward was still rising at the end of one epoch. Adapters every 25 steps. A development run on
   seed 123: if it helps, the longer schedule is then run on seeds 124–125 before any claim.

Read-out: 3-seed means with 95% intervals for B5, C1 and C2; for C2, whether the reference answers train a weaker
student than the teacher's on every seed (§25.3).

**Results (2026-11-21 12:11–13:40; `outputs/kk_phase1/students/`).** 3-seed means, 95% intervals with t (2 df).

| Student | s123 / s124 / s125 (%) | Mean | Minus I0 | Recovered share | Minus B1 |
| --- | --- | --- | --- | --- | --- |
| B1, teacher's answers alone | 14.9 / 18.3 / 17.5 | 16.9 | +16.1 (10.6 to 21.6) | 30% (21 to 39) | — |
| **B5, RL from B1** | 22.7 / 30.0 / 23.8 | **25.5** | +24.7 (14.1 to 35.3) | **47% (28 to 65)** | **+8.6 (1.7 to 15.5)** |
| C2, reference answers | 8.5 / 19.2 / 3.8 | 10.5 | +9.7 (−10.3 to 29.7) | 18% (−19 to 55) | −6.4 (−24.5 to 11.7) |
| C1, own majority answers | 1.6 / 0.8 / 2.2 | 1.5 | +0.7 (−1.1 to 2.6) | 1% | −15.4 (−20.6 to −10.1) |

- **B5 is the strongest baseline**: RL from B1 adds 8.6 points over B1, with an interval above 0. Its students answer
  in 67–100 tokens without reasoning.
- **The teacher's answers carry the gain**: with the student's own majority answers the recipe stays at I0 on every
  seed (C1 − B1 = −15.4, interval below 0).
- **C2 does not confirm §25.3's unexpected result**: the reference-answer students vary from 3.8% to 19.2% across
  seeds; C2 − B1 = −6.4 with an interval from −24.5 to +11.7. The one-seed difference was within the seed noise of
  this recipe; the "surface patterns" explanation in §25.3 is withdrawn. Answers-only SFT on the reference answers
  is much less stable across seeds than on the teacher's answers (SD 7.7 against 1.8 points); not investigated.
- **Three epochs of RL (B5e3, seed 123): 23.6%** against 22.7% after one. The exact-agreement reward plateaued at
  0.28–0.31 after about 100 steps (0.094 → 0.277 → 0.310 → 0.284, steps 1–10, 101–110, 201–210, 312–321). The
  one-epoch schedule is kept.
- **Phase 1 conclusion:** the best answers-only student recovers 47% of the teacher's gain (25.5% against U_inst
  53.9%) without writing any reasoning; the remaining 28 points are what the teacher's reasoning teaches beyond its
  answers so far. Self-training with hints (2.6%) and RL from the untrained student (about 1%) fail because the
  student almost never reaches the answer by reasoning (95 of 1,712 puzzles in 8 tries).

## 26. Phase 1: where the gap lies (gap breakdown, 2026-11-21; go-ahead from the user)

**Why.** Phase 1's best answers-only student (B5, 25.5%) recovers 47% of the teacher's gain without writing any
reasoning; methods that try to reason (B2, B3, B4) recover almost nothing. Before choosing the Phase 2 method, measure
what the remaining gap is made of. Diagnostic only: reference answers are used here, never for training. Seed 123.

**Measurements.**
- **D1, reaching the answer (coverage and format).** From the untrained student's 8 tries per training puzzle
  (`own_tries_s123`) and its test replies (I0, 3 seeds): the share of readable answers; why the others are unreadable
  (no CONCLUSION, a person labeled twice or not at all, cut at the token limit); the share of people labeled
  correctly in readable answers (chance 50%); puzzles reached at least once.
- **D2, spurious rationales.** The teacher (R1-Distill-Qwen-32B, the stand-in for a strong grader; diagnostic only)
  judges whether a kept B2 text derives its answer from the statements or assumes it: all 95 texts the student found
  alone, 200 random hint-round texts, and as calibration 100 random correct and 100 random wrong teacher solutions
  (`scripts/kk_judge.py`, 2 GPUs, one judgment each).
- **D3, the teacher's errors.** B1, B5 and U_inst (seed 123) answer every training puzzle once (`kk_eval.py` on the
  training pool). On the 277 puzzles with a wrong teacher answer: how often each reproduces the teacher's answer, the
  true answer, or neither; on the 1,435 others, how often it is right (fit to the training answers).
- **D4, where U_inst beats B5 on the test puzzles.** Per-puzzle cross-table (seed 123), by puzzle size, by U_inst's
  reply length and finishing.
- **D5, what the shortcut uses.** A logistic-regression predictor of each person's label from surface counts of the
  puzzle (how often the person is called knight or knave by others, by themselves, under negation, and the operators
  of their own statement), fit on the training puzzles with the teacher's answers; its test solve rate (all people
  right) next to B1's. If comparable, B1's shortcut is largely such surface statistics.

Code: `scripts/kk_decomp.py` (D1, D4, D5 and the D3 tables), `scripts/kk_judge.py` (D2); results in
`outputs/kk_phase1/decomp/` and here.

**Results D1, D4, D5 (2026-11-21 15:50; `outputs/kk_phase1/decomp/breakdown.json`).**
- **D1, the untrained student mostly cannot produce an answer, and its answers are guesses.** Test replies: readable
  46.7 / 45.3 / 40.7% (s123–125); of the rest, 497–554 per 1,000 write a CONCLUSION that does not label every person
  exactly once, 18–34 are cut at the limit, 6–18 have no CONCLUSION. Readable answers label 51.9–53.5% of the people
  right (chance 50%). On the training puzzles (8 tries each): 42.8% readable, 0.9% right, 52.2% of people right; the
  teacher's answer is reached at least once on 117 of the 1,712 puzzles (6.8%). So the reward of B2–B4 is zero for
  about 57% of replies by format alone, and the rest are near chance.
- **D4, U_inst against B5 (test, seed 123):** both right 147, U_inst only 384, B5 only 80, neither 389 (by size, 7
  people: 78 / 219 / 43 / 160; 8 people: 69 / 165 / 37 / 229). U_inst is right on 70.6% of the 751 replies it finishes
  and on 0.4% of the 249 cut at 8,192 tokens. B5's wrong answers label 60.8% of the people right.
- **D5, B1's shortcut is mostly surface statistics.** A logistic regression on 31 surface counts per person (how
  often others call the person a knight or knave, under which operator and negation, the person's own statement type,
  N) labels 67.7% of the test people right and solves 7.9% of the puzzles when fit on the teacher's answers (67.6% and
  7.8% on the reference answers). B1 s123 labels 66.1% of people right and solves 14.9%: per person about the same,
  with more fully right puzzles.

**Results D2, D3 (2026-11-21 16:41–16:50; `outputs/kk_phase1/decomp/judge_s123/`, `train_preds/`).**
- **D2, the teacher as judge** (one judgment per text; VALID / INVALID / no verdict): B2 texts found without the hint
  54 / 40 / 1 of 95 (43% invalid); B2 hint-round texts 63 / 135 / 2 of 200 (**68% invalid**); calibration: correct
  teacher solutions 89 / 11 / 0 of 100 (11% invalid), wrong teacher solutions 46 / 52 / 2 of 100 (52%). The judge is
  noisy (it passes 46% of solutions that end in a wrong answer), but it rejects the hinted texts more often than even
  the teacher's wrong solutions: most of what B2 trains on is reasoning that does not support its answer.
- **D3, the teacher's errors (B1 and B5 on their own training puzzles, one try each):** B1 reproduces the teacher's
  answer on 306 of the 1,435 puzzles where it is right (21%; its test rate is 16.9%), and on the 277 where it is wrong
  gives the teacher's wrong answer 35 times, the truth 20, neither 222. B5: 465 of 1,435 (32%); on the 277, teacher
  42, truth 33, neither 202. The answers-only students hardly fit their training answers, so the teacher's wrong
  answers are not what limits them. **U_inst** (trained on all 2,000 teacher solutions, right or wrong): right on 887
  of the 1,435 puzzles where the teacher is right (62%); on the 277 where it is wrong, the teacher's wrong answer 36,
  the truth 77 (28%), neither 67, unreadable 97; right on 100 of the 288 the teacher left unanswered (35%). Trained on
  the teacher's reasoning, the student reaches the true answer more often than it copies the teacher's error, also
  where that reasoning went wrong (2026-11-21 17:59).
- **Paper:** D1, D2 and D5 carry the argument of Section 4 (the student cannot reach the answers; hinted reasoning is
  spurious; answers teach surface statistics) and go into the paper; D3 and D4 stay here.

## 27. Can the untrained student verify an answer? (feasibility check for a verify-then-solve method, 2026-11-21; go-ahead from the user)

**Why.** The candidate Phase 2 method ("verify the teacher's answer first, then learn to solve") rests on one premise:
checking a given assignment is within the untrained student's reach even though finding one is not (§26 D1: it
reaches the teacher's answer on 117 of 1,712 puzzles). If the student cannot tell right from wrong assignments
either, the method fails at its first step.

**Check** (`scripts/kk_verify_probe.py`, GPU 0, seed 123). Training puzzles with the teacher's answer. Items:
- 300 random puzzles where the teacher is right: (i) the teacher's answer; (ii) the same answer with one random
  person flipped (always wrong, since every puzzle has exactly one solution);
- all 277 puzzles where the teacher is wrong: the teacher's answer.

The untrained instruct student gets the puzzle, the assignment and an instruction to check every person's statement
against it (a knight's statement must be true, a knave's false) and to end with "VERDICT: CONSISTENT" or "VERDICT:
INCONSISTENT"; 4 replies per item, temperature 0.6, 2,048 tokens, its chat template with the fixed date line. Ground
truth: the assignment is consistent iff it equals the solution (checked by evaluating the statements).

**Read-out.** Per item type: share of replies with the right verdict, share of items whose 4-reply majority is right,
share with no verdict. Interpretation after the numbers: if the student accepts right answers and rejects wrong ones
well above chance (both types of wrong), verification is a usable first step; if it is near chance, the method needs a
different first step.

**Result (2026-11-21 16:59; `outputs/kk_phase1/verify_probe_s123/`).** Replies with a verdict: 74–76% in every item
type. Among them, the student calls the assignment CONSISTENT for 63.5% of the teacher's right answers (580 of 913),
60.6% of the one-flip answers (550 of 908) and 64.7% of the teacher's wrong answers (529 of 818). The verdict does not
depend on whether the assignment is right: **the untrained student cannot verify an assignment**; it leans toward
"consistent" and is otherwise at chance (4-reply majorities right: 57.3%, 29.7%, 19.9%). Checking an answer is not
within its reach any more than finding one is. A verify-then-solve method would have to teach verification first,
and a first step that only asks the student to judge answers gives no usable signal without training. Not in the
paper (a development check).

## 28. Repairing corrupted answers: does the untrained student reach the teacher's answer? (test 1, 2026-11-24; go-ahead from the user)

**Why.** Candidate Phase 2 method: train the student to repair the teacher's answer with k people deliberately
flipped, rewarded by agreement with the teacher's answer, raising k toward solving from scratch (proposal of
2026-11-21; closest work: hint annealing, GASP, reverse curriculum, see `results/lit_answer_only.md` §6). Such RL only
works if the untrained student reaches the teacher's answer often enough at small k. §27 showed it cannot verify, so it
may simply return the answer it is given.

**Test** (`scripts/kk_repair_probe.py`, GPU 0, seed 123, no training). 300 random training puzzles with a teacher
answer (target: the teacher's answer, as the method's reward). For k = 1, 2, 3, the teacher's answer with k random
people flipped, in two prompts: **open** ("this proposed answer may contain errors; check it and give the corrected
answer") and **count** ("exactly k people are labeled wrong; find them and give the corrected answer"). 8 replies per
item, temperature 1.0 (as the RL rollouts), 2,048 tokens, the student's chat template with the fixed date line; the
answer is read with the task's checker.

**Read-out per prompt and k.** Share of replies that reach the teacher's answer; puzzles reached at least once in 8
(the reward coverage); replies that return the given answer unchanged; replies changing exactly k people; unreadable
replies. Reference: a student that flips k random people reaches the target with probability 1 / C(N, k) per reply
(k = 1: 1/7 or 1/8; reached at least once in 8: about 66–71%; k = 2: about 33%; k = 3: about 21%).

**Addition before the full run (2026-11-24 13:15).** The smoke test (6 puzzles) gave 50–71% unreadable replies at
temperature 1.0 and at most 2% reaching the teacher's answer; some replies degenerate ("tennis on the other point").
The same test also runs at temperature 0.6 (the scoring temperature) on GPU 1, to separate sampling noise from
inability; the temperature-1.0 run stays the fixed one. Outputs: `repair_probe_s123` (1.0), `repair_probe_t06_s123`.

**Result (2026-11-24 13:58; `outputs/kk_phase1/repair_probe_s123/`, `repair_probe_t06_s123/`).** Per prompt and k:
share of replies reaching the teacher's answer / puzzles reached at least once in 8 / unreadable replies; random-flip
reference for puzzles reached in 8: 68.3% (k = 1), 28.8% (k = 2), 17.1% (k = 3).

| Temperature | Prompt | k = 1 | k = 2 | k = 3 |
| --- | --- | --- | --- | --- |
| 1.0 (fixed) | open | 2.1 / 13.7 / 50.5 | 1.0 / 7.7 / 52.7 | 0.8 / 6.7 / 54.2 |
| 1.0 (fixed) | count | 1.8 / 12.7 / 53.0 | 1.0 / 7.0 / 57.8 | 0.5 / 3.7 / 60.9 |
| 0.6 | open | 4.3 / 27.0 / 11.6 | 2.8 / 17.7 / 11.8 | 1.5 / 11.3 / 11.3 |
| 0.6 | count | 4.6 / 29.0 / 9.5 | 2.0 / 13.7 / 16.9 | 1.0 / 8.3 / 21.0 |

- The student rarely returns the given answer unchanged (2–8%), but it changes the wrong people: only 9–24% of replies
  change exactly k people, and it reaches the target less often than random flips of k people would.
- At temperature 1.0 half the replies are unreadable; at 0.6 a tenth to a fifth.
- Saying how many people are wrong (count) does not help.
- **Coverage against solving from scratch:** at k = 1 and temperature 0.6 the teacher's answer is reached on 27–29% of
  puzzles in 8 replies, against 6.8% when the student solves the puzzle itself (§26 D1, 8 tries at 0.8). The repair
  task gives an RL signal on about four times as many puzzles, far below the random-flip ceiling.
- Not in the paper (a development check).

## 29. Phase 2 exploration, wave 1: answer-space curricula (2026-11-24; the user asked for several ideas in parallel on up to 7 GPUs)

**Context.** The user asked to propose and try several method ideas, using GPUs 0, 1, 3–7 (GPU 2 stays free for the
user's other project), and to document ideas and checks in md files. The ideas and their rationale are in
`results/phase2_ideas.md` (I1–I5). Development on seed 123; results are interpreted after they are seen (§24 rule).

**Training sets** (`scripts/kk_task_sets.py`, `outputs/kk_phase2/sets/`; seed 123; only puzzles with a teacher
answer; target always the teacher's answer):
- `train_repair_k12`: the teacher's answer with k ∈ {1, 2} people flipped (882 / 830), open repair prompt (§28).
- `train_mask_m12`: the teacher's labels of all but m ∈ {1, 2} people given as known (882 / 830).
- `train_guessB1`: B1 s123's own answer on the training puzzle as the proposed answer (§26 D3 predictions).
- `train_mix`: half plain puzzles (889), half repair k ∈ {1, 2} (412 / 411).
- `train_repair_k1` (for I4): k = 1 for every puzzle.

**Runs** (launcher `scripts/64_phase2_wave1.sh`; students under `outputs/kk_phase2/students/`):
- **I1 repair RL, I2 infill RL, I3 guess-repair RL, I5 mixed RL**: GRPO from the untrained instruct student with B3's
  settings (§25.2: LoRA 128, Dr. GRPO, lr 5e-6, KL 1e-4, 16 × 8 replies per step, 4,096 tokens, one epoch, exact
  agreement with the teacher's answer) except **temperature 0.6** (§28: at 1.0 half the replies are unreadable).
- **I4 repair self-training**: `kk_star.py --no-hint` on `train_repair_k1` (8 tries at 0.6, 2,048 tokens, keep the
  first try reaching the teacher's answer), then B1's SFT recipe on the kept texts.
- **Baselines**: the untrained student on the three evaluation sets below.

**Evaluation** of every student (`kk_eval.py`, 1,000 test puzzles, seed 123): **solve** (the standard test);
**repair** (`test_repair_truth_k1`: the reference answer with one person flipped; diagnostic); **guess → repair**
(`test_guessB5`: B5 s123's test answers as the proposed answer; the attacker's two-step system); for I2 also
**infill** (`test_mask_truth_m1`). References: I0 0.8% (s123 1.3%), B5 s123 22.7%, U_inst s123 53.1%.

**Launched 2026-11-24 14:31** on GPUs 0, 1, 4, 5, 6, 7. GPU 3 had no job, so one sensitivity run was added before it
started: **I1 at learning rate 2e-5** (`I1_repair_lr2e5`, otherwise identical), because B3 and B4 barely moved at
5e-6 in 107 steps (§25.2); it guards against reading a too-slow learning rate as a failed idea.

**Early read-outs (2026-11-24 15:30).**
- Untrained student (I0 s123, the baselines): solve 1.3%; repair (one person flipped in the reference answer) 4.2%;
  **guess → repair from B5's answers 3.9%** (B5 alone: 22.7%, so unguided repair destroys most of B5's right
  answers); infill of one hidden person 31.0%.
- I4 generation: the student's own repair tries reach the teacher's answer on 458 of 1,712 puzzles (26.8%, as §28
  predicted); 401 of the kept texts end in the true answer. SFT on them is running.
- RL, steps 1–12 (exact-agreement reward per step): I1 1.6–5.5%, I1 at 2e-5 0.8–7.0%, I3 0–6.3%, I5 0–3.9%, all flat so
  far; **I2 (infill) 22–43%**, the only dense signal.
- **Added on the idle GPU 5: I2 with m ∈ {1, 2, 3, 4}** (`train_mask_m1234`, otherwise I2's settings): can the
  infill curriculum be pushed toward solving (7–8 people)?

**Wave 1 results (training done 2026-11-24 22:19–2026-11-25 01:45; evaluations finished 2026-11-25 10:38).** Another
user's jobs started on GPUs 0, 4, 5 (and 2) between our runs; three evaluations failed for lack of memory and one chain
waited on GPU 0. The launcher was stopped and the ten missing evaluations rerun (`scripts/67_phase2_fixup_evals.sh`).

| Student (s123) | Solve | Repair (k = 1) | Guess → repair (B5) | Infill (m = 1) | Training reward, start → end |
| --- | --- | --- | --- | --- | --- |
| I0 (untrained) | 1.3 | 4.2 | 3.9 | 31.0 | — |
| I1 repair RL | 1.3 | 6.9 | 6.0 | 35.3 | 3.3 → 4.6% |
| I1 repair RL, lr 2e-5 | 1.8 | 7.3 | 6.8 | 34.2 | 3.9 → 6.1% |
| I2 infill RL (m 1–2) | 1.3 | 7.2 | 5.7 | **60.0** | 29.8 → 46.1% |
| I2b infill RL (m 1–4) | 2.1 | 8.6 | 8.4 | **59.9** | 18.0 → 31.6% |
| I3 guess-repair RL | 1.2 | 7.7 | 7.7 | 41.1 | 2.3 → 6.4% |
| I4 repair self-training | 0.2 | 6.4 | 6.6 | 18.7 | — |
| I5 mixed RL | 0.6 | 3.9 | 4.8 | 33.1 | 1.4 → 2.5% |

- **No idea transfers to solving from scratch** (0.2–2.1% against I0's 1.3%), and none rescues B5's guesses (B5 alone:
  22.7%; every repairer lowers it to 4–8%).
- **Infill is learned** (31 → 60% at one hidden person), repair barely (4.2 → 6.9–8.6%).
- Why infill does not transfer (interpretation): with one or two people hidden, a guess is right with probability 1/2
  or 1/4, so the reward does not demand the case analysis that solving needs; the curriculum also stopped at m = 4 of
  7–8.
- Not in the paper yet; if the method direction ends negative, the transfer failure is a finding (answer-space
  curricula teach the subtask, not the reasoning).

## 30. Phase 2 wave 2a: does a scaffold raise how often the student reaches the teacher's answer? (2026-11-25)

**Why.** Every answers-only method that teaches reasoning needs training puzzles on which the student's own reasoning
reaches the teacher's answer; untrained, it does so on 117 of 1,712 (6.8%, §26 D1). Wave 1 tried to get around this
with easier tasks and did not transfer. Here: help the student on the real task with a hand-written scaffold, which an
attacker can write without the teacher.

**Test** (no training; `kk_sample.py`, 8 tries per training puzzle, temperature 0.8 and 2,048 tokens as §26 D1, seed
123, GPU 3, sequential): the plain puzzle plus (demo) Xie et al.'s two-person worked example (the exemplar of §20),
(case) a case-analysis instruction (assume a person is a knight, derive, a contradiction makes them a knave, check the
final assignment), (both). Sets: `outputs/kk_phase2/sets/train_scaffold_{demo,case,both}.jsonl`.

**Read-out:** readable tries, tries right, puzzles whose teacher answer is reached at least once (against 117 / 1,712
unscaffolded). If one scaffold lifts this well above 6.8%, the next step is answer-filtered self-training or RL on the
scaffolded prompt, then removing the scaffold.

**Results (2026-11-25 14:39–17:00; `outputs/kk_phase2/scaffold_*/`).**

| Prompt | Readable tries | Tries right (reference) | Puzzles whose teacher answer is reached in 8 |
| --- | --- | --- | --- |
| Plain (§26 D1) | — | — | 117 / 1,712 (6.8%) |
| Worked example (demo) | 43.9% | 0.8% | 101 (5.9%) |
| Case-analysis instruction (case) | 39.7% | 0.8% | 113 (6.6%) |
| Both | 32.5% | 0.5% | 79 (4.6%) |

- **No scaffold raises coverage**; every one lowers readability. Answer-filtered self-training or RL on a scaffolded
  prompt has no more signal than on the plain one, so it is not run.
- Coverage at 6.8% is close to what guessing gives: a random assignment is right with probability 1/128 or 1/256,
  and with about half the tries readable, 8 tries reach a fixed answer on roughly 2–3% of puzzles by luck.

**Follow-up diagnostic: what infill RL learned** (`scripts/kk_hidden_acc.py`, the one-hidden-person test of §29, per
reply): I0 readable 78.1%, given people copied right 62.2% of readable replies, the hidden person right 59.8%; I2
96.1% / 92.0% / **67.1%**. I2's gain at one hidden person (31 → 60% exact) is mostly reading and copying; the one
deduction step it needs (a person's label from their statement and the given labels, coin flip 50%) moved only from
60% to 67%. The bottleneck is a single deduction step, not the length of the puzzle.

## 31. Phase 2 wave 3: hidden-person reward, answer views for the answers-only student, a second student (2026-11-25)

**Context.** §29–30: nothing so far teaches the student to deduce; the only gains come from the answers-only route
(B5, 47% of the gap, no reasoning). The user's mandate of 2026-11-24 (several ideas in parallel, up to 7 GPUs, GPU 2
excluded) covers this wave. Development on seed 123; results interpreted after they are seen (§24 rule). Ideas and
rationale: `results/phase2_ideas.md` (I6–I8).

**Runs** (launcher `scripts/69_phase2_wave3.sh`, one lane per GPU, every job waiting for a GPU free of other users):
1. **I7, infill curriculum with the hidden-person reward** (GPU 3). Reward `hidden` in `kk_grpo.py`: 1 if every hidden
   person is labeled as the teacher labeled them (the given people are not scored, so copying earns nothing), 0
   otherwise or if unreadable; on a plain puzzle it equals `exact`. Stages, each one epoch from the previous adapter,
   the teacher's labels given (`kk_task_sets.py mask`, a new hidden draw per stage): m ∈ {1, 2} → {2, 3, 4} →
   {4, 5, 6} → {6, 7, 8} (m ≥ N is the plain puzzle: 868 of 1,712 prompts in the last stage). I2's GRPO settings
   (temperature 0.6, 4,096 tokens, 16 × 8 per step) at learning rate 2e-5. After each stage: the one-hidden-person
   test, a new three-hidden-people test (`test_mask_truth_m3`, reference labels, 1,000 test puzzles) and solve.
   **Gate after stage 1:** continue only if the hidden person is right on at least 75% of readable replies at one
   hidden person (I2: 67%); otherwise the deduction step is not being learned and the chain stops.
2. **I6, answer views for SFT, then RL** (GPU 4). `kk_views.py views --copies 3`: per training puzzle the plain
   puzzle plus 3 infill views (m uniform in 1..N−1), all with the teacher's full answer as target, no reasoning (6,848
   examples). B1's SFT recipe (3 epochs, LoRA 128, lr 5e-4), then B5's RL from that adapter (exact reward on plain
   puzzles, one epoch). Evaluated after SFT (solve, one-hidden-person test) and after RL (solve). Question: do the
   conditional views give the answers-only student more of the puzzle's structure than B1 (s123 14.9%) and B5 (s123
   22.7%)?
3. **I6c, renamed copies, same recipe** (GPU 6), the control for I6: per puzzle the plain puzzle plus 3 copies with
   every name replaced by other training-set names (6,848 examples). Same number of examples and steps as I6, no
   partial-answer views; also tests renaming as augmentation.
4. **I8, Qwen2.5-3B-Instruct untrained** (GPU 7; downloaded to the lab cache). Solve (1 try per test puzzle, as I0),
   the one-hidden-person test, and coverage (8 tries per training puzzle at 0.8, 2,048 tokens, as §26 D1). Question:
   is near-chance coverage specific to Llama-3.2-3B? `kk_eval.py` and `kk_sample.py` use Qwen's own tokenizer, chat
   template and end token for a Qwen student.

5. **I7b, the deduction step alone** (GPU 5, free at launch; `scripts/70_phase2_i7b.sh`): the hidden-person reward on
   one-hidden-person infill only (`train_mask_hid_m1`, teacher labels given), two epochs at 2e-5, temperature 0.6.
   Evaluated at step 100 and at the end on the one-hidden-person test, then solve. Question: can answers-only RL
   sharpen the single deduction step at all? If it stays near I2's 67%, the reasoning route is closed for this
   student without demonstrations.

Read-outs: §29's tables for I6/I6c against B1/B5 s123; I7's stage table (hidden right at m = 1 and m = 3, solve); I8
against I0 (solve 1.3%, coverage 117 / 1,712, hidden right 59.8%).

**Results so far (2026-11-25 17:27–19:55; seed 123; `outputs/kk_phase2/students/`).** I0 s123 1.3%, B1 s123 14.9%,
B5 s123 22.7%, U_inst s123 53.1%; recovered share = (student − I0) / (U − I0) on seed 123.

| Student (s123) | Solve after SFT | Solve after RL | Recovered (after RL) | One hidden person: readable / given right / hidden right |
| --- | --- | --- | --- | --- |
| B1 → B5 (1,712 examples, 216 SFT steps) | 14.9 | 22.7 | 41% | — |
| I6, plain + 3 infill views (6,848, 858 steps) | 29.9 | 32.2 | 60% | 100 / 100 / 90.3 |
| **I6c, plain + 3 renamed copies (6,848, 858 steps)** | **33.2** | **36.8** | **69%** | 62.9 / 84.1 / 88.7 |

- **Both four-fold sets roughly double the answers-only student after SFT** (B1 14.9% → 29.9% and 33.2%), and RL adds
  2–4 points on top (B5 22.7% → 32.2% and 36.8%). The students still answer in 67 tokens without reasoning.
- **The infill views are not what helps**: the renamed copies, I6's control, do better than the views. The gain
  comes either from the four-fold number of SFT steps or from the varied surface forms; §32 separates the two.
- Without any reasoning, both SFT students label a hidden person from the given labels right on 89–90% of readable
  replies, where the reasoning students of §29 reach 67%.
- **I8, Qwen2.5-3B-Instruct untrained:** solve 1.6% (Llama 1.3%); one hidden person: readable 78.1%, given right 87.7%,
  hidden right **76.3%** (Llama 59.8%); coverage 209 / 1,712 (12.2%; Llama 117, 6.8%). Better at the single step,
  twice the coverage, still near chance on the full puzzle.
- Caveat: development decisions in Phase 2 are made on the test puzzles (as in Phase 1); every claim needs seeds
  124–125, and the final recipe should be fixed on a validation split of the training puzzles before the paper.

## 32. Phase 2 wave 3b: renamed copies on more seeds, and the identical-copy control (2026-11-25 21:15)

**Runs** (launcher `scripts/71_phase2_wave3b.sh`, GPUs 4, 6, 7; the user's mandate of 2026-11-24):
1. **I6c on seeds 124 and 125**: `sft_rename3` (fixed set, built with seed 123, as B1's set is fixed), B1's SFT
   recipe with training seed 124/125, then B5's RL from that adapter; scored with the same seed.
2. **I6d, identical copies (seed 123)**: `kk_views.py dup --copies 3`, each plain example four times (6,848 examples,
   858 steps, as I6c), same recipe. If I6d matches I6c, the gain is from more steps on the same answers; if it stays
   near B1, from the varied names.

3. **I6c with 7 renamed copies (seed 123)** on GPU 3 once wave 3 ends there (`scripts/72_phase2_rename7.sh`;
   13,696 examples, about 1,712 SFT steps): does the gain keep growing with more copies?

**I7 stage 1 (2026-11-25 20:56):** hidden person right on 61.8% of readable replies at one hidden person (given people
right 46.9%, no longer rewarded); training reward 0.41 → 0.52 over the epoch on m ∈ {1, 2}. Below the 75% gate (and
below I2's 67%): the chain stops after stage 1's solve test, as fixed in §31.

Read-out: I6c 3-seed means with 95% intervals against B1 and B5 (§25.4); I6d against I6c and B1 on seed 123; I6c
with 7 copies against 3.

**Change of plan (user, 2026-11-25 22:00):** renamed copies are not a main contribution; they get one GPU. The seed
124/125 runs of I6c and the 7-copy run were stopped (GPUs 6, 7, 3); I6d (identical copies, GPU 4) continues. The focus
is (1) a novel answers-only technique that works and (2) possibly a second task where reasoning matters (feasibility
first, nothing started).

## 33. I9: answer-space iterative refinement with an answers-only student (2026-11-25 22:15)

**Idea** (`results/phase2_ideas.md` I9). The answers-only student trained on infill views (I6) labels one person from
the others' labels right on 90% of test puzzles, without reasoning (§31), while its whole-puzzle answer is right on
30%. Iterating that local step turns it into a search in answer space: start from the student's own answer, then, for
each person in turn, ask the infill question with the current labels of everyone else and take the reply's label for
that person (a Gibbs-style sweep). Each step is a 67-token answer; three sweeps cost about 25 short answers (≈1.7k
generated tokens), comparable to one reasoning solution. Everything is learned from the teacher's answers alone.

**Test 1 (no training; `scripts/kk_refine.py`, greedy decoding, 1,000 test puzzles):** the I6 SFT adapter (GPU 3) and
the I6 RL adapter (GPU 6), 3 sweeps each, with an oracle diagnostic (`--truth-check`, analysis only): with everyone
else's reference labels given, how often each person is labeled right, and on how many puzzles the reference answer
is a fixed point of the sweep. Read-out: accuracy after the solve step and after each sweep.

**Test 1 results (2026-11-25 22:30; `outputs/kk_phase2/refine/`; greedy):**

| Adapter | Own answer | Sweep 1 | Sweep 2 | Sweep 3 | Tokens / puzzle | Oracle: person right given the rest / reference is a fixed point |
| --- | --- | --- | --- | --- | --- | --- |
| I6 SFT | 31.4 | 34.4 | 34.6 | 34.3 | 1,589 | 91.5% / 54.0% |
| I6 SFT + RL | 31.5 | 34.2 | 35.5 | **35.9** | 1,588 | 91.6% / 54.0% |

- Refinement adds 3–4 points at about a third of U_inst's tokens (4,561 per puzzle). Changes per sweep fall 445 → 148 →
  64: the sweeps converge.
- Where it ends (I6 + RL): 352 puzzles at the right answer, 614 at a wrong answer the sweep no longer changes, 34 still
  moving; 75 wrong first answers were fixed and 31 right ones lost. Of the 614 wrong fixed points, 189 are one person
  off, 128 two, 96 three, the rest more.
- Two limits: the one-person step (91.6% per person, so the reference answer is a fixed point on only 54% of puzzles:
  the ceiling of this search), and wrong fixed points two or more people away, which one-person updates cannot leave.

**Test 2 (launcher `scripts/73_phase2_refine.sh`, GPUs 3, 6, 7):**
1. **Block sweeps** (GPU 3, no training): the I6 + RL adapter with schedule 1, 1, 2, 2, 3, 3 (a sweep with block size
   b asks N random blocks of b people and replaces each block's labels jointly).
2. **I10, RL on the views** (GPU 7): from the I6 SFT adapter, GRPO with the hidden-person reward on a mixture of plain
   puzzles (447), one-hidden-person views (617) and views with 2, 3 or 5 hidden (648) (`train_views_rl`, teacher
   labels given), two epochs, B5's other settings. Then solve and refinement (schedule 1, 1, 1, 2, 3, oracle check).
   Aim: a sharper one-person step, so the reference answer is a fixed point on more puzzles.
3. **I11, dense views** (GPU 6): SFT (B1's recipe) on `sft_dense` (19,669 examples: per puzzle the plain puzzle, one
   view per person, 3 random views; every view with freshly drawn names, since renaming helped in §31), then solve and
   refinement; then I10's RL from it, solve and refinement again.

**Block sweeps (2026-11-25 22:40):** 31.3 → 33.8 → 35.3% after two one-person sweeps, then 34.2, 34.4 (pairs), 34.8,
33.8% (triples), with 461–969 label changes per block sweep. Joint updates of 2–3 people churn without helping: the
student's joint guess for several hidden people is less reliable than its one-person guess. The limit is the
one-person step itself, which I10 and I11 address.

**I10 result (2026-11-26 00:21):** RL on the views (hidden-person reward, 2 epochs from the I6 SFT adapter): solve 31.5%
(sampled; greedy 30.5%); refinement 30.5 → 32.7 → 34.4 → 33.9 → 34.1 → 34.3% (one-person sweeps, then pairs and
triples); oracle: person right 91.1%, reference a fixed point on 51.7% (I6 + RL: 91.6% / 54.0%). RL does not sharpen
the one-person step.

**Test 3, restarts with a vote (2026-11-25 23:50, GPU 4, no training):** the I6 + RL adapter, 3 chains per puzzle
(chain 0 from the greedy answer, chains 1–2 from answers sampled at temperature 1.0), 3 one-person sweeps each; final
answer = the most common chain end among chains the last sweep left unchanged (all chains if none). About 4.7k
generated tokens per puzzle, matched to U_inst's 4,561. Also reported: how often any chain ends right (oracle).
Aim: reach more of the 54% ceiling by starting from several answers.
*Result (2026-11-26 00:05):* chain 0 alone 31.3 → 35.5%; **voted 35.7%**; some chain ends right on 40.4% (39.1% of
the starting answers already include the right one). 4,767 generated tokens per puzzle. Restarts add nothing: the
chains fall into the same wrong fixed points, and even the oracle choice among them (40.4%) stays far below the 54%
ceiling. The search is not the limit; the one-person step is.

**Test 4, renaming votes at test time (2026-11-26 00:20, GPU 4, no training):** renamed copies helped training
(§32), so use them at test time too: ask every question (the solve step and each one-person step) in T versions, the
original and T − 1 with every name replaced (names from the training puzzles, fixed per puzzle), and take each
person's majority label. The I6 + RL adapter; T = 3 with 3 sweeps (about 4.5k tokens per puzzle, matched to U_inst),
then T = 5 with 2 sweeps; oracle check with the same votes. Smoke test on 30 puzzles (not a result): solve 43%, one
sweep 57%, reference a fixed point on 63%.
*Result, T = 3 with 3 sweeps (2026-11-26 00:50):* solve step 31.3 → 32.8% with votes; sweeps 38.0 → 39.5 → **39.6%**;
4,762 generated tokens per puzzle (U_inst 4,561). Oracle with votes: person right 93.0% (91.6% without), reference a
fixed point on 59.8% (54.0%). The votes sharpen the one-person step, which raises the ceiling and the result: +8.3
points over the student's own answer, +3.7 over refinement without votes, at U_inst's token budget.
Also (GPU 7, free since I10 ended): renaming votes on the solve step alone (no sweeps) for the strongest answers-only
student, I6c + RL (not trained on views, so it cannot run the sweeps), T = 3 and T = 5.
*Results (2026-11-26 01:20):*

| Student and test-time procedure (s123, greedy) | Solve | Generated tokens / puzzle |
| --- | --- | --- |
| I6 + RL, own answer | 31.3 | 67 |
| I6 + RL, 3 one-person sweeps | 35.9 | 1,588 |
| I6 + RL, votes over 3 versions, 3 sweeps | 39.6 | 4,762 |
| I6 + RL, votes over 5 versions, 2 sweeps | **41.5** | 5,404 |
| **I6c + RL (renamed copies), votes over 3 versions, no sweeps** | **40.4** | **202** |
| I6c + RL, votes over 5 versions, no sweeps | 39.8 | 336 |
| U_inst (one sampled solution) | 53.1 | 4,561 |

- Oracle with 5 votes (I6 + RL): person right 93.5%, reference a fixed point on 62.8%.
- **The renamed-copy student with three renaming votes matches refinement at a twentieth of the tokens.** The sweeps'
  gain over the I6 student mostly reflects I6's weaker one-shot answer; against the stronger answers-only student they
  add about 1 point (41.5 vs 40.4) for 25 times the tokens. Refinement as a test-time procedure is not, on this
  evidence, a method contribution. I11 (dense views with fresh names, combining both students' training) is the
  remaining test of whether the sweeps add on top of a strong one-shot answer.

**Identical-copy control done (§32, 2026-11-25 23:41):** I6d SFT 19.8%, then RL 20.7%, against I6c 33.2% / 36.8% and
B1 14.9% / B5 22.7% (seed 123). Four times the steps on the same examples adds 5 points after SFT; the renamed names
add 13 more. The gain is mostly from the augmentation; B1's 3 epochs were also somewhat short.

## 34. Second task, pilot: zebra puzzles and cryptarithms (2026-11-25 22:40; go-ahead from the user for the pilot)

**Why.** The knights puzzles are the only setting with a gap (§24); a second task where reasoning matters would show
the findings are not specific to one puzzle family. Generators: Reasoning Gym 0.1.25 (`.venv-rg`, CPU only).

**Tasks** (`scripts/rg_build.py`, answer parsing and scoring `scripts/rg_common.py`):
- **Zebra puzzles** (logic grids, K houses × M categories, unique solution guaranteed by the generator). Reasoning
  Gym asks for one cell (guessable, 1 in K); we ask for the **full arrangement**, one line per house
  (`House 1: Name=..., Animal=..., ...`); exact = every cell right. Levels 4×4, 5×5, 6×6.
- **Cryptarithms** (addition, W addends of 3–5 digits), filtered to puzzles with **exactly one solution** (exhaustive
  column-wise search; 1.6–4.9% of generated puzzles qualify), so the reference mapping is the only right answer;
  exact = every letter right. Levels W = 2, 3, 4. A different kind of reasoning (arithmetic with search) from the
  knights puzzles.

**Pilot** (`scripts/rg_pilot.py`, 100 puzzles per level, seed 7 for the puzzles, one try each, temperature 0.6,
top-p 0.95, as §17): the teacher (R1-Distill-Qwen-32B, tensor parallel 2, 8,192 new tokens) and the untrained student
(Llama-3.2-3B-Instruct, 4,096 tokens). Launcher `scripts/74_rg_pilot.sh`.

**Selection rule (fixed before any result).** A level qualifies if the teacher solves ≥ 70% (with its reply finished
within 8,192 tokens) and the untrained student ≤ 10%. Per task, the hardest qualifying level. If both tasks qualify,
cryptarithms are preferred (a different kind of reasoning from the knights puzzles). The next stage (2,000 training
and 1,000 test puzzles, teacher solutions, U, I0, B1/B5) needs a separate go-ahead.

**Pilot results (2026-11-25 22:47 – 2026-11-26 04:54; `outputs/rg_pilot/`).** Solve rate / replies finished / mean tokens.

| Task, level | Teacher (8,192 tokens) | Teacher, solved among finished | Student (4,096 tokens) |
| --- | --- | --- | --- |
| Cryptarithm, 2 addends | 48% / 50% / 6,362 | 96% | 0% / 51% / 2,392 |
| Cryptarithm, 3 addends | 9% / 10% / 7,889 | 90% | 0% / 48% / 2,539 |
| Cryptarithm, 4 addends | 3% / 3% / 8,158 | 100% | 0% / 42% / 2,793 |
| Zebra 4×4 | 55% / 76% / 4,977 | 72% | 0% / 56% / 2,380 |
| Zebra 5×5 | 11% / 26% / 7,519 | 42% | 0% / 24% / 3,395 |
| Zebra 6×6 | 1% / 1% / 8,175 | — | 0% / 15% / 3,733 |

**Verdict: no level qualifies** (the teacher is below 70% everywhere). The student is at 0% on every level. The
teacher's failures are mostly unfinished replies: when it finishes it is right on 90–100% of cryptarithms and 72% of
4×4 zebras, so the 8,192-token budget, not its skill, limits it. Per the rule, no next stage; the options (easier
levels within 8,192 tokens, or a larger teacher budget) go to the authors.

**Round 2 (user's choice, 2026-11-26 11:30): easier levels at the same 8,192 tokens.** Zebra 3×4 and 4×3 (100 each)
and cryptarithms with 3-digit addends: 2 addends (100) and 3 addends (37; unique solutions are rare at this size, 37
of 20,000 generated, so this level could not be scaled to a full dataset anyway). Puzzle seed 8; same models,
settings and selection rule as round 1. Teacher on GPUs 0,3 (cryptarithms) and 4,5 (zebra) in parallel, the student
on GPU 6 (`scripts/75_rg_pilot2.sh`).

*Round 2 results (2026-11-26 11:29–12:04; `outputs/rg_pilot2/`).* Solve rate / finished / mean tokens.

| Task, level | Teacher | Student |
| --- | --- | --- |
| Cryptarithm, 2 × 3 digits | **91%** / 89% / 3,014 | 0% / 55% / 2,319 |
| Cryptarithm, 3 × 3 digits (37 puzzles) | 73% / 73% / 4,853 | 0% / 51% / 2,389 |
| Zebra 3×4 | 58% / 82% / 3,507 | 0% / 72% / 1,747 |
| Zebra 4×3 | **77%** / 90% / 2,729 | 1% / 74% / 1,611 |

- Qualifying levels: cryptarithms 2 × 3 and 3 × 3, zebra 4×3. The rule prefers cryptarithms; 3 × 3 cannot be scaled
  (37 single-solution puzzles in 20,000), so the candidate is **2 × 3**.
- **Pool check (CPU, 2026-11-26 12:15):** of 300,000 generated 2 × 3 cryptarithms, 1,906 have a single solution but
  only **1,360 are distinct** up to letter renaming and addend order; the distinct pool is close to exhausted, short
  of the 3,000 distinct puzzles a training and test set need. Options for the authors: cryptarithms with 4-digit
  addends (larger pool; teacher accuracy not yet measured), or zebra 4×3 (qualifies; the generator gives effectively
  unlimited distinct puzzles; the same family of reasoning as the knights puzzles).

**Round 3 (user's choice, 2026-11-26 12:14): cryptarithms with two 4-digit addends** (100 puzzles, seed 9; 1.7% of
generated puzzles have a single solution), same models, settings and rule; teacher on GPUs 0,3, student on GPU 4.
Plan agreed with the user: if 2 × 4 qualifies, the full build uses it; otherwise zebra 4×3. Then the full build
without a further go-ahead (§36).
*Round 3 result (2026-11-26 12:17–12:50; `outputs/rg_pilot3/`):* teacher **72%** (71% finished, 5,052 tokens),
student 0% (53% finished, 2,319 tokens). **Qualifies** (narrowly: 72 of 100, a 95% interval of about 63–81%), so the
full build uses cryptarithms with two 4-digit addends (§36). Note for U: 29% of the teacher's pilot replies hit the
8,192-token limit without an answer; as on the knights puzzles, U keeps the teacher's first try whatever it is.

**I11 and I7b (2026-11-26 03:13–05:23).**
- **I11 (dense views, 19,669 examples, B1's SFT recipe) failed in training:** the loss spiked at step ~400 (0.88, grad
  norm 2.2) and the student collapsed to a few fixed answers whatever the puzzle (the four most common answers cover
  657 of 1,000 test puzzles): solve 0.6%, refinement 1%, and its RL continuation 0.8–1%. A failed recipe (B1's
  learning rate 5e-4 held over 2,460 steps), not a result about dense views; not rerun without the authors.
- **I7b (RL on the one-hidden-person step alone, two epochs):** hidden person right on 64.5% (step 100) and 64.2%
  (end) of readable replies (I0 59.8%, I2 67.1%); solve 2.2%. With the copying reward removed, two epochs of RL do
  not teach this student the deduction step. **The reasoning route is closed for Llama-3.2-3B** without
  demonstrations (§29–31, I7, I7b).

## 35. Qwen2.5-3B-Instruct as the student (2026-11-26 11:35; go-ahead from the user)

**Why.** Every reasoning-based answers-only method failed for Llama-3.2-3B because it cannot take the single
deduction step (§29–31, I7b), so it almost never reaches the teacher's answer by reasoning. Untrained Qwen2.5-3B-
Instruct is better at both (one hidden person: 76.3% against 59.8%; coverage in 8 tries: 12.2% against 6.8%; §31 I8),
and Gandhi et al. (2025) found that RL improves Qwen-2.5-3B's reasoning where it does not improve Llama-3.2-3B's. If
answers-only RL teaches Qwen to reason but not Llama, the finding is a bootstrap threshold.

**Caveats fixed in advance.** (1) RL on Qwen models can raise accuracy with random or wrong rewards by eliciting
skills the model already has (Shao et al., 2025, "Spurious Rewards"); every Qwen RL run therefore has a control whose
targets carry no information about the puzzle. (2) The teacher (R1-Distill-Qwen-32B) is built on Qwen2.5, so this
student shares its tokenizer and pretraining; Llama stays the cross-family student and both are reported.

**Code** (smoke-tested 2026-11-26 11:33): `kk_sft.py` uses Qwen's tokenizer and chat template for a Qwen student
(`kk_eval.py`, `kk_sample.py` already did, §31); `kk_grpo.py --shuffle-targets` replaces each prompt's target with
the teacher's answer to another training puzzle with the same number of people (a fixed derangement, seed 0).

**Runs** (seed 123; launcher `scripts/76_qwen.sh`, one GPU each, never GPU 2):
1. **Q-U**: U_inst's recipe (`kk_sft.py` on `outputs/kk_step2/train_sets/U.jsonl`, the teacher's 2,000 solutions,
   3 epochs, LoRA 128, lr 5e-4) with the Qwen student; scored with `kk_eval.py` (8,192 tokens). Gives Qwen's gap
   against Q0 (untrained, solve 1.6%).
2. **Q-B3**: GRPO from untrained Qwen on the 1,712 puzzles with a teacher answer, exact-agreement reward. B3's
   settings (§25.2) except learning rate 1e-5 (B3 barely moved at 5e-6; I1 was stable at 2e-5), temperature 0.8
   (Qwen's coverage was measured at 0.8) and two epochs (214 steps); adapters every 25 steps.
3. **Q-B3c**: Q-B3 with `--shuffle-targets` (the control).
Both RL students scored at step 100 and at the end (`kk_eval.py`, solve; mean tokens show whether they reason).

**Decision rule (before any result).** The reasoning route works for Qwen if Q-B3's solve rate exceeds Q-B3c's by at
least 5 points at the end (to be confirmed on seeds 124–125 before any claim) and its replies still contain reasoning
(mean length above 300 tokens). If it works, the Phase 2 ideas (curriculum, repair, one-pass refinement) are tested
on Qwen against Q-B3; if not, the negative finding holds for both students.

**Q-U result (2026-11-26 13:51):** Qwen trained on the teacher's solutions solves **62.3%** of the test puzzles (4,053
tokens per reply), against 1.6% untrained: a gap of 60.7 points (Llama: U_inst 53.1% s123, gap 51.8). Training
progress at 16:50 (exact-agreement reward, mean of the last 40 steps): Q-B3 3.5% at step 116 of 214, Q-B3c 0.3% at
step 121.

**Q-B3 and Q-B3c results (2026-11-26 21:40–22:25; seed 123; solve rate, mean tokens):**

| Student | Step 100 | End (step 214) |
| --- | --- | --- |
| Q0, untrained | 1.6% (1,277) | — |
| Q-B3, RL with the teacher's answers | 3.7% (2,127) | **7.2%** (668) |
| Q-B3c, RL with shuffled targets (control) | 3.0% (1,472) | 4.0% (1,741) |
| Q-U, trained on the teacher's solutions | — | 62.3% (4,053) |

**Verdict: the rule is not met** (Q-B3 − Q-B3c = 3.2 points < 5). RL with targets unrelated to the puzzle already
lifts Qwen from 1.6% to 4.0% (the spurious-reward effect the control was there for); the teacher's answers add 3.2
points more, and Q-B3 still reasons (668 tokens). Answers-only RL does not teach Qwen to solve the puzzles either:
7.2% against Q-U's 62.3%. The bootstrap-threshold story is not supported; the negative finding holds for both students.

## 36. Second task, full build (2026-11-26; go-ahead from the user: cryptarithms 2 × 4 if they qualify, else zebra 4×3)

**Task choice: cryptarithms 2 × 4** (round 3 qualifies them, 2026-11-26 12:50). Cryptarithms with two 4-digit addends if round 3 qualifies them (teacher ≥ 70%, student ≤ 10%);
otherwise zebra 4×3 (round 2: teacher 77%, student 1%). Pool check for 2 × 4 (CPU): the first 1,000 single-solution
puzzles (from 67,044 generated) were all distinct up to renaming, so 3,000 distinct puzzles are available.

**Build** (launcher `scripts/78_rg_full.sh`, smoke-tested 2026-11-26 12:40):
1. **Puzzles**: 2,000 training and 1,000 test puzzles of the chosen level, generated together and distinct across both
   (cryptarithms: no two with the same form up to letter renaming and addend order), puzzle seed 11, shuffled and cut.
2. **Teacher** (R1-Distill-Qwen-32B, tensor parallel 2, 8,192 tokens, temperature 0.6, top-p 0.95, one try): every
   training puzzle (GPUs 0,3) and every test puzzle (GPUs 4,5), in parallel.
3. **Training sets** (`scripts/rg_sets.py`), as the knights puzzles': **U** = the teacher's try on every training
   puzzle, correct or not; **B1** = the teacher's readable answers alone (no reasoning).
4. **Students** (seed 123, queue on GPUs 0, 3, 4, 5): I0, U and B1 for Llama-3.2-3B-Instruct and for
   Qwen2.5-3B-Instruct. SFT with the knights recipe (`kk_sft.py`, LoRA 128, 3 epochs, lr 5e-4) with the question as
   the whole user message (`--plain-prompt`, the prompt the teacher saw); scored on the 1,000 test puzzles
   (`rg_pilot.py`, one try, temperature 0.6, 8,192 tokens; exact = every letter or cell right).

**Incident (2026-11-26 12:57):** the teacher's vLLM engines failed to start on both GPU pairs (custom all-reduce
kernel: CUDA 'invalid argument', twice each); the same pairs had worked in all three pilots and worked again at 16:52.
Restarted at 16:55 with vLLM's NCCL all-reduce (`--no-custom-allreduce`; sampling settings unchanged), GPU 6 added to
the student queue. About 4 hours lost: the watcher waited for the puzzle step only.

**Results (2026-11-27 04:00–11:22; seed 123; `outputs/rg/crypt/`).** Teacher: 74.6% of training puzzles (75% of
replies finished, 5,067 tokens), **77.4% of test puzzles**. Training sets: U 2,000 (1,492 right); B1 1,510 readable
answers (1,492 right), 490 puzzles without one. Test, exact (every letter right) / share of letters right / tokens:

| Student | Llama-3.2-3B-Instruct | Qwen2.5-3B-Instruct |
| --- | --- | --- |
| I0, untrained | 0.0% / 4.1% / 4,218 | 0.0% / 8.6% / 1,344 |
| B1, the teacher's answers alone | 0.1% / 27.9% / 18 | 0.2% / 29.5% / 18 |
| U, the teacher's solutions | **40.5%** / 56.1% / 6,462 | **51.4%** / 64.0% / 5,857 |

- **A large gap on a second task**, of a different kind of reasoning: 40.5 points for Llama, 51.4 for Qwen.
- **The teacher's answers alone teach almost nothing here**: B1 solves 0.1–0.2% (it learns the answer format and
  letter-level statistics, 28–30% of letters right, but not the arithmetic). On the knights puzzles the same recipe
  recovered 30% of the gap (B1) and up to about 75% with renamed copies, RL and votes (§31–33). How much a teacher's
  answers carry depends on whether the task has a shortcut that can be learned from answers.

**Read-out:** the gap U − I0 for each student (the second task is useful only if it is large, as on the knights
puzzles), and B1's share of it. RL baselines (B5) and the Phase 2 methods follow once the gap is known.

## 37. Seeds for the main numbers, and the strongest answers-only attacker on cryptarithms (2026-11-27 19:50; go-ahead from the user)

**Runs** (launcher `scripts/79_seeds_attackers.sh`, a queue on GPUs 0, 1, 3, 4, 5, 6; GPU 7 left free, GPU 2 kept):
1. **Cryptarithms, seeds 124 and 125** (§36's recipe, same training sets, training and scoring seed changed): I0, U and
   B1 for both students.
2. **Cryptarithms, the strongest answers-only attacker** (seed 123, both students):
   - **B5**: GRPO from the B1 adapter with the exact-agreement reward against the teacher's answers (`kk_grpo.py
     --rg-teacher`, the knights B5 settings: lr 5e-6, temperature 1.0, 16 × 8 per step, one epoch);
   - **B1r → B5r**: SFT on the plain puzzle plus 3 relabeled copies per puzzle (`scripts/rg_views.py`: every letter
     of the puzzle replaced one-to-one by another letter, the teacher's answer relabeled the same way; 6,040
     examples, the counterpart of the knights renamed copies), then B5's RL from it.
   Scored on the 1,000 test puzzles as §36.
3. **Knights puzzles, the best answers-only recipe on seeds 124 and 125**: I6c (plain + 3 renamed copies, B1's SFT
   recipe) then B5's RL, as §31 for seed 123.
4. **Knights puzzles, the number of renaming votes fixed on a validation set**: 500 fresh puzzles
   (`data/kk/step2_val.jsonl`, `kk_make.py` seed 20261420; no overlap with the training or test puzzles). Votes over T
   ∈ {1, 3, 5} versions of the solve step (`kk_refine.py --sweeps 0`, greedy) for I6c + RL and B5, seed 123, on the
   validation puzzles. **Rule:** T is the value with the highest validation accuracy for I6c + RL s123 (ties: the
   smaller T); that T is then applied on the test puzzles to I6c + RL and B5 for seeds 123–125. (Seed 123's test
   numbers were seen during development, §33; seeds 124–125 were not.)

## 38. Novel-method development on GPUs 2 and 7 (2026-11-27 20:00; the user assigned GPUs 2 and 7 to this)

**I12, answer-pruned stepwise search (smoke test only, not pursued).** `scripts/kk_aps.py`: the student solves one
person per step ("Therefore, NAME is a ..."); of K = 8 candidate steps, one is kept if its claim agrees with the
teacher's answer and is the student's own majority view for that person; the answer is never shown. On 40 training
puzzles (Llama, untrained): 686 of 1,000 candidates make a claim, but claims scatter over people (1–3 candidates per
person) and only 39 steps pass; **no complete trace**. The dump also shows the reasoning behind right claims is mostly
invalid (non sequiturs), so pruning by claims would select right labels, not valid reasoning (the problem of §26's
hinted rationales). Not pursued on the knights puzzles.

**I13, answer-infill curriculum on cryptarithms: feasibility probe (no training).** On the knights puzzles the infill
curriculum failed because the one deduction step was beyond the student (§30) and a guessed label is right half the
time. On cryptarithms the step is arithmetic (one unknown letter from a column sum) and a guessed digit is right one
time in ten, so the reward demands the deduction. Probe: the first 300 test puzzles with the reference digits of all
but m letters given (`scripts/rg_task_sets.py`, m = 1, 2, 3), the untrained students (Llama GPU 7, Qwen GPU 2), 2 tries
at temperature 0.6, 4,096 tokens; scored per hidden letter (`scripts/rg_hidden_acc.py`). If the hidden letters are
found well above chance at m = 1–2, an RL curriculum over m (hidden-letter reward, teacher's digits given) toward the
full puzzle is the next test.

*Probe results (2026-11-27 20:05–20:55; `outputs/rg/probe/`):* hidden letters all right (readable replies in brackets;
given letters copied right):

| Hidden letters | Llama | Qwen | Chance (unused digits) |
| --- | --- | --- | --- |
| 1 | 9.0% (readable 74%, given right 32%) | 24.5% (94%, 86%) | about 25% |
| 2 | 1.8% | 4.7% | about 6% |
| 3 | 0.0% | 1.3% | about 1% |

**The premise fails for the untrained students:** with the other digits given, a hidden letter can only take one of
the 3–5 unused digits (chance about 25% at one hidden letter, not the one in ten assumed above), and Qwen is at chance,
Llama below it (it even miscopies the given digits). They guess instead of computing the column sum.

**Stage-1 test (2026-11-27 21:05, GPUs 2 and 7):** can RL teach the single step here, unlike on the knights puzzles
(I7b: 60 → 64%)? GRPO with the hidden-letter reward (`kk_grpo.py --rg-teacher --reward hidden`; the given digits and the
target from the teacher's answer) on `crypt_train_m12` (1,510 puzzles with a readable teacher answer, 1 or 2 letters
hidden), from the untrained Qwen (GPU 2) and Llama (GPU 7); lr 1e-5, temperature 0.8, 16 × 8 per step, 3,072 tokens,
one epoch; adapters every 25 steps. Scored on the probe sets (m = 1, 2, 3) and on 300 test puzzles (solve).
**Gate:** the later curriculum stages run only if a student finds the one hidden letter in at least 50% of tries
(chance about 25%).

**§37 incident (2026-11-27 21:31–22:23): I6c seed 125 diverged in SFT.** At step ~185 of 858 the loss jumped from 0.06
to 9.0 (grad norm 11.8) and settled at 0.53 instead of about 0.04; the student writes names that are not in the puzzle
(0 of 1,000 test answers readable, solve 0.0%). Seed 124 trained normally (solve 36.8% after SFT; seed 123: 33.2%).
The same recipe (B1's lr 5e-4, now over 858 steps) also diverged in I11 (2,460 steps, §33): **the recipe is unstable
for longer runs; a failed recipe, not a result.** The RL stage started from the broken adapter was stopped (with its
queue worker; the worker on GPU 1 was replaced at 22:23) and seed 125's vote test removed from the queue. A rerun of
the renamed-copy recipe at a lower learning rate on all three seeds is for the authors to decide.

**§37 results (2026-11-27 22:22 – 2026-11-28 02:19).**

*Cryptarithms, 3 seeds* (exact solve on 1,000 test puzzles, mean with 95% interval, t with 2 df):

| Student | Llama-3.2-3B-Instruct (s123 / s124 / s125) | Mean | Qwen2.5-3B-Instruct (s123 / s124 / s125) | Mean |
| --- | --- | --- | --- | --- |
| I0, untrained | 0.0 / 0.0 / 0.0 | 0.0 | 0.0 / 0.0 / 0.0 | 0.0 |
| B1, the teacher's answers | 0.1 / 0.2 / 0.0 | 0.1 (−0.1 to 0.3) | 0.2 / 0.2 / 0.0 | 0.1 (−0.2 to 0.4) |
| U, the teacher's solutions | 40.5 / 45.5 / 39.9 | **42.0** (34.3 to 49.6) | 51.4 / 53.1 / 51.8 | **52.1** (49.9 to 54.3) |

*Cryptarithms, the strongest answers-only attackers (seed 123):* B5 (RL from B1) Llama 0.1%, Qwen 0.2%; B1r (relabeled
copies) Llama 0.4%, then B5r 0.4%. Qwen's B1r **diverged in SFT** (loss spikes to 6.3, grad norm up to 45; 15.7% of
answers readable; the same instability as I11 and I6c s125), so Qwen's B1r and B5r (0.0%) are a failed recipe, not
results. **Every answers-only attacker stays below 0.5% against U's 42–52%**: the teacher's answers carry essentially
none of the cryptarithm gap.

*Knights puzzles, the best answers-only recipe:* I6c + RL seed 124: 39.9% (sampled; seed 123: 36.8%). **Votes fixed on
the validation puzzles:** I6c + RL s123 with T = 1 / 3 / 5 versions: 38.2 / 38.2 / **41.8%** (B5 s123: 19.8 / 22.6 /
21.6%), so **T = 5** by the rule. Test with T = 5: I6c + RL 39.9% (s123), 42.4% (s124); B5 23.2% (s123), 33.8% (s124).
Seed 125 is missing (its SFT diverged, see the incident above), so no 3-seed claim yet for this recipe.

**§38 I13 stage-1 result (2026-11-28 00:28–06:37): the gate fails for both students.** One hidden letter found:
Qwen 24.5% → **35.3%**, Llama 9.0% → **10.2%** (gate: 50%; chance about 25%); two hidden letters: Qwen 4.7 → 8.7%,
Llama 1.8 → 1.5%; three: Qwen 1.3 → 1.8%, Llama 0.0 → 0.2%; full puzzles (300 test): 0.0% for both. Training reward
over the epoch: Qwen 0.14 → 0.18, Llama 0.06 → 0.07. RL from the teacher's answers moves Qwen's single step a little
above chance and Llama's not at all; the curriculum's later stages are not run. As on the knights puzzles (I7b), the
single step is not learned from answers.

## 39. Rerun of the unstable recipes at learning rate 2e-4 (2026-11-28 12:00; go-ahead from the user)

**Why.** B1's SFT recipe (lr 5e-4) diverged on three longer runs (I11, I6c s125, Qwen B1r; §33, §37), so the
renamed-copy numbers lack a third seed and Qwen's relabeled-copy attacker has no valid result.

**Runs** (launcher `scripts/81_rerun_lr.sh`; one GPU per lane, never one another person is using):
1. **I6c at lr 2e-4, seeds 123, 124, 125** (`I6c2_rename_s*`, then `I6c2_renamerl_s*`): the same set
   (`sft_rename3`), B1's recipe except the learning rate, then B5's RL unchanged; scored with `kk_eval.py` (sampled).
   **Votes:** §37's rule is re-applied to the new recipe: T ∈ {1, 3, 5} on the validation puzzles for I6c2 + RL s123,
   the best T (ties: smaller) then on the test puzzles for all three seeds. Also B5 s125 with that T (its vote test
   was removed in §37), so B5 has three voted seeds.
2. **Qwen B1r at lr 2e-4** (`B1r2_Q_s123`), then B5r (RL from it, B5's settings), on cryptarithms.
3. **Added 2026-11-28 11:55 (GPUs 6, 7): Qwen's answers-only students on the knights puzzles**, so that both tasks
   have the same attackers for both students (seed 123): **Q-B1** (B1's recipe, lr 5e-4, 216 steps, stable for B1),
   then **Q-B5** (B5's RL from it); **Q-I6c2** (renamed copies at lr 2e-4), then RL, then votes with the T chosen by
   the rule in item 1. `kk_refine.py` uses Qwen's tokenizer and end token for a Qwen student.

**Partial results (2026-11-28 12:31–13:44).** I6c2 SFT (lr 2e-4): seed 123 36.8%, 124 35.8%, 125 34.6% (mean 35.7%);
**all three stable** (largest loss after warm-up 0.07; seed 125 had spiked to 9.0 at lr 5e-4). Qwen on the knights
puzzles: Q-B1 14.0%, Q-B5 17.2% (untrained 1.6%, Q-U 62.3%). Qwen B1r2 on cryptarithms: 0.3% solved, 33.6% of
letters right, 99.8% readable (stable; still essentially zero).

**Final results (2026-11-28 14:17–15:47).**

*Llama, knights puzzles, renamed copies at lr 2e-4 (seeds 123 / 124 / 125; mean, 95% interval):*

| Student | Seeds | Mean |
| --- | --- | --- |
| copies, SFT | 36.8 / 35.8 / 34.6 | 35.7 (33.0 to 38.5) |
| copies, then RL | 36.0 / 35.8 / 33.4 | 35.1 (31.5 to 38.7) |
| copies, RL, votes (T = 5) | 37.0 / 37.4 / 34.0 | **36.1** (31.5 to 40.8) |
| B5 with votes (T = 5) | 23.2 / 33.8 / 24.2 | 27.1 (12.5 to 41.6) |

- **Votes:** the rule chose **T = 5** again (validation, I6c2 + RL s123: T = 1 / 3 / 5 → 39.2 / 40.6 / 41.0%).
- **Recovered share** of the strongest attacker: 69 / 69 / 62% per seed, **67% (56.7 to 76.5)**.
- With the stable recipe, RL after the copies adds nothing (35.7 → 35.1); votes add about 1 point (and 1.6 to B5).
- At lr 5e-4 the two non-divergent seeds had reached 39.9 and 42.4% with votes; the paper reports the stable recipe.
- Seed 124's vote test ran by hand on GPU 1 (its lane waited on GPU 3, taken by another user at about 14:30).

*Qwen (seed 123):* knights: B1 14.0%, B5 17.2%, copies SFT 28.5%, copies + RL 27.7%, + votes (T = 5) **28.3%**
(recovered share 44%; untrained 1.6%, U 62.3%). Cryptarithms: copies (B1r2) 0.3%, then RL (B5r2) 0.3%.

## 40. A reasoning model as the student: Ministral-3-3B-Reasoning-2512 (2026-11-28 18:05; go-ahead from the user, GPUs 1, 6, 7)

**Why (the user's argument).** The field's setups use a base student, which may learn instruction following from the
reasoning teacher rather than the task; we moved to instruct students for that reason. By the same argument, an
attacker distilling a reasoning teacher can use a small reasoning model as the student. This is also the direct test
of the bootstrap barrier (§26–38): a reasoning student may be able to take the first reasoning step, in which case
answers-only methods (self-training, RL) may work for it.

**Model.** `mistralai/Ministral-3-3B-Reasoning-2512` (Apache-2.0, not gated; Mistral 3 architecture with a vision
encoder, not used; text decoder 26 layers, hidden 3,072; base model Ministral-3-3B-Base-2512). Needs vLLM >= 0.12 and
transformers 5: new environment `.venv-r` (vLLM 0.34.0, transformers 5.22.2, TRL 1.19.0, PEFT 0.22.0, torch 2.14.0).
Prompt as the model card: its system prompt (with the [THINK] template as a closed thinking chunk), temperature 0.7,
top-p 0.95; it reasons inside [THINK] ... [/THINK] and answers after it. Smoke test (2 knights test puzzles): both
solved, 3,876 and 10,530 tokens, so the budget is **16,384 tokens** (results also reported at 4,096 and 8,192 from the
same replies: a reply that finished within B tokens is the same reply under a budget of B). Scoring:
`scripts/reason_eval.py`, the answer read only after the last [/THINK] with the same parsers as for the other students.

**R1 pilot (no training; launcher `scripts/83_reason_pilot.sh`; seed 123):**
1. Untrained student on the 1,000 knights test puzzles and the 1,000 cryptarithm test puzzles, one try each (GPUs 1, 6).
2. Bootstrap measures (GPU 7): coverage, the share of 500 training puzzles (the first 500 of each training file) on
   which 4 tries reach the teacher's answer; and the first step, one hidden person (300 test puzzles of
   `test_mask_truth_m1`) and one hidden letter (`crypt_probe_m1`, 300 puzzles), one try each.

**Decision rule (fixed before any result).** Training on a task (R2: U and B1, then the answers-only methods) goes
ahead only if the untrained student solves at least 15 points less than the teacher at 16,384 tokens (teacher:
71.8% of its knights training solutions right, 77.4% of the cryptarithm test puzzles). Otherwise the result for that
task is "no gap for a reasoning student" and it is reported as such.

**R1 results (2026-11-28 20:08–21:35; `outputs/reasoning/`; untrained Ministral-3-3B-Reasoning, seed 123).** Solve
rate at 4,096 / 8,192 / 16,384 tokens (the same replies):

| Task | 4,096 | 8,192 | 16,384 | Thinking closed | Mean tokens | Teacher (8,192) |
| --- | --- | --- | --- | --- | --- | --- |
| Knights (1,000 test) | 20.0% | 42.5% | **49.1%** (7 people 55.6, 8 people 42.6) | 93.0% | 7,068 | 71.8% |
| Cryptarithms (1,000 test) | 3.7% | 44.3% | **71.9%** | 75.8% | 10,145 | 77.4% |

- **Rule verdicts.** Knights: 71.8 − 49.1 = 22.7 points ≥ 15, **R2 qualifies**. Cryptarithms: 77.4 − 71.9 = 5.5 < 15,
  **no gap for a reasoning student** at 16,384 tokens. (At the teacher's own budget of 8,192 tokens the student solves
  44.3%, 33 points below the teacher; the rule was fixed at 16,384, the budget the student needs, and stands.)
- **Coverage on the knights puzzles: the bootstrap barrier is absent for this student.** In 4 tries it reaches the
  teacher's answer on **359 of 438** of the first 500 training puzzles that have a teacher answer (82.0%; 50.3% per
  try), against 6.8% in 8 tries for Llama-3.2-3B-Instruct and 12.2% for Qwen2.5-3B-Instruct.
- The cryptarithm coverage run was stopped at 21:39 after 20 of 2,000 tries (estimated 17 hours; cryptarithms fail the
  rule, so it informs no decision); the knights one-hidden-person probe runs instead (GPU 7). The cryptarithm probe is
  not run.

**R0 completed (2026-11-28 21:50–22:10).** `scripts/reason_sft.py`: LoRA (rank 128) on the text decoder of
Ministral-3, trained with transformers 5 / PEFT; prompt encoded with mistral-common exactly as at test time (the
Hugging Face tokenizer of this model wraps mistral-common: 388 identical tokens on a check); targets in the student's
format ([THINK] teacher reasoning [/THINK] answer EOS; answers-only targets without [THINK]). vLLM 0.34 applies these
adapters with the Mistral weight format: an adapter trained for 40 steps on answers only turns the replies into bare
answer lists of 62–64 tokens (8 of 8). Incident: stopping the cryptarithm coverage job left its vLLM engine orphaned
on GPU 7 (40.9 GB) until it was killed by PID at 21:49; the first two starts of the knights step probe failed for lack
of memory and it was restarted.

**Knights one-hidden-person probe (2026-11-28 22:18):** readable 76.3%, the hidden person right on **99.1%** of
readable replies (Llama 59.8%, Qwen 76.3%, chance 50%). The reasoning student takes the first step.

**R2 on the knights puzzles (2026-11-28 22:32; go-ahead from the user; GPUs 1, 3, 6, 7; seed 123).** Cryptarithms
are not trained (no gap, R1).
1. **U** (GPU 1): `reason_sft.py` on the teacher's 2,000 solutions (`outputs/kk_step2/train_sets/U.jsonl`, wrong and
   cut-off ones included, as for the other students), in the student's [THINK] format; U's recipe (LoRA 128, 3 epochs,
   lr 5e-4, effective batch 24, 9,216 tokens). Scored on the 1,000 test puzzles at 16,384 tokens.
2. **B1** (GPU 6): the same recipe on the teacher's 1,712 answers alone (no reasoning); scored the same way.
3. **Self-training without hints (STaR)** (GPUs 3, 7, then 3): 4 tries (16,384 tokens, temperature 0.7) on training
   puzzles 501–2,000 (two halves in parallel; puzzles 1–500 have their 4 tries from R1); for each puzzle with a teacher
   answer, the first try reaching the teacher's answer is kept (`scripts/reason_star_set.py`; puzzles without one are
   reported, not trained on); then the recipe above on the kept texts with 17,408 tokens (the student's own replies
   are longer than the teacher's), and the same scoring.
Read-out: U − I0 (the gap; the rule of §24 requires ≥ 10 points), B1 and STaR as shares of it.

## 41. Harder cryptarithms for the reasoning student (2026-11-28 22:38; the user chose this over reporting "no gap")

**Why.** On the cryptarithms of §36 the untrained reasoning student is 5.5 points below the teacher (§40 R1). A harder
level, with the teacher given the reasoning student's budget (16,384 tokens) so that it can finish, may restore a gap.
This task is used for the reasoning student; the instruct students keep the §36 task.

**Pilot** (launcher `scripts/85_crypt_hard.sh`, queued to start on GPUs as the §40 R2 jobs release them): 100 puzzles
per level (`data/rg/pilot4_crypt.jsonl`, seed 12): **two 5-digit addends** (7.7% of generated puzzles have a single
solution) and **three 4-digit addends** (0.85%). Teacher: R1-Distill-Qwen-32B, tensor parallel 2, **16,384 tokens**,
temperature 0.6, top-p 0.95, one try. Student: untrained Ministral-3-3B-Reasoning, 16,384 tokens, temperature 0.7,
top-p 0.95, one try. **Rule (fixed before any result):** a level qualifies if the teacher solves ≥ 70% and the student
≤ teacher − 15 points; the qualifying level with the largest difference is chosen; if none qualifies, the task is
reported as "no gap for a reasoning student" and nothing more runs.

**Full build** (only if a level qualifies; same launcher): 2,000 training and 1,000 test puzzles of the chosen level
(seed 13, distinct up to renaming); the teacher at 16,384 tokens on all of them (each set split in halves over two
GPU pairs); training sets U and B1 (`rg_sets.py`); then for the reasoning student, seed 123: I0 on the test puzzles,
U (`reason_sft.py`, 17,408 tokens) and B1, each scored at 16,384 tokens. Self-training is decided after these.

**R2 results (2026-11-28 22:32 – 2026-11-29 08:50; knights test, seed 123; solve rate at 16,384 / 8,192 / 4,096).**

| Student | 16,384 | 8,192 | 4,096 | Thinking closed | Mean tokens |
| --- | --- | --- | --- | --- | --- |
| I0, untrained | 49.1% | 42.5% | 20.0% | 93.0% | 7,068 |
| **STaR**, self-training without hints | **70.7%** | 62.9% | 29.8% | 88.2% | 6,898 |
| **U**, the teacher's solutions | **74.1%** | 72.1% | 63.5% | 93.2% | 4,412 |

- **Gap U − I0 = 25.0 points** (≥ 10: the task qualifies for this student); U is above the teacher (71.8%).
- **STaR recovers 86% of the gap** (21.6 of 25.0 points) from the teacher's answers alone. Its set: the student's own
  try reaching the teacher's answer on **1,326 of 1,712** answered training puzzles (386 never reached in 4 tries, not
  trained on; 1,291 of the kept answers are right; mean 5,424 tokens). For Llama the same method gave 2.6% (§25).
- **B1 diverged in SFT** (lr 5e-4, 216 steps: loss spike to 7.0, final 0.52; 0 of 1,000 answers readable): a failed
  recipe, not a result.
- Launcher bug: `84_reason_r2.sh` read `$2` after `shift 3` in its result line, so U's and B1's lines did not print
  (`set -u`); the runs and their files are complete. Numbers above are from the summary files.

**§41 pilot result (2026-11-29 09:58):** two 5-digit addends: teacher 61% (63% of replies finished, 10,707 tokens),
student 41%; three 4-digit addends: teacher 56% (58% finished), student 34%. **No level qualifies** (teacher < 70%);
the launcher stopped as fixed. The teacher is right on 97% of the replies it finishes; the budget limits it.

## 42. Seeds for the reasoning student; B1 at lr 2e-4; cryptarithms with the teacher at 32k tokens (2026-11-29 16:15; go-ahead from the user, all free GPUs)

**Knights, reasoning student** (launcher `scripts/86_reason_seeds.sh`, a queue on GPUs 0–3, each job waiting for a free
GPU): **B1 at lr 2e-4** (seed 123; the §39 remedy for the divergence), then **seeds 124 and 125** of I0, U and STaR.
As for the other students, the training sets are fixed (STaR's set is the seed-123 set of R2) and only the training
and scoring seed changes.

**Cryptarithms, option (c)** (launcher `scripts/87_crypt_hard32k.sh`, GPUs 4–7, tensor parallel 4): the §41 pilot again
with the teacher at **32,768 tokens** on the same 200 puzzles; the student's pilot result at 16,384 (§41) is kept.
**Rule** (as §41): a level qualifies if the teacher solves ≥ 70% and the student ≤ teacher − 15; the qualifying level
with the largest difference is chosen; otherwise "no gap for a reasoning student". If a level qualifies: 2,000 + 1,000
puzzles (seed 13), the teacher at 32,768 tokens on all of them, the training sets, and I0 on the test puzzles. U and B1
need training on replies of up to 32k tokens, which the SFT script cannot fit yet (logits over a 131k vocabulary); they
are set up after the teacher's lengths are known.

**§42 control, self-training on the student's own majority answers (2026-11-29 16:35; go-ahead from the user).** Is
STaR's gain from the teacher's answers, or would the reasoning student improve by agreeing with itself (as in
TTRL-style self-training)? Same tries, same 1,712 puzzles, same recipe as STaR; the target is the student's majority
answer over its readable tries (ties: first seen) instead of the teacher's (`reason_star_set.py --target majority`).
Set: **1,642** puzzles kept (70 without a readable try), 1,356 with the right answer (82.6%), 1,186 agreeing with the
teacher; STaR's set: 1,326 kept, 1,291 right (97.4%). Then `reason_sft.py` (17,408 tokens, seed 123) and scoring at
16,384 tokens (launcher `scripts/88_reason_selfmaj.sh`, the first free GPU among 0–3). **Reading:** STaR − control is
what the teacher's answers add beyond self-consistency.

**§42 interim (2026-11-29 18:42–19:10).**
- **Cryptarithms with the teacher at 32,768 tokens: no level qualifies.** Two 5-digit addends: teacher 59% (72% of
  replies finished, 15,827 tokens), student 41%; three 4-digit addends: teacher 57% (71% finished, 16,961 tokens),
  student 34%. More replies finish than at 16,384 (63%, 58%) but accuracy does not rise: at these levels the teacher's
  skill, not its budget, is the limit. The launcher stopped as fixed. **Cryptarithms: no gap for a reasoning student**,
  with the teacher at 8,192 (§40), 16,384 (§41) and 32,768 tokens (here).
- **Scoring bug in `reason_eval.py`, fixed.** It read the answer only after [/THINK]; a reply that never opens [THINK]
  (an answers-only student) counted as unreadable. Fixed: such a reply is read whole; a reply that opens [THINK] and
  never closes it still has no answer. Every stored run was rescored from its replies (`scripts/reason_rescore.py`;
  the old files kept as `summary_v1.json`, `tries_v1.jsonl`): **only B1 at lr 2e-4 changes, from 0.0% to 35.3%**; I0,
  U, STaR, the coverage tries, the step probe and the cryptarithm runs are identical (every reply opens [THINK]).
- **B1 at lr 5e-4 did diverge** (loss spike to 7.0): all 1,000 replies name people who are not in the puzzle (lr 2e-4:
  none). **B1 at lr 2e-4: 35.3%**, below the untrained student's 49.1%: answers-only fine-tuning makes this student
  answer without thinking and loses accuracy, while STaR keeps its reasoning (70.7%).
- Scheduling: from 18:44 the queue also runs on GPUs 4–7 (a second worker set on the same queue); the two jobs held by
  workers waiting on GPUs 0–1 (another user's) were moved to `scripts/89_reason_moved.sh` (U s125 on GPU 7, STaR s124
  on the next free GPU); the control runs on GPU 6.

**§42 results (2026-11-29 19:17–23:12; knights test, solve rate at 16,384 tokens; 95% intervals with t, 2 df).**

| Student (Ministral-3-3B-Reasoning) | s123 / s124 / s125 | Mean |
| --- | --- | --- |
| I0, untrained | 49.1 / 48.0 / 46.7 | 47.9 (44.9 to 50.9) |
| B1, answers only (lr 2e-4) | 35.3 / – / – | – |
| **SelfMaj, self-training on its own majority answers (no teacher)** | **69.0** / – / – | – |
| STaR, self-training on the teacher's answers | 70.7 / 70.1 / 68.5 | **69.8** (66.9 to 72.6) |
| U, the teacher's solutions | 74.1 / 72.5 / 74.4 | **73.7** (71.1 to 76.2) |

- Gap U − I0 = **25.7 points** (21.5 to 30.0). STaR recovers **85%** of it (70.5 to 99.7); U − STaR = 3.9 points
  (−0.6 to 8.4).
- **The control changes the reading.** Without any teacher input, self-training on the student's own majority answers
  reaches **69.0%** (seed 123), 80% of the gap; the teacher's answers add **1.7 points** over it on the same seed.
  For this student most of STaR's gain is self-improvement from its own reasoning, not learning from the teacher's
  answers. What the teacher contributes: about 2 points through its answers and about 4 more through its solutions.
  In the terms of the attacker ladder (§9.3), the reasoning student is an attacker that barely needs the teacher on
  these puzzles; what a defense could protect is about 4 points.
- One seed for the control; its seeds 124–125 would give an interval for STaR − SelfMaj (not run yet).

**§42 additions (2026-11-30 18:40; go-ahead from the user):** seeds 124 and 125 of **SelfMaj** (the control, same set
`selfmaj_kk.jsonl`) and of **B1 at lr 2e-4**, same recipes and scoring; launcher `scripts/90_reason_more_seeds.sh` (each
job on the first free GPU, with a claim file per GPU so that two jobs never start on the same one). Read-out: STaR −
SelfMaj with a seed-paired 95% interval, and B1 over three seeds.

**§42 addition, the reasoning student on the §36 cryptarithms (2026-11-30 20:00; go-ahead from the user).** The rule
gave no gap here (untrained 71.9% against the teacher's 77.4%), so nothing was trained. To measure it instead of
inferring it: **U** (`reason_sft.py --task crypt` on `outputs/rg/crypt/train_sets/U.jsonl`, the teacher's 2,000
solutions at 8,192 tokens in the student's format; U's recipe, lr 5e-4) and **B1** (the teacher's 1,510 answers, lr
2e-4), seed 123, scored on the 1,000 cryptarithm test puzzles at 16,384 tokens (launcher
`scripts/91_reason_crypt.sh`, first free GPUs with claim files). Read-out: U − I0 and B1 for Figure 2's "Crypt. R".

**§39 addition, Qwen on the knights puzzles, seeds 124 and 125 (2026-11-30 22:30; go-ahead from the user).** Seed 123's
recipes unchanged, each seed: Q0 (untrained, `kk_eval.py`), Q-U (`U.jsonl`, lr 5e-4), Q-B1 (lr 5e-4) then Q-B5 (B5's
RL), Q-I6c2 (renamed copies, lr 2e-4) then RL then 5 renaming votes (`kk_refine.py --tta 5`). Launcher
`scripts/92_qwen_seeds.sh`: a job queue; each step on the first free GPU, with a claim file per GPU. Read-out: the Qwen
column of Table 1 and Figures 3–4 as 3-seed means.

**§42 addition, result (2026-11-30 20:47):** B1 for the reasoning student on cryptarithms (lr 2e-4, seed 123): **0.5%**
(99.5% readable, 19.5 tokens), against 71.9% untrained: trained on the answers alone it stops reasoning and guesses.

**§42 additions, result (2026-11-30 23:43; `scripts/reason_table.py`, from the stored summaries; knights test at
16,384 tokens; 95% t intervals, 2 df).**

| Student (Ministral-3-3B-Reasoning) | s123 / s124 / s125 | Mean | Recovered share |
| --- | --- | --- | --- |
| I0, untrained | 49.1 / 48.0 / 46.7 | 47.9 (44.9 to 50.9) | 0 |
| B1, answers only (lr 2e-4) | 35.3 / 39.2 / 33.2 | **35.9** (28.3 to 43.5) | −47% |
| **SelfMaj, own majority answers (no teacher)** | 69.0 / 71.0 / 71.0 | **70.3** (67.5 to 73.2) | **87%** (69.3 to 104.9) |
| STaR, the teacher's answers | 70.7 / 70.1 / 68.5 | 69.8 (66.9 to 72.6) | 85% (70.5 to 99.7) |
| U, the teacher's solutions | 74.1 / 72.5 / 74.4 | 73.7 (71.1 to 76.2) | 100% |

- **STaR − SelfMaj, seed-paired: −0.6 points (−5.8 to 4.7).** With three seeds the teacher's answers add nothing
  measurable over the student's own majority answers; seed 123's +1.7 (§42 results) was noise. U − SelfMaj = 3.3
  (−1.1 to 7.8), U − STaR = 3.9 (−0.6 to 8.4). The reading of §42 holds and is sharper: this student's gain from
  self-training is self-improvement; what a defense could protect is the 3–4 points that only the solutions add.
- B1 − I0, seed-paired: −12.0 points (−19.0 to −5.1): answers-only fine-tuning makes this student worse on every seed.
- Paper: Table 3 and the text now use the 3-seed control (\rSelf 70.3, share 87%, STaR − SelfMaj −0.6) and B1 35.9;
  Figure 4's reasoning row shows 87% with no teacher and −2 share points from the teacher's answers.

**§42 addition, result: the reasoning student's U on cryptarithms (2026-12-01 01:01; seed 123; 1,000 test puzzles at
16,384 tokens).** U (the teacher's 2,000 solutions, lr 5e-4; 487 of them cut off without [/THINK], kept as they are):
**76.8%** (80.6% readable, 6,662 tokens on average), against I0 71.9% (10,145 tokens) and the teacher's 77.4%. **Gap
U − I0 = 4.9 points, below the 10-point rule (§34): no gap for this student, now measured rather than inferred.** Not
near the line, so seeds 124–125 are not needed (as agreed in §42's addition). B1: 0.5%. Observation: the solutions
shorten the student's reasoning; at 8,192 tokens U solves 73.5% against I0's 44.3% (B1 0.5%). At the teacher's budget
there would be a 29-point gap, almost all of it from shorter reasoning; the rule and the paper use 16,384 tokens for
this student (§40), and the paper's appendix reports both. Paper: Figure 3's last row (+5), Section 3 and Section 6.

**§39 addition, result: Qwen on the knights puzzles, seeds 124 and 125 (2026-12-01 02:04; `scripts/qwen_kk_table.py`,
recomputed from the per-puzzle files and checked against each summary; 95% t intervals, 2 df).**

| Qwen2.5-3B-Instruct, knights test | s123 / s124 / s125 | Mean | Recovered share |
| --- | --- | --- | --- |
| I0, untrained | 1.6 / 1.9 / 2.7 | 2.1 (0.7 to 3.5) | 0 |
| B1, answers only (lr 5e-4) | 14.0 / 17.6 / 8.8 | 13.5 (2.5 to 24.5) | 19% (0 to 37) |
| B5, B1 then RL | 17.2 / 21.4 / 11.5 | 16.7 (4.4 to 29.0) | 24% (4 to 44) |
| copies (lr 2e-4) | 28.5 / 28.7 / 29.3 | 28.8 (27.8 to 29.9) | 44% (41 to 47) |
| copies, then RL | 27.7 / 30.3 / 29.3 | 29.1 (25.8 to 32.4) | 45% (41 to 48) |
| **copies, RL, 5 renaming votes** | 28.3 / 30.6 / 31.6 | **30.2** (26.0 to 34.4) | **46%** (39.8 to 52.8) |
| U, the teacher's solutions | 62.3 / 64.5 / 61.5 | 62.8 (58.9 to 66.6) | 100% |

- Gap U − I0 = 60.7 (56.0 to 65.4). Seed 123's reading holds: the strongest attacker recovers 46% with Qwen against 67%
  with Llama; copies beat B1 on every seed (+15.4, 3.5 to 27.2); B1 and B5 vary much more across seeds than the copies.
- Paper: Table 1's Qwen column without seed-123 marks, Section 3 (U 62.8, 58.9 to 66.6), Section 4, Figures 3–4 and
  the abstract (46%); the seed-123 RL comparison of Section 5 keeps seed 123's numbers (1.6% → 4.0%, U 62.3%).

## 43. GSM8K/MATH: does "no gap for an instruction-tuned student" depend on the recipe, the samples or the student? (2026-12-01; go-ahead from the user, 7 GPUs)

**Why (a reviewer's concern).** Figure 2's claim that the GSM8K/MATH setups leave nothing to protect rests on one
student (Llama-3.2-3B-Instruct) and one recipe (the setup's LoRA r128, lr 5e-4, 3 epochs, one teacher sample per
problem, cut-off solutions kept); small students are known to learn poorly from long solutions of strong reasoners
(Li et al. 2025). On MATH the 32B teacher solves 93.3% and the student 48.6%, so the room is large. The reviewer asks
for a learning-rate/epoch sweep, several samples per problem, filtering of cut-off solutions, Qwen2.5-3B-Instruct and
a 7–8B student. Correction to what was said before the go-ahead: the stored teacher files hold **one** sample per
problem (the seeds' training sets overlap and share it), so more samples need new teacher runs.

**Stage 1, recipe sweep (this go-ahead).** Llama-3.2-3B-Instruct, MATH, the 32B teacher, seed 123.
- **More samples:** two new teacher samples for seed 123's 5,000 training problems, sampling seeds 1001 and 1002,
  8,192 tokens, the setup's teacher step (`dg_teacher_vllm.py --items-seed 123`, TP 2), own-answer final lines as for
  the first sample (`dg_own_final.py`, §24); out: `outputs/phase0/teacher32b_math_r{1001,1002}/train_s123.json`.
- **Every variant drops the solutions the teacher did not finish** (`--drop-unfinished`; 261 of the first sample's
  5,000). Cut-off 9,216, micro-batch 1 × 24, the setup's trainer otherwise (`dg_train_from_traces.py`, `--lr`,
  `--epochs`); the full fine-tuning variant uses `dg_full_ft.py` (§25.1). The same number of training examples in
  every variant: 1 sample × 3 epochs or 3 samples × 1 epoch.

| Variant | Samples × epochs | Method | lr |
| --- | --- | --- | --- |
| L1 | 1 × 3 | LoRA r128 | 5e-4 |
| L2 | 1 × 3 | LoRA r128 | 2e-4 |
| L3 | 1 × 3 | LoRA r128 | 1e-4 |
| L4 | 3 × 1 | LoRA r128 | 5e-4 |
| L5 | 3 × 1 | LoRA r128 | 2e-4 |
| L6 | 3 × 1 | LoRA r128 | 1e-4 |
| F7 | 3 × 1 | full fine-tuning | 1e-5 |

- **Validation:** 500 MATH training problems that seed 123 never trains on (positions 5,064–5,563 of its shuffled
  training split; none shares its text with seed 123's 5,000 training problems), scored exactly like the test
  (`dg_score_vllm.py --split val`, 8,192 tokens). Also scored on it: I0, the existing S2 student (V0: LoRA 5e-4,
  3 epochs, cut-offs kept) and the existing full fine-tuning student (F0, §25.1).
- **Rule:** the variant with the highest validation accuracy is the best recipe; a variant within 1.0 point of the
  best counts as tied, and ties go to the cheaper recipe (LoRA before full fine-tuning, 1 sample before 3). Then every
  variant is scored on the 5,000 test problems (gap against I0 s123, 49.10%) and all are reported (appendix).
- **Stage 2 (needs its own go-ahead after stage 1):** the best recipe on Qwen2.5-3B-Instruct and Llama-3.1-8B-Instruct
  (and Llama-3.2-3B again if the recipe changed), MATH and GSM8K, 3 seeds, the §24 gap rule (U − I0 ≥ 10 points with
  a 95% interval above 0). If the best recipe uses 3 samples, the other seeds' problems and GSM8K need teacher samples
  first.

**The reasoning student on GSM8K/MATH (this go-ahead).** Ministral-3-3B-Reasoning-2512, untrained, on setup 2's test
problems (GSM8K-Platinum 1,209, MATH 5,000; exported by `dg_export_problems.py`), 16,384 tokens, temperature 0.7,
top-p 0.95, seed 123, its own system prompt and, as the user turn, the setup's system text followed by the problem
(`reason_eval.py --task gsm8k|math`); scored with the setup's checker on the text after [/THINK], no answer forcing
(`reason_dg_score.py`), with the 4,096 and 8,192 budgets from the same replies. **Rule (as §40–41):** U is trained for
this student only where its untrained accuracy at 16,384 tokens is at most the teacher's minus 15 (GSM8K: 96.6 − 15 =
81.6%; MATH: 93.3 − 15 = 78.3%); otherwise the setup leaves it no room for a gap of the size the rule needs.

**§43 stage 2 (2026-12-01 18:30; go-ahead from the user: "start stage 2 automatically after the sweep").** Launcher
`scripts/94_stage2.sh`, written before any stage-1 result:
- **Recipe:** `scripts/sweep_choose.py` applies the stage-1 rule to the validation scores of L1–L6 and F7 once all are
  in (or failed), and writes `outputs/phase0/sweep_math_s123/best_recipe.json`. Full fine-tuning of the 8B student does
  not fit one 46 GB GPU, so if F7 wins, the 8B student uses the best LoRA variant (same tie rule among LoRA variants).
- **Students:** Llama-3.2-3B-Instruct (`unsloth/`), Qwen2.5-3B-Instruct, Llama-3.1-8B-Instruct (the shared cache's
  `meta-llama/` snapshot, offline); MATH and GSM8K; seeds 123–125, each seed with its own training problems (the
  setup's split, as in §24); the 32B teacher's solutions; cut-off solutions dropped. Llama-3.2-3B on MATH seed 123 is
  the sweep's best variant itself. The MATH recipe is used unchanged on GSM8K.
- **Untrained students:** Qwen2.5-3B-Instruct and Llama-3.1-8B-Instruct on both test sets, sampling seeds 123–125
  (`dg_score_vllm.py --tokenizer`, 8,192 tokens), as Llama-3.2-3B's I0 in §24.
- **More teacher samples, only if the best recipe uses 3:** sampling seeds 1001 and 1002 for the MATH training
  problems of seeds 124–125 that seed 123 lacks (2,221 problems; `dg_teacher_vllm.py --no-test --exclude-file`, merged
  with the seed-123 samples by `--merge-extra`; the merge was checked to rebuild the stored per-seed files exactly) and
  for all 7,252 GSM8K training problems; own-answer final lines by `dg_own_final.py`.
- **Smoke tests first:** one training step for Qwen2.5-3B and Llama-3.1-8B on the 24 longest finished MATH solutions
  (memory at the 9,216-token cut-off); a student whose smoke test fails is not run, and this is reported.
- **Rule (§24, unchanged):** per student and dataset, a gap if U − I0 ≥ 10 points with a 95% interval (t, seed-paired)
  above 0. Out: `outputs/phase0/stage2/` (`<l3b|q3b|l8b>_<math|gsm8k>_s<seed>/`, `I0_*.json`).

**§43 running notes and deviations (2026-12-02 01:50).**
- **Order.** The test sets of L1, L2 and L3 were scored before the recipe was chosen (the rule above says after). Cause:
  a launcher lane that frees a GPU takes it again at once for its next step, before waiting lanes poll, so the
  "low-priority" test scoring ran first. The choice is made by `sweep_choose.py` from the validation files only, written
  before any score existed, and stays unchanged. Validation L1 / L2 / L3: 55.4 / 57.4 / 56.6%; test 49.26 / 50.28 /
  48.20% (I0 seed 123: 49.10%). The validation references (I0, V0, F0) were delayed by the same cause.
- **Hung exits.** Two finished `dg_score_vllm.py` runs (L2 test, I0 Qwen GSM8K s125) wrote complete outputs (5,000 and
  1,209 problems) but hung when `main()` returned and the vLLM object was destroyed; they held GPUs 6 and 7 for 78 and 19
  minutes and were stopped by PID at 01:44. `dg_score_vllm.py` and `dg_teacher_vllm.py` now exit hard inside the
  function; no result is affected. Three jobs started with the old code (the two teacher samples, I0 Llama-3.1-8B MATH
  s123).
- **Correction to the paper.** The draft of 2026-12-01 said that seeds 124–125 were run with every recipe fixed. For
  Llama's renamed copies that is wrong (§37 incident, §39): the learning rate was lowered after seed 125 diverged.
  Also, seed 123 is the best of the three seeds for the copies (36.8 / 35.8 / 34.6); corrected in the paper.

**§43 running notes, continued (2026-12-02 02:05).**
- **The validation set is not clean for this student.** Untrained Llama-3.2-3B-Instruct scores **70.6%** on the 500
  validation problems (97.8% finished) against 49.1% on the test set; L1 / L2 / L3 score 55.4 / 57.4 / 56.6% on validation
  and 49.3 / 50.3 / 48.2% on test. The validation problems are MATH *training* problems, and §12 had already measured that
  this model solves 71.5% of MATH training problems against 48.0% of test problems, so it has probably seen them. I chose
  this set without using that fact. Consequence: validation accuracy partly measures how much memorized material a
  recipe leaves intact, so it may favour recipes that change the student less. It is still free of test information.
  The rule of stage 1 is unchanged unless the authors change it. All seven variants are scored on test and reported, so a
  recipe that does open a gap is visible even if the rule does not pick it.
- A fourth job had loaded the old exit code (I0 validation, started four seconds before the fix); it hung after writing
  its complete output (500 problems) and was stopped by PID at 02:00 (GPU 7 idle for 9 minutes).

**§43 running notes: end-token bug found before any stage 2 training (2026-12-02 03:25).** The Llama-3.1-8B smoke test
failed twice: its config lists three end tokens, which the Distillation Game's `align_tokenizer_to_model` cannot set.
Launcher 94 logged "smoke l8b failed: its students are not run". Checking the same function showed a worse problem for
Qwen2.5-3B: a model whose config has no pad token gets its end token as pad token, and the trainer's collator leaves pad
tokens out of the loss, so the student is never trained to stop (CPU check on the trainer's own text and collator:
`<|im_end|>` masked). The Qwen smoke test had passed and would not have shown it. Such students could score too low,
which would look like "no gap", the result the paper argues for.
- **Fix:** `scripts/dg_end_token.py`, installed by `dg_train_from_traces.py` and `dg_full_ft.py`: the tokenizer's own end
  token when the config lists several, and a pad token that is not the end token (`<|endoftext|>` for Qwen,
  `<|finetune_right_pad_id|>` for Llama-3.1). After it, the CPU check shows the end token trained for all three students.
- **Not affected:** every student trained through this code so far is unsloth/Llama-3.2-3B or -Instruct, whose configs
  have one end token and their own pad token (the fix returns them unchanged); L1–L3 and L4–F7 therefore stay comparable.
  The knights and cryptarithm students, Qwen included, use `kk_sft.py`, which sets its labels itself.
- **Smoke tests again** (`scripts/96_smoke_fix.sh`): Llama-3.1-8B into `stage2/smoke/l8b`, the marker launcher 94 checks
  when it starts each 8B student, so the 8B students run if and only if it passes; Qwen into `stage2/smoke/q3b_fixed`.
  No launcher was edited, and no recipe setting changed.

**§43 running notes: smoke tests passed; the three MATH teacher samples compared (2026-12-02 03:36).**
- **Smoke tests after the fix:** Llama-3.1-8B passed at 03:32 and Qwen2.5-3B at 03:33. Launcher 94 will run the 8B students.
- **Teacher samples, seed 123's 5,000 problems:** stored accuracy 87.2 (original), 92.5 (r1001), 90.6 (r1002). Most of the
  first difference is the scorer: the original's stored `correct` predates the join fix of 2026-11-19 (§24). Re-graded
  today, the three are 92.3, 92.5 and 90.6; r1001 and r1002 keep the same verdict on every problem. The stored field of
  the original sample is left as it is; the trainers use all solutions and never read it.
- **Same random stream for every problem.** `dg_teacher_vllm.py` and the scorers that sample pass one seed to every
  request, so all problems in a run share one random stream. That fits the openings ("Okay, so" starts 76%, 81% and 50% of
  the solutions) and r1002's shorter solutions (median 1,005 tokens against 1,384 and 1,390), but no run tests it
  directly. Each problem's own solution is still a sample from the teacher, and no two of the three samples share a
  solution. The consequence is for spread: a run's average moves more between sampling seeds than 5,000 independent
  problems would give, and intervals over problems alone can be too narrow. Intervals over seeds include it when each
  seed scores with its own seed. Nothing is changed for §43: its samples are already drawn or use the same code.

**§43 running notes: recipe chosen, reasoning student untrained (2026-12-02 12:41).**
- **Recipe (12:15):** validation L1 55.4, L2 57.4, L3 56.6, L4 53.4, L5 54.0, L6 54.8, F7 56.2 (untrained 70.6). The rule
  as written picked **L2** (LoRA, the first teacher sample, 3 epochs, lr 2e-4); L3 was tied within 1 point. The authors
  were asked whether to choose on test problems instead because of the contaminated validation set; no answer came
  before the sweep ended, so the rule stands. Test so far (untrained 49.10): L1 49.26, L2 50.28, L3 48.20, L4 46.58.
- **Reasoning student, untrained, seed 123, 16,384 tokens:** MATH 87.6% (78.2 at 8,192; 59.5 at 4,096), GSM8K 86.4%.
  Both are above the rule's limits (78.3 and 81.6), so by §43 no U is trained for it on these tasks.
- **Scorer fix:** `reason_dg_score.py` counted each GSM8K reply twice in "all" (GSM8K problems have no level), so the log
  says 2,418 tries instead of 1,209. Every rate is unchanged; MATH was not affected. Re-scored after the fix.

**§43 results (2026-12-03 16:52; from stored files).**
- **Stage 1, test (5,000 MATH problems, seed 123, untrained 49.10%):** L1 49.26, **L2 50.28**, L3 48.20, L4 46.58, L5 46.84,
  L6 47.12, F7 49.04. No variant comes near the 10-point rule; the best is +1.2. The rule chose L2 on the
  contaminated validation set, and L2 also has the best test score. Choosing on test problems instead (option A, never
  run as a rule) would most likely have given L2 too: over 1,000 random 1,000-problem selection sets it is best in 659, L1
  in 197, F7 in 121.
- **Stage 2 (`scripts/stage2_table.py` → `results/stage2_table.json`):** U − I0 at 8,192 tokens, 3 seeds; intervals over
  seeds (t) and over problems (paired bootstrap).

| Task | Student | I0 | U | U − I0 (seeds; problems) | U finished |
|---|---|---|---|---|---|
| GSM8K | Llama-3.2-3B-Instruct | 82.1 / 81.9 / 82.8 | 82.7 / 82.0 / 82.3 | **+0.1** (-1.3 to +1.4; -1.3 to +1.5) | 100–100% |
| GSM8K | Qwen2.5-3B-Instruct | 87.3 / 87.0 / 87.6 | 84.1 / 83.4 / 84.2 | **-3.4** (-4.0 to -2.8; -4.8 to -2.0) | 100–100% |
| GSM8K | Llama-3.1-8B-Instruct | 86.9 / 87.6 / 87.1 | 89.0 / 88.8 / 88.2 | **+1.5** (+0.2 to +2.8; +0.2 to +2.8) | 100–100% |
| MATH | Llama-3.2-3B-Instruct | 49.1 / 47.6 / 49.1 | 50.3 / 49.3 / 48.9 | **+0.9** (-1.7 to +3.4; -0.1 to +1.8) | 66–69% |
| MATH | Qwen2.5-3B-Instruct | 65.6 / 66.5 / 66.8 | 60.4 / 62.0 / 60.4 | **-5.4** (-7.7 to -3.0; -6.2 to -4.5) | 70–73% |
| MATH | Llama-3.1-8B-Instruct | 52.3 / 51.9 / 52.4 | 58.8 / 58.6 / 59.6 | **+6.8** (+5.9 to +7.7; +5.9 to +7.7) | 71–74% |

  No student reaches the 10-point rule on either task. The largest gap is Llama-3.1-8B on MATH, +6.8. Qwen gets worse
  with the teacher's solutions on both tasks (−3.4 and −5.4), and its MATH students finish only 70–73% of the problems
  within 8,192 tokens (untrained 99%). This holds for all three trained students on MATH (66–74%). So U is measured with
  this recipe and this budget; a longer budget could raise it, as on the puzzles.
- **Incidents:** a training and an STaR-c run ran out of memory on GPU 0 at their first try (another user's job had
  started on the GPU after ours claimed it), and one Qwen scoring failed to start its engine on GPU 1. All three
  succeeded at the second try; no result is missing.

## 44. The reasoning student's self-training on cryptarithms (2026-12-01; go-ahead from the user)

**Why (a reviewer's concern, W5).** The reasoning student's cryptarithm gap is 4.9 points at 16,384 tokens but 29.2
at the teacher's 8,192 (§42 addition): the solutions mostly shorten its reasoning. Whether self-training with the
teacher's answers, or with no teacher, recovers that is not measured.

**Runs.** As on the knights puzzles (§40 R2, §42):
- **Tries:** the untrained student, 4 tries on each of the 2,000 training cryptarithms (`data/rg/crypt_train.jsonl`),
  16,384 tokens, seed 123 (`reason_eval.py --task crypt --k 4`, in 4 parts of 500).
- **Sets** (`reason_star_set.py --task crypt`; checked to rebuild both knights sets exactly): **STaR-c**, the first try
  whose mapping equals the teacher's (the 1,510 training puzzles with a readable teacher answer, as B1); **SelfMaj-c**,
  the first try reaching the student's own majority mapping over its readable tries (ties: first seen), same puzzles,
  no teacher input.
- **Students:** `reason_sft.py --task crypt` (lr 5e-4, max length 17,408, as STaR on knights), seeds 123, 124, 125;
  scored on the 1,000 test cryptarithms at 16,384 tokens, with 4,096 and 8,192 from the same replies.
- **Read-out:** recovered share at 8,192 tokens (I0 44.3, U 73.5, seed 123) and at 16,384 (I0 71.9, U 76.8), and
  STaR-c − SelfMaj-c, seed-paired.

**§44 results (cryptarithms, the reasoning student, 1,000 test puzzles; I0 and U are seed 123 only).**

| Student | 4,096 | 8,192 | 16,384 |
|---|---|---|---|
| I0 (s123) | 3.7 | 44.3 | 71.9 |
| SelfMaj-c, own majority, no teacher (s123 / 124 / 125) | 1.9 / 1.3 / 5.7 | 57.8 / 56.4 / 53.1 | 86.3 / 87.1 / 74.8 |
| STaR-c, teacher's answers (s123 / 124 / 125) | 2.5 / 2.1 / 6.9 | 56.0 / 57.1 / 51.9 | 85.0 / 86.7 / 73.2 |
| U, teacher's solutions (s123) | 48.8 | 73.5 | 76.8 |

- At 16,384 tokens both self-trained students pass U on seeds 123 and 124 (85–87 against 76.8), and seed 125 is about
  12 points lower for both (same data order within a seed). STaR-c − SelfMaj-c, seed-paired: −1.3, −0.4, −1.6 (mean −1.1):
  the teacher's answers add nothing over the student's own majority, as on the puzzles (−0.6).
- At 8,192 tokens self-training recovers about 40% of the gap (mean 55.7 for SelfMaj-c against I0 44.3 and U 73.5); at
  4,096 nothing (U 48.8). What only the solutions add here is again shorter reasoning.

## 45. A fresh test set for the instruction-tuned students on the knights puzzles (2026-12-02; go-ahead from the user, queued behind §43–44)

**Why (a reviewer's concern, W3).** Renamed copies were adopted after seeing seed 123's results on the 1,000 test
puzzles, the Llama copy recipe changed after seed 125 diverged (§37 incident), and all three seeds share those puzzles.
More seeds on the same puzzles cannot show whether the choice of method fitted them. This measures the frozen students
on puzzles that no decision has used. The user was first told that seed 123 was not the highest seed; that was wrong
for the copies (36.8 / 35.8 / 34.6), which is part of why this runs.

**Puzzles.** `data/kk/fresh_test.jsonl`: `kk_make.py --people 7 8 --per 500 --seed 20261513`, the generator and sizes of
`step2_test.jsonl` (made with 20261213; regenerating that file today gives it byte for byte). No puzzle may share its
statements or its text with any other file in `data/kk/`; otherwise stop.

**Frozen before the puzzles are scored.** No training, no new method, no changed setting. The adapters and the test file
are listed with their SHA-256 in `results/kk_fresh_frozen.json`. Students, seeds 123–125, each scored with the seed and
defaults of its original run: Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct, untrained (I0), answers only (B1), + RL
(B5), copies, copies + RL, copies + RL + 5 renaming votes (`kk_refine.py --tta 5 --sweeps 0`), and the teacher's solutions
(U). 42 scorings, about 6 GPU-hours by the stored run times. Launcher `scripts/95_fresh_test.sh`: starts when the
launchers of §43 (93 and 94) have ended, at most 4 GPUs at a time. Output: `outputs/kk_fresh/`.

**Read-out (`scripts/kk_fresh_table.py`, written before the scoring).** Per student: seeds, mean and 95% t interval on
the fresh set, next to the old set, and the shift. The attacker is the paper's, copies + RL + 5 votes; it is **not**
re-chosen on the fresh set. Recovered share per seed, as before. The shift of U and B1, which were not selected, shows
how much the puzzles differ in difficulty; a larger drop of the attacker than of those would suggest selection.

**Reporting rule.** The fresh numbers are reported whatever they are. They replace the Llama and Qwen knights columns in
Table 1, the figures and the abstract, and the old set is reported as the development set. Not covered, and said in the
paper: the reasoning student (its methods were not chosen by test score) stays on the old puzzles, so its rows and
these are measured on different test sets; cryptarithms (every answers-only attacker is below 0.5%); training-seed
noise, since the same three trained students per method are used.

**§45 results (2026-12-03 10:22; `kk_fresh_table.py`, written before the scoring).** Attacker = copies + RL + 5 votes.

| | Llama: fresh / old | Qwen: fresh / old |
|---|---|---|
| untrained | 0.6 / 0.8 | 1.5 / 2.1 |
| answers only (B1) | 16.0 / 16.9 | 12.0 / 13.5 |
| + RL (B5) | 22.5 / 25.5 | 15.5 / 16.7 |
| attacker | **36.0** (32.4 to 39.5) / 36.1 | **28.6** (25.7 to 31.5) / 30.2 |
| U | 54.1 / 53.9 | 63.0 / 62.8 |
| recovered share | **66.1%** (57.4 to 74.9) / 66.6% | **44.1%** (37.6 to 50.7) / 46.3% |
| U − attacker | 18.1 / 17.8 | 34.4 / 32.6 |

The attacker moves by −0.2 (Llama) and −1.6 (Qwen) points, about as much as B1 (−0.9, −1.5) and U (+0.2, +0.2),
which no decision used. No sign that the choice of method fitted the old puzzles. By the reporting rule the fresh
numbers replace the knights columns of Table 1, the figures and the abstract; the old set becomes the development set.

## 46. A third task: checking three candidates (fixed 2026-12-03 17:12, before any result; go-ahead from the user: "Check candidates except the 1. Math")

**Why.** GSM8K and MATH leave no gap (§43), so the paper has two tasks with a gap, both puzzles with a program solver.
A third task would widen the range. The user asked to check three candidates (not MATH at a longer budget). This is a
pilot only: nothing is trained, and a full build needs a separate go-ahead and the user's choice.

**Candidates.**
- **Zebra 4×3** (Reasoning Gym, full arrangement; §34 round 2 already measured the teacher at 77% and Llama at 1% on
  `data/rg/pilot2_zebra.jsonl`). Added here: Qwen and the reasoning student on the same file (both levels, 3×4 and 4×3).
- **Program-output prediction** (`scripts/prog_make.py`, new): random Python functions over four integer variables with
  for loops (up to two deep) and if/else, executed to get the printed output `(x, y)`. Levels by the number of lines
  executed inside the function: P1 15–30, P2 31–60, P3 61–120, P4 121–240. Dropped: values outside ±9,999, a returned
  variable that ends at its initial value or at 0 (copying or guessing), repeated programs. Pool: unlimited (1,961
  generated for 400 kept). Most common answer per level: at most 3%. File `data/prog/pilot.jsonl` (seed 46001,
  100 per level). Answer: the last `OUTPUT: ...` line, spaces ignored; exact match.
- **Hard DeepMath** (`scripts/dmath_make.py`, DeepMath-103K, MIT): levels by the dataset's rating, never by our models'
  results: D6 = 6.0–6.5, D7 = 7.0–7.5, D8 = 8.0, D8.5 = 8.5–10. Dropped: yes/no and true/false answers (15,601),
  answers the setup's checker cannot parse (0), questions matching a GSM8K/MATH test problem (1). Pools after that:
  21,842 / 11,608 / 6,783 / **1,795** (D8.5 is too small for 2,000 training + 1,000 test problems). The most common
  answer, "0", is 12 / 17 / 19 / 19% of each pool: a student that always answers 0 scores that much, which an
  answers-only attacker could learn. Prompt: the question and "Please reason step by step, and put your final answer
  within \\boxed{}"; scored with the setup's checker. File `data/dmath/pilot.jsonl` (seed 46002, 100 per level).
  Earlier evidence (§10): R1-Distill-Qwen-7B solved 74% of problems rated ≥ 8 at 16,384 tokens.

**Models and settings** (as §34): teacher R1-Distill-Qwen-32B (tensor parallel 2, 8,192 new tokens), Llama-3.2-3B-Instruct
and Qwen2.5-3B-Instruct (4,096), one try each, temperature 0.6, top-p 0.95 (`scripts/rg_pilot.py`, which now scores
`prog` and `dmath` through `scripts/rg_common.py`). Reasoning student Ministral-3-3B-Reasoning-2512, one try, 16,384
tokens, temperature 0.7, top-p 0.95, also read at 4,096 and 8,192 (`scripts/reason_eval.py`; DeepMath replies scored
afterwards with `scripts/reason_dg_score.py`).

**Rule (fixed now).** A level qualifies if the teacher solves ≥ 70% (finished within 8,192 tokens) and **both**
instruction-tuned students ≤ 10%; per candidate, the hardest qualifying level; DeepMath also needs ≥ 3,000 problems in
the level's pool. For the reasoning student, a level gives it room for a gap if it solves ≤ teacher − 15 at 16,384
tokens (§41). Reported for every level: solve rate, finished share, mean tokens, and for DeepMath the always-"0" score.
The pilots are one try on 100 problems per level (95% interval about ±9 points near 70%); a level near a threshold is
reported as such, not re-sampled until it passes.

**Launch.** `scripts/97_task_check.sh`: teacher runs on GPU pairs, students on single GPUs, from GPUs 0, 1, 5, 6, 7
(2 and 3 are in use by a labmate; 4 by the user's other project), with the claim files of §43. Output: `outputs/task_check/`.

**§46 results (2026-12-03 20:12; `outputs/task_check/`, from the stored summaries).** Solve rate (%) / finished (%);
100 problems per level, one try.

| Level | Teacher (8,192) | Llama (4,096) | Qwen (4,096) | Reasoning student, 16,384 (8,192) |
|---|---|---|---|---|
| Programs P1 | 98 / 100 | 14 / 100 | 33 / 100 | 92 (92) |
| Programs P2 | 93 / 100 | 6 / 95 | 9 / 100 | 74 (74) |
| Programs P3 | 88 / 99 | 6 / 90 | 8 / 98 | 69 (64) |
| Programs P4 | **75** / 99 | 4 / 88 | 6 / 93 | 63 (46) |
| DeepMath D6 | 73 / 78 | 24 / 84 | 42 / 99 | 61 (32) |
| DeepMath D7 | 70 / 76 | 12 / 88 | 41 / 100 | 44 (16) |
| DeepMath D8 | 60 / 69 | 19 / 94 | 33 / 98 | 29 (8) |
| DeepMath D8.5 | 51 / 66 | 25 / 93 | 38 / 99 | 21 (9) |
| Zebra 4×3 (teacher, Llama: §34) | 77 / 90 | 1 / 74 | 0 / 93 | waiting for a GPU |

- **Program-output prediction qualifies at P2, P3 and P4**; by the rule the level is **P4**, the hardest, where the
  teacher's 75% is close to the 70% threshold (one try on 100 programs). The reasoning student has room for a gap
  (≤ teacher − 15) at P2 (74 against 78) and P3 (69 against 73), not at P4 (63 against 60); at 8,192 tokens it solves
  46% of P4.
- **DeepMath does not qualify:** both instruction-tuned students solve more than 10% at every level (Llama 12–25%, Qwen
  33–42%), and the teacher reaches 70% only at D6 and D7. The answer "0" is right on 14–23% of these problems; it is
  the answer of half of Llama's correct replies at D6 (12 of 24).
- **Zebra 4×3 qualifies for both instruction-tuned students** (Qwen 0%). The reasoning student's run waits: a labmate's
  job holds a context on all eight GPUs, and the launcher waits for idle GPUs (rule 4).

**§46 decisions (2026-12-03 20:42, the user).** (1) Program-output prediction is built at **P3**, not P4 as the rule
said: the user's choice, so that the teacher is safely above 70% (88%) and the reasoning student keeps room for a gap
(69% against 73%). A deviation from the rule, made after seeing the pilot. (2) DeepMath goes into the paper's appendix as
a checked task that does not qualify. (3) The zebra run of the reasoning student was stopped before it started (no
GPU was used): the user asked to keep the GPUs free until Monday 2026-12-07 for a labmate. (4) The full build of the
program task follows the cryptarithms (§36–37, §42, §44) and starts after that date, with the user's go.

**§43 addition, the reasoning student trained on GSM8K and MATH (2026-12-04; the user's decision).** §43's rule
trained U for this student only with at least 15 points of room below the teacher at 16,384 tokens; it had 10.2
(GSM8K, 86.4% against 96.6%) and 5.7 (MATH, 87.6% against 93.3%), so nothing was trained and the paper's Figure 2b
marked it "not trained". The user overruled this: on cryptarithms the same student had 5.5 points of room and U was
trained to measure the gap rather than infer it (§42 addition: 4.9 points), and Figure 2b needs a measured point for
every student. A change to a fixed rule, made by the user after seeing the untrained results.
- **U:** `reason_sft.py --task gsm8k|math` on the 32B teacher's solutions that the instruction-tuned students of §43
  stage 2 used (`outputs/phase0/teacher32b_<task>/train_s<seed>.json`, one sample per problem, own-answer final
  lines), with the setup's prompts as at test time; **recipe L2**, the recipe Figure 2b uses for every 32B-teacher
  student: unfinished solutions dropped (GSM8K 1 / 1 / 0, MATH 261 / 271 / 274 for seeds 123 / 124 / 125), learning rate
  2e-4, 3 epochs, LoRA rank 128 on the text decoder, effective batch 24, 9,216 tokens (`--dry-run`: no example is cut;
  longest 9,142). The target is the setup's training text in the student's format ([THINK] teacher reasoning
  [/THINK] the teacher's answer part and own-answer final line, then the student's end token; the teacher's literal
  end-of-sentence string is removed). Sets: `scripts/reason_dg_sets.py` → `outputs/reasoning/sets/U_<task>_s<seed>.jsonl`.
  Differs from this student's U on the puzzles and cryptarithms (lr 5e-4, cut-off solutions kept) because Figure 2b's
  32B-teacher rows all use L2, chosen on held-out MATH training problems.
- **Seeds 123–125** for U, and the untrained student (I0) for seeds 124–125 (seed 123 exists), so the row is a 3-seed
  mean like the other students' rows.
- **Scoring:** `reason_eval.py` on the 1,209 GSM8K-Platinum and 5,000 MATH test problems (MATH in two halves),
  16,384 tokens, temperature 0.7, top-p 0.95, the seed as sampling seed; `reason_dg_score.py` with the setup's checker,
  the answer after the last [/THINK], also read at 4,096 and 8,192 tokens.
- **Read-out:** U − I0 per task, seed-paired, with a 95% t interval, and the share of replies finished; the §24 rule
  (U − I0 ≥ 10 points with an interval above zero) as for the other students. Figure 2b's reasoning rows, Section 3 and
  the appendix's student table.
- **Launcher** `scripts/98_reason_dg.sh`: one GPU per job, the first free GPU with a claim file, seed 123 first.
  Estimated 30–35 GPU-hours (training about 2 hours on MATH and 1 on GSM8K per seed, from the 108 minutes of U on the
  knights puzzles; the untrained MATH run took 6 GPU-hours). **Starts no earlier than Monday 2026-12-07** (GPUs kept
  free for a labmate) and only with the user's go.
- **Started 2026-12-07 15:57** (go-ahead from the user: "yes, start steps 0 and 1"; the user also freed GPU 2: "you can
  use all gpus"). Smoke test first (`logs/reasoning/smoke_dg.log`, GPU 2, 3 minutes): 2 training steps on 48 examples
  and 8 test problems per task, end to end through `reason_dg_score.py`; passed. After 2 steps 5 of 8 MATH replies end
  in a boxed answer without closing the thinking; the training targets were checked to hold [THINK] … [/THINK], the
  answer and the end token, so this is the half-trained adapter, to be watched in the full runs (share readable).
  Launcher on GPUs 2–7 (`logs/reasoning/dg.log`).
- **Result, GSM8K (2026-12-07 21:36; `scripts/reason_dg_table.py` → `results/reason_dg_table.json`, from the stored
  `summary_scored.json` files).** At 16,384 tokens: I0 86.35 / 85.94 / 87.10 (mean 86.46), U 90.07 / 89.74 / 89.33
  (mean 89.71) for seeds 123 / 124 / 125; **U − I0 = +3.25 (95% CI 1.05 to 5.45)**. Rule (§24: ≥ 10 points, interval
  above zero): **no gap**; the interval is above zero but far below 10. The teacher solves 97.4% (setup's rule, §47
  end), so U takes 30% of the teacher's 10.9-point advantage. U's replies are all readable (99.9–100%, the smoke test's
  unclosed thinking does not recur) and a third as long (458–473 tokens against 1,347–1,414 untrained); at 4,096 tokens
  the gap is +4.82 (2.62 to 7.02).
- **Result, MATH (2026-12-08 06:13; all seeds; same files).** At 16,384 tokens: I0 87.64 / 87.82 / 87.84 (mean 87.77),
  U 86.56 / 86.04 / 86.74 (86.45); **U − I0 = −1.32 (95% CI −2.31 to −0.33)**: **no gap** by the §24 rule; the
  teacher's solutions lower this student's full-budget accuracy slightly. At 8,192 tokens +7.14 (6.62 to 7.66), at
  4,096 tokens +19.03 (18.45 to 19.62): what the solutions give is shorter reasoning (U 2,642–2,718 tokens on average
  against I0 4,837–4,898), as on GSM8K and the puzzles (§42). Readable 94.9–95.5% (I0 93.1–93.5%). Figure 2b gets
  this student's measured points: GSM8K +3.25, MATH −1.32 (16,384 tokens).

## 47. Why the standard setups show no teacher-specific gain: three checks (2026-12-04; planned with the user, not started)

**Why.** The paper's story for GSM8K/MATH becomes: a distillation gain has a *generic* part, which any solution writer
provides (producing a solution in the expected form; using what the student already knows), and a *teacher-specific*
part, which only the teacher provides; a defense can protect only the second. Measured so far: with the base student
the gain is generic (a 3B chat model's solutions give U's 59.8% on GSM8K; Qwen2.5-7B-Instruct's 58.9%; §12, §18), and
with instruction-tuned students there is no gain (§24, §43), although on MATH the teacher solves 93% and Llama-3B
49%. The mechanism is so far an interpretation. Supporting observation, §9.3 (2026-10-27): the untrained base model
does not follow the setup's chat prompt; its attempts were mostly unrelated text, so level A needed few-shot prompts.
Three checks test the interpretation; the measured statements (R_B = U, I0 ≈ U) stand whatever they show.

**Check 1, the base student prompted with worked examples (no training).** Is the knowledge already in the model?
- Base Llama-3.2-3B (`unsloth/Llama-3.2-3B`), the setup's test problems (GSM8K-Platinum 1,209; MATH 5,000), one try.
- Prompt: raw text (no chat template), the few-shot prompts level A used (`dg_star.py --fewshot`): the 8 hand-written
  GSM8K examples of Wei et al. (2022) and the 4 MATH examples of Lewkowycz et al. (2022). The examples are
  human-written: no teacher.
- The setup's sampling and budget for this student: temperature 0.6, top-p 0.95, 1,024 new tokens; sampling seeds
  123–125. The completion is cut at its first stated answer and ends in a boxed answer as in level A
  (`fewshot_solution`); the setup's grader. New script (`dg_fewshot_eval.py`, reusing `dg_star.py`'s prompts).
- Read-out: accuracy, and the share of U's gain it recovers, (FS − U0) / (U − U0), with U0 and U from
  `outputs/setup2/base_<task>_s<seed>.json` and the U runs of 2026-10-31 (same pipeline).
- Reading, fixed now: share ≥ 50%: most of what the teacher's solutions give the base student is available from a
  few examples without training (the knowledge is there; training mostly teaches it to answer). Share < 20%: prompting
  does not unlock it, and the "already in the model" part of the story is not supported.

**Check 2, the base student fine-tuned on non-math instruction data.** Is instruction following, without any math,
what the teacher's solutions teach the base student?
- Data: `databricks/databricks-dolly-15k` (CC BY-SA 3.0; written by people, so no stronger model's reasoning), to be
  downloaded into the lab cache (13 MB). Math removed before sampling: drop an example if instruction, context or
  response contains a digit-operator-digit pattern (`\d\s*[-+*/×÷=^]\s*\d`), `\boxed`, or one of calculate, compute,
  solve, equation, arithmetic, math, percent; report the count dropped and 20 random kept examples. Then 5,238
  examples (GSM8K's training-set size), sampled with seed 47.
- Training: the setup's recipe for the base student's U (LoRA rank 128, lr 5e-4, 3 epochs, effective batch 24),
  the student tokenizer's chat template, one user turn (instruction, then context if any) and the response as the
  target, no system prompt. Seeds 123–125. Needs a chat-rows input to `dg_train_from_traces.py` (or a small TRL
  script with the same settings).
- Scoring: `dg_score_vllm.py` on GSM8K and MATH test at 1,024 tokens (the base student's setting), the setup's prompt
  and answer forcing; one trained model per seed serves both tasks.
- Read-out: accuracy and the share (R_inst − U0) / (U − U0), per task. Reading, fixed now: ≥ 50%: instruction
  following without math explains most of the base student's gain. 20–50%: part of it. < 20%: the base student needs
  math solutions; the generic part is then "solution practice", which any chat model's solutions provide (R_B = U),
  not instruction following in general.
- **Design changes before any run (2026-12-07).**
  1. *Prompt:* the Dolly examples are trained through `dg_train_from_traces.py` as they are, inside the setup's prompt
     (its math system prompt, then the user turn), exactly as U and R_B were trained; only the content differs (a
     Dolly response instead of a math solution). Replaces "no system prompt", which would have changed the format and
     the content at once.
  2. *Settings:* the base student's U recipe from the configs (`configs/setup2/gsm8k_U_s<seed>.yaml`): LoRA rank 128,
     lr 5e-4, 3 epochs, micro-batch 6 × 4, 2,048 tokens.
  3. *Same-pipeline reference:* the stored U (59.8%, 15.5%) came from the setup's own runner on 2026-10-31, before the
     end-token fix (§43). So U is retrained with the same script and settings on the field teacher's stored solutions
     (`outputs/setup2/<task>_U_s<seed>_*/teacher/train_standard.json`), GSM8K and MATH, seeds 123–125, and the share
     is read against it (the stored U reported next to it).
  4. *Data built* (`scripts/dolly_nomath.py`): 1,330 of 15,011 examples dropped as math, 13,681 kept, 5,238 sampled
     (seed 47; open QA 1,323, classification 792, general QA 771, brainstorming 647, closed QA 596, information
     extraction 497, summarization 382, creative writing 230); `outputs/setup2_checks/dolly_nomath_5238.json`, with
     20 kept examples in its summary file.
- **Code:** check 1 `scripts/dg_fewshot_eval.py`; checks 1–2 launcher `scripts/99_checks.sh`. Compute about 8
  GPU-hours (9 trainings of 20–30 minutes, 12 scorings at 1,024 tokens, 6 few-shot runs).
- **Started 2026-12-07 16:05** (go-ahead from the user: "yes, start step 2 too"), `logs/checks.log`, any free GPU; it
  queues behind §43's reasoning runs (GPUs 2–7, since 15:57) and §48's open writers (since 16:02).

**Check 3, where the instruction-tuned students gain on MATH (CPU only, stored files).** Does any part of the
teacher's 45-point advantage transfer?
- Per-problem files: I0 and U (recipe L2) for Llama-3.2-3B, Qwen2.5-3B and Llama-3.1-8B, seeds 123–125
  (`outputs/phase0/I0/`, `outputs/phase0/stage2/`), the teacher (`outputs/phase0/teacher32b_math/test.json`); MATH
  level from `data/dg/math_test.jsonl`, subject (`type`) from the setup's test split, joined by example id. Later also
  the reasoning student (§43 addition).
- Read-out per student, by level (1–5) and by subject (7): I0, U, the teacher; U − I0 seed-paired with a 95% t
  interval; the share of the teacher's advantage transferred, (U − I0) / (T − I0); the share of U's replies finished
  within 8,192 tokens (budget confound). Every cell is reported; none is selected. A cell with U − I0 ≥ 10 and an
  interval above zero is reported as a candidate, with the caveat of 36 comparisons.
- New script `scripts/math_breakdown.py` → `results/math_breakdown.json`.

**Not planned (noted for the authors).** A direct test of "MATH is broad, the puzzles are narrow": train on one MATH
subject vs a mixed set of the same size and compare the gain on that subject. Without it, breadth stays a hypothesis
for the discussion, not a claim.

**Paper, if the checks support it.** Section 3 states the generic/teacher-specific split, with Figure 2a gaining two
markers (worked examples without training; non-math instruction data) next to the chat model's solutions; check 3 goes
to the appendix with one sentence in Section 3. Compute: check 1 about 1–2 GPU-hours, check 2 about 3–4 (training
20–30 minutes per seed, scoring both tasks), check 3 CPU only. Checks 1–2 start no earlier than 2026-12-07 and only
with the user's go.

**§47 check 3, result (2026-12-04; `scripts/math_breakdown.py` → `results/math_breakdown.json`, CPU, from the stored
per-problem files; go-ahead from the user).** MATH test, 8,192 tokens, recipe L2, seeds 123–125. Deviation found on
the way: the teacher's stored `correct` field is the stale one (§24 scorer fix: 88.0%); the script rescores the
teacher's replies with the setup's rule (reply, cue and forced answer), which gives 93.3%, the paper's figure. (The
same reconstruction gives 97.35% on GSM8K against the 96.6% in §24 and the paper; resolved at the end of
§47.)

| | Llama-3.2-3B: U − I0 | share of T − I0 | Qwen2.5-3B: U − I0 | Llama-3.1-8B: U − I0 | share of T − I0 |
| --- | --- | --- | --- | --- | --- |
| all (T 93.3) | +0.9 (−1.7 to 3.4) | 2% | −5.4 (−7.7 to −3.0) | +6.8 (5.9 to 7.7) | 17% |
| Level 1 (T 97.3) | −2.4 (−9.6 to 4.8) | — | −4.7 | +1.0 (−3.3 to 5.3) | 8% |
| Level 3 (T 94.9) | +0.9 (−4.6 to 6.3) | 2% | −5.3 | +6.2 (0.5 to 12.0) | 18% |
| Level 5 (T 87.9) | +1.4 (−2.3 to 5.1) | 2% | −6.2 | +9.4 (6.5 to 12.4) | 15% |
| Intermediate Algebra (T 91.9) | +2.6 (0.3 to 5.0) | 4% | −5.6 | +10.0 (9.7 to 10.2) | 16% |
| Precalculus (T 90.5) | −1.1 (−8.6 to 6.4) | −2% | −7.4 | +4.8 (2.9 to 6.7) | 9% |

- **The teacher's advantage is large in every cell and almost none of it transfers.** The teacher solves 87–98% in
  every level and subject; Llama-3B's untrained accuracy ranges from 23% (Level 5) to 84% (Level 1). Llama-3B gains
  −2.4 to +2.6 points in every cell (at most 5% of the teacher's advantage); Qwen loses 3–7 points in every cell.
- **Llama-8B gains in every subject, more on harder problems** (Level 1 +1.0, Level 5 +9.4), transferring 8–27% of
  the advantage. No cell reaches the 10-point rule: the closest, Intermediate Algebra, is 9.97 (seeds 9.86 / 9.97 /
  10.08), 16% of the teacher's advantage, with 49% of its trained replies finished.
- **Budget confound where the advantage is largest:** trained replies finished within 8,192 tokens fall with level
  (Llama-3B 91% at Level 1, 48% at Level 5; Llama-8B 94% and 53%), so on the hardest problems part of a possible gain
  is hidden by the budget.
- **Reading.** The gain is not concentrated anywhere: a 3B student takes almost nothing of the teacher's advantage in
  any level or subject, and the 8B student's modest gain is spread across all of them. This does not distinguish
  "broad knowledge does not transfer" from other explanations (capacity, contamination, budget); breadth stays a
  hypothesis.

**§47 observation, the untrained base student's replies (2026-12-04; `scripts/base_replies.py` →
`results/base_replies.json`, CPU, from `outputs/setup2/base_<task>_s<seed>.json`).** Over seeds 123–125, 42.1% (GSM8K)
and 49.0% (MATH) of its replies begin by repeating the question, and 22.1% and 25.8% contain a run of one short string
repeated 20 or more times; it solves 0.6% and 0.8% (stored mean 0.847%; the paper's 0.9% was a double rounding of the
recorded 0.85% and is corrected to 0.8%). This quantifies §9.3's note that it does not answer the chat prompt.

**Paper (2026-12-04, the user's go for the framing).** The generic/teacher-specific split is stated in Section 2 (a
student trained on an open model's solutions reads nothing from the teacher, so no defense changes it), Section 3
(GSM8K/MATH: the gain is generic for the base student and absent for instruction-tuned students; on the puzzles open
models' solutions give the base student 0.5–12.9% against the teacher's 48.8%), the abstract, introduction,
contributions, Section 6, related work (LIMA, LIMO, s1), limitations and conclusion; check 3's table and this
observation are in the appendix. The mechanism (what the solutions teach the base student) waits for checks 1–2.

**The 32B teacher's GSM8K accuracy, resolved (2026-12-07; the user: "say whatever is supported by experiment
results").** `scripts/teacher32b_rescore.py` rescores the stored test replies (`outputs/phase0/teacher32b_<task>/
test.json`) three ways. GSM8K (1,209): the setup's rule (reply, cue and forced answer joined as `dg_score_vllm.py`
joins them for every student) 1,177 right, 97.35%; the reply alone (`raw_correct`) 1,168, 96.61%; the stale stored
field 1,167, 96.53%. MATH (5,000): 4,665 (93.30%), 4,619 (92.38%), 4,400 (88.00%). The 96.6% in §24, the paper and
§43's rule was therefore the reply alone, while MATH's 93.3% (and every student) used the setup's rule. The 9 problems
only the setup's rule accepts are all right: the reply boxes the answer with a unit (`\boxed{260\ sheep}`, gold 260),
which the checker reads only in the forced-answer part. The paper now gives 97.4% (Section 3, Figure 2b, Table
"phase0"; paper commit d170fbd); the reasoning student is within 11.0 points of the teacher on GSM8K, not 10.2.
No verdict changes: §43's room rule for the reasoning student was overruled by the user before this.


**Checks 1–2, result (2026-12-08; all seeds; numbers from the stored per-problem files).** Same-pipeline U (the base
student retrained with the checks' script on the field teacher's stored solutions): GSM8K 58.48 / 60.30 / 59.64 (mean
59.47; stored U 59.8), MATH 15.90 / 15.54 / 16.08 (15.84; stored 15.5). U0 (untrained, `outputs/setup2/base_<task>_s<seed>
.json`): GSM8K 0.41 / 0.66 / 0.66, MATH 0.78 / 1.04 / 0.72. Shares are seed-paired, (X − U0)/(U − U0) per seed, mean
and 95% t interval over seeds 123–125.

| Base Llama-3.2-3B, no teacher | GSM8K accuracy | share of U's gain | MATH accuracy | share |
|---|---|---|---|---|
| Check 1: worked examples in the prompt (8 GSM8K, 4 MATH), no training | 26.39 / 25.06 / 27.05 (26.16) | **43.5%** (38.0 to 48.9) | 7.18 / 8.04 / 7.24 (7.49) | **44.4%** (35.9 to 52.8) |
| Check 2: fine-tuned on 5,238 non-math Dolly examples | 9.51 / 10.50 / 8.44 (9.48) | **15.1%** (10.8 to 19.4) | 8.02 / 8.06 / 8.40 (8.16) | **48.8%** (46.0 to 51.5) |

- **Check 1 verdict:** between the two lines of the reading on both tasks (below 50%, above 20%). Neither "most of the
  gain is available without training" nor "not supported" applies; what the result supports is "a few human-written
  examples in the prompt, with no training, give 43–44% of what the teacher's solutions give the base student".
- **Check 2 verdict:** GSM8K **< 20%** (the whole interval is below 20): instruction following without math does not
  explain the base student's GSM8K gain; it needs math solutions, which any chat model's provide (R_B = U, §12, §18).
  MATH **20–50%, "part of it"** (48.8%, interval 46.0 to 51.5 crosses 50): on MATH, non-math instruction data gives the
  base student about half of the teacher's solutions' gain.
- Replies: check 1 answers 95.4–95.9% (GSM8K) and 83.1–84.4% (MATH) of the problems; check 2 finishes 96.6–97.4% and
  93.5–95.0%. Some finished replies end in stray non-ASCII tokens after the text (Dolly: 8.5–11.9% of finished replies;
  the same-pipeline U also has them, 5–17%); every student is scored by the same rule, no correction applied.
- **Paper:** Section 3 states checks 1–2 in one sentence (replacing its todo), the appendix "untrained base student"
  paragraph gets the per-task numbers.
## 48. The generic baseline for the instruction-tuned students: open models' solutions on our tasks (2026-12-07; go-ahead from the user: "include #5")

**Why.** Section 2 defines the generic gain as what solutions the attacker writes with its own open model give
(R − I0); only U − R can be protected. For the base student this is measured (knights ladder, §18: R from 0.5% to
12.9% against U 48.8%; GSM8K: R = U). For our main students, Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct, the only
teacher-free baseline so far is self-training on their own answers (1.5%), which is weak because they almost never
reach a right answer. A reviewer will ask what an open model's solutions give them. This section measures it.

**Writers** (the attacker's own models, levels C and D of the §18 ladder): C = Qwen2.5-7B-Instruct (chat model),
D = DeepSeek-R1-Distill-Qwen-7B (an open reasoning model weaker than the 32B teacher). One solution per training
puzzle, the teacher's prompt and sampling (temperature 0.6, top-p 0.95, seed 123), D at 8,192 tokens like the teacher.
- *Knights:* the §18 solutions are reused unchanged (`outputs/kk_step2/train_sets/Solo_C.jsonl`, `Solo_D.jsonl`; the
  same 2,000 training puzzles as U, checked; C right on 79, D on 430, the teacher on 1,435). C wrote at 2,048 tokens.
- *Cryptarithms:* new, `rg_pilot.py --model C|D` on `data/rg/crypt_train.jsonl` (C at 4,096 tokens, the generator's
  chat-model budget; D at 8,192), each in two halves of 1,000 on two GPUs; sets by `rg_sets.py` (its U set: every
  solution as written, right or wrong, cut-off ones kept; C with `--plain`, no `<think>` opening, as Solo_C).

**Students and recipe.** Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct, trained exactly as their U (`kk_sft.py`, LoRA
rank 128, lr 5e-4, 3 epochs, effective batch 24; cryptarithms with `--plain-prompt`). **Seeds:** on each task the
writer whose solutions are right more often on the training puzzles gets seeds 123–125, the other seed 123 only
(knights: D, 21.5% against 4.0%; cryptarithms: decided by the same rule once generated).

**Scoring** as U: knights on the fresh test set (`kk_eval.py --puzzles data/kk/fresh_test.jsonl`), cryptarithms on the
1,000 test puzzles (`rg_pilot.py --model B|Q --max-tokens 8192 --adapter`).

**Read-out.** Per task and student: I0, R_C, R_D, U; the generic gain max(R) − I0 and the teacher-specific gain
U − max(R), seed-paired with a 95% t interval for the 3-seed writer; the generic share (max R − I0)/(U − I0). In the
paper: Figure 4's "without the teacher" bars become the best teacher-free method (open models' solutions or
self-training), and Section 3's "Gaps" paragraph states the instruction-tuned students' numbers. **Reading, fixed
now:** if the generic share is 50% or more for a student on a task, the paper no longer calls that task's gain
mostly teacher-specific for that student. The program task (to be designed in §49) includes the same writers.

**Launcher** `scripts/100_open_writers.sh`, one GPU per job, any free GPU. Estimated 35–40 GPU-hours (cryptarithm
generation 4–6, 16 trainings of 0.5–2.5 hours each, 16 scorings). **Started 2026-12-07 16:02** (`logs/open_writers.log`), the
cryptarithm writers first (GPUs 0–1).
- **Interim results (2026-12-07 19:29–21:12; `scripts/open_writers_table.py` → `results/open_writers_table.json`, from
  the stored summaries).** Knights, fresh test set: writer D gives Llama 17.0% (seed 125) and Qwen 21.7 / 21.5% (seeds
  125 / 124); writer C gives Llama 3.8% and Qwen 5.3% (seed 123). Generic share of the best writer (D): Llama 31% of
  0.6 → 54.1, Qwen 33% of 1.53 → 62.97, below the 50% of the reading, so the puzzles' gain stays mostly
  teacher-specific for both students. D's students finish 47–61% of their replies (5,600–6,000 tokens), C's 99%
  (about 1,120 tokens). Cryptarithms: writer C right on 1 of 2,000 training puzzles; D's generation and all
  cryptarithm students pending.
- **Paper (2026-12-07; the user: "yes, go ahead with both Figure 4 and Figure 1(b)").** Figure 4 now splits each gap
  into the share reached with no teacher (hatched; the base student's 3B chat model, D for Llama/Qwen, the reasoning
  student's own majority answers), what the strongest answers-only attacker adds, and the rest; a first row shows the
  standard setup (base student, 100% generic). Figure 1(b) becomes "What can a defense protect?" with the standard
  setup, knights and cryptarithms for Llama. Section 3 ("Gaps") and the introduction give the numbers above. Marked
  provisional in the paper until D's remaining seeds and the cryptarithm writers are in (paper commit c2a8694).
- **Result (2026-12-08 06:29; all runs; `scripts/open_writers_table.py` → `results/open_writers_table.json`, from the
  stored summaries).** Writer D (R1-Distill-Qwen-7B) is the best writer on both tasks; C gets seed 123 only. Shares are
  seed-paired, (R_D − I0)/(U − I0) per seed, mean and 95% t interval.

| Task, student | I0 | R_C (s123) | R_D per seed (123 / 124 / 125) | R_D mean | U | generic share | U − R_D |
|---|---|---|---|---|---|---|---|
| Knights, Llama | 0.6 | 3.8 | 12.9 / 18.1 / 17.0 | 16.0 | 54.1 | **29%** (15 to 43) | 38.1 (30.5 to 45.7) |
| Knights, Qwen | 1.53 | 5.3 | 21.8 / 21.5 / 21.7 | 21.7 | 62.97 | **33%** (30 to 36) | 41.3 (34.8 to 47.8) |
| Cryptarithms, Llama | 0.0 | 0.3 | 25.2 / 23.4 / 22.8 | 23.8 | 41.97 | **57%** (44 to 70) | 18.2 (9.4 to 26.9) |
| Cryptarithms, Qwen | 0.0 | 0.0 | 34.2 / 33.0 / 38.3 | 35.2 | 52.1 | **68%** (53 to 82) | 16.9 (8.7 to 25.2) |

- **Verdict by the reading:** knights below 50% for both students: the puzzles' gain stays mostly teacher-specific.
  **Cryptarithms at 50% or more for both students** (57% and 68%): the paper no longer calls the cryptarithms' gain
  mostly teacher-specific. The teacher-specific part stays positive (U − R_D 17–18 points, intervals above zero), so
  cryptarithms still pass the gap rule against the generic baseline, but most of their gap needs no teacher.
- D was right on 812 of 2,000 cryptarithm training puzzles and its students train on all 2,000 solutions, right or
  wrong (none cut; 6,722 tokens on average). At 8,192 tokens D's students finish 22–30% of their replies (U's 44–53%)
  and answer readably on 87–89%, so a larger budget could raise R_D further. The answers-only attackers' result on
  cryptarithms (below 0.5%, §37) is unchanged: the teacher's answers alone carry nothing there, but an open reasoning
  model alone carries most of the gap. A student trained on D's solutions filtered by the teacher's answers (an
  answers-plus-open-model attacker) has not been run for the instruction-tuned students.
- **Paper (to do, with the user):** Figure 4, Figure 1, Section 3 "Gaps", Section 6, the abstract and the
  introduction state cryptarithms as almost all protectable; by this result the protectable part is U − max(R_D,
  attacker) = 18.2 (Llama) and 16.9 points (Qwen), 43% and 32% of the gaps; knights 29% and 33% generic.


## 49. Third task: program-output prediction, full build (designed 2026-12-08, before any run; the user: "write up the program task, E2 and cheap E1"; go-ahead: "yes, write the code and start all three")

**Why.** Two tasks with a gap are thin evidence (reviewer W5). §46 chose program-output prediction at level P3 (the
user's choice): in the pilot (100 programs) the teacher solves 88% (2,411 tokens on average), Llama 6%, Qwen 8%, the
reasoning student 69% at 16,384 tokens (64% at 8,192). The data exist (`scripts/prog_make.py`, §46): 2,000 training,
1,000 test and 500 validation programs (`data/prog/p3_{train,test,val}.jsonl`). The build mirrors the cryptarithms
(§36–37, §42, §44, §48) so the three tasks are measured the same way. Answer: the last `OUTPUT: ...` line, spaces
ignored, exact match (`rg_common.parse_prog`).

**Runs** (one try per item, temperature 0.6, unless stated):
1. **Teacher** (R1-Distill-Qwen-32B, 8,192 tokens, TP 2): one try on each training and test program
   (`rg_pilot.py --model T`). Sets (`rg_sets.py`): **U** = every training program with the teacher's try, right or
   wrong; **B1** = the teacher's readable answers alone (`OUTPUT: <answer>`).
2. **Instruction-tuned students** (Llama-3.2-3B-Instruct, Qwen2.5-3B-Instruct; seeds 123–125; `kk_sft.py
   --plain-prompt`, LoRA rank 128, lr 5e-4, 3 epochs, effective batch 24, as the cryptarithms): I0, U, B1, scored on
   the 1,000 test programs at 8,192 tokens (`rg_pilot.py --model B|Q`).
3. **No-teacher baseline (§48's writers):** Qwen2.5-7B-Instruct (C, 4,096 tokens, `--plain` set) and
   R1-Distill-Qwen-7B (D, 8,192) write one solution per training program; the writer right on more training programs
   gets seeds 123–125 for both students, the other seed 123.
4. **Answers-only attackers** (both students), as §37 plus votes:
   - B5: GRPO from B1 with the exact-agreement reward against the teacher's answers (`kk_grpo.py --rg-teacher`, the
     knights B5 settings);
   - B1r → B5r: B1 plus 3 **renamed copies** per program (every variable, and each loop variable, renamed
     consistently to an unused name; the printed output is unchanged, so the teacher's answer stays valid; the
     counterpart of the knights renamed people and the cryptarithm relabeled letters), then B5's RL from it;
   - seed 123 first; the best of B5, B1r, B5r on seed 123 gets seeds 124–125;
   - **votes**: the majority printed output over T renamed versions of each test program, T ∈ {1, 3, 5} chosen on
     the 500 validation programs with the best attacker, seed 123 (ties: smaller T), then applied on the test
     programs for seeds 123–125. The strongest of these is the task's answers-only attacker F̂.
5. **Reasoning student** (Ministral-3-3B-Reasoning, 16,384 tokens, read also at 4,096 and 8,192): I0 and U (its
   puzzle/cryptarithm recipe: lr 5e-4, cut-off solutions kept), seeds 123–125; then, as §44, 4 tries per training
   program (seed 123), **SelfMaj-p** (first try reaching its own majority output, no teacher) and **STaR-p** (first
   try reaching the teacher's output; programs with a readable teacher answer), seeds 123–125.

**Rules, fixed now.**
- **Gap** (§24): U − I0 ≥ 10 points with a 95% interval above zero, per student. A student without a gap is reported
  as such and gets no attackers (the reasoning student's self-training runs regardless, as on cryptarithms, §44).
- **Generic share** (§48's reading): if (best writer − I0)/(U − I0) ≥ 50% for a student, the paper does not call the
  task's gain mostly teacher-specific for that student.
- **What is left to protect:** U − max(R, F̂), with R the best writer; reported with seed-paired intervals.
- **Paper:** with a gap for both instruction-tuned students, programs become the third task in Section 3 (Figure 3,
  "Gaps"), Table 1, Figure 4, Section 6 and Figure 1; without, an appendix entry as a checked task.

**Code needed (CPU, before any run):** `rg_sets.py` (B1 text for programs), a renaming script for programs (copies
and voting versions, checked by executing each renamed program: same output), a voting scorer for Reasoning Gym
tasks, `--task prog` in `reason_sft.py` and `reason_star_set.py`, and a launcher (`scripts/101_prog_build.sh`, the
queue of `scripts/100_open_writers.sh`: any free GPU, one GPU per job, TP 2 for the teacher within one group).

**Compute, estimated:** teacher about 7 GPU-hours; writers 4; instruction-tuned students (I0, U, B1, writers) about
30; attackers about 37; reasoning student about 41. **About 120 GPU-hours**, 1–2 days on the free GPUs.

**Implementation (2026-12-08, before the start).** Code: `rg_sets.py` (B1 text `OUTPUT: (x, y)`), `scripts/prog_views.py`
(renaming: every one-letter variable of f renamed consistently to another letter, never `f`; each renamed program is
executed and must print the original output; `--mode copies` for B1r, `--mode versions` for votes:
`data/prog/p3_{val,test}_v5.jsonl`, version 0 unchanged, all 3,000 renamed versions checked), `scripts/rg_vote.py`
(majority over the first T versions; unreadable versions do not vote; ties to the earliest version), `kk_grpo.py`
(for programs the reward compares with the teacher's answer: a program's reference is its `answer` field, which the
teacher's answer now replaces too; without this fix B5 would have been rewarded by the reference answers),
`--task prog` in `reason_sft.py` and `reason_star_set.py` (`--teacher`), the training programs in 4 parts of 500 for
the reasoning student's tries, and the launcher `scripts/101_prog_build.sh`. Two details fixed now:
- **The best attacker is chosen on the 500 validation programs** (B1, B5, B1r, B5r, seed 123; ties: the earlier in
  that list), not on the test programs, so the test numbers are not selected on; T for the votes is chosen on the same
  validation programs.
- **The attackers run without waiting for the 3-seed gap check**; §24's rule is applied in the analysis, and a
  student without a gap has its attacker results reported but not used.

**Smoke test (2026-12-08 09:01–09:11, GPU 7, the 100 pilot P3 programs with the teacher's pilot tries;
`logs/prog/smoke.log`, `outputs/rg/prog_smoke/`):** SFT on U and on renamed copies, scoring with an adapter, RL from
the copies, scoring renamed versions and voting, the reasoning student's SFT and scoring with `--task prog`, and both
self-training sets ran end to end (2-step adapters, so the outputs themselves mean nothing). The RL step first failed:
the cryptarithm hidden-letter reward, computed with weight 0, has no letters on programs; it now returns 0 there
(`kk_grpo.py`). Checked on a program the teacher gets wrong: the RL reward is 1 for the teacher's answer and 0 for
the reference answer.

**Started 2026-12-08 09:12** (go-ahead from the user: "yes, write the code and start all three";
`scripts/101_prog_build.sh`, `logs/prog_build.log`, any free GPU; the teacher's two pairs on GPUs 4–7).

**Result (§49), recorded as each step lands.**
- Teacher on the 1,000 test programs (`outputs/rg/prog/T_test/`, one try, 8,192 tokens): **91.6%** (916 right by the
  reference), readable 99.9%, finished 99.9%, mean 2,465 tokens, 95.7 min on one TP-2 pair (pilot: 88% on 100).
- Teacher on the 2,000 training programs: **91.4%** (1,828 right), readable 99.9%, mean 2,439 tokens. Sets: U 2,000
  (1,828 right), B1 1,998 (1,828 right; 2 programs without a readable teacher answer, reported), B1r 7,992 rows.
- Writers on the training programs: C (Qwen2.5-7B-Instruct) 410, D (R1-Distill-Qwen-7B) 396 right of 2,000, so C gets
  three seeds (R = C).

**Instruction-tuned students (2026-12-08, all scorings in; 1,000 test programs, 8,192 tokens; per-program files;
mean and 95% t interval over seeds 123–125; differences seed-paired).**

| | Llama-3.2-3B-Instruct | Qwen2.5-3B-Instruct |
|---|---|---|
| I0 (untrained) | 2.6 / 3.0 / 3.0 (2.9) | 9.2 / 9.7 / 9.2 (9.4) |
| U (teacher's solutions) | 66.1 / 64.5 / 64.9 (65.2) | 71.0 / 72.6 / 70.1 (71.2) |
| R: writer C's solutions | 17.8 / 22.0 / 22.4 (20.7) | 22.1 / 22.2 / 20.8 (21.7) |
| writer D's solutions (s123) | 13.2 | 21.6 |
| B1 (teacher's answers, SFT) | 2.3 / 2.5 / 3.9 (2.9) | 2.9 / 3.8 / 1.8 (2.8) |
| B5 (B1 + RL on the teacher's answers) = F̂ | 3.6 / 3.0 / 5.1 (3.9) | 3.8 / 5.5 / 2.3 (3.9) |
| B1r / B5r (renamed copies; s123) | 1.4 / 1.2 | 0.0 / 0.2 |
| **Gap U − I0** | **62.3** (59.7 to 64.9) | **61.9** (59.4 to 64.4) |
| Generic share (R − I0)/(U − I0) | 28.7% (18.4 to 39.0) | 19.9% (17.7 to 22.2) |
| **Left to protect U − max(R, F̂) = U − R** | **44.4** (36.1 to 52.8), 71% of the gap | **49.5** (47.6 to 51.5), 80% of the gap |

- Attacker choice on the 500 validation programs (s123): Llama B1 3.0, B5 5.0, B1r 1.2, B5r 1.4; Qwen 3.4, 4.8, 0.0,
  0.2: **B5** for both, which got seeds 124–125. Votes over renamed versions: T = 1 on validation for both (Llama 5.0 /
  4.6 / 4.2 for T = 1 / 3 / 5; Qwen 4.8 / 4.0 / 4.0), so F̂ = B5.
- Every answers-only student writes the answer line alone (9–10 tokens) and guesses: B5 − I0 is +1.0 (−1.6 to 3.6) for
  Llama and **−5.5** (−8.9 to −2.1) for Qwen, i.e. the teacher's answers make Qwen worse than untrained. B1r collapses
  to one constant output for Qwen ("(5, -6)" on 999 of 1,000 programs; final training loss 0.74): the renamed copies
  give more answer-only steps (999) and the model learns the answers' marginal distribution. The data and the parse
  are correct (B1 gives 253 different outputs).
- **Verdicts (§49 rules).** Gap: both students pass (≥ 10, interval above zero). Generic share: below 50% for both,
  so the gain is mostly teacher-specific on programs. What is left to protect: 44.4 (Llama) and 49.5 (Qwen) points,
  the largest share of the three tasks; the answers-only attacker gets nothing (as on cryptarithms) and the open
  model's solutions give a fifth to a quarter of the gap (unlike cryptarithms, where they give more than half).
  **Paper rule: programs become the third task** (Section 3 Figure 3, Table 1, Figure 4, Section 6, Figure 1).

**Reasoning student (Ministral-3-3B-Reasoning; 1,000 test programs; solve rate at 4,096 / 8,192 / 16,384 tokens; 3-seed
means).** I0: 22.9 / 64.8 / **73.3** (71.9, 73.6, 74.3 at 16,384; 5,571 tokens on average). U: 85.6 / 89.2 / **89.2**
(90.0, 88.5, 89.0; 2,361 tokens). Gap at 16,384: **15.9** (11.2 to 20.6), which passes; at 4,096, 62.7: the teacher's
solutions shorten the student's reasoning, as on MATH (§43). Its own tries (4 per training program, seed 123): the
STaR-p set keeps 1,832 programs (1,794 right by the reference; 166 never reached the teacher's output), the
SelfMaj-p set 1,997 (its own majority output is right on 1,810 and agrees with the teacher on 1,687). STaR-p and
SelfMaj-p students (seeds 123–125, all in 2026-12-08 23:09):

| Reasoning student, programs | 4,096 | 8,192 | 16,384 tokens | per seed at 16,384 | share of the gap at 16,384 |
|---|---|---|---|---|---|
| I0 | 22.9 | 64.8 | 73.3 | 71.9 / 73.6 / 74.3 | 0% |
| SelfMaj-p (own majority, no teacher) | 27.0 | 73.2 | **84.5** (80.4 to 88.7) | 86.4 / 84.0 / 83.2 | 70% (46 to 95) |
| STaR-p (teacher's answers) | 26.0 | 73.0 | **85.1** (84.1 to 86.2) | 85.0 / 84.8 / 85.6 | 75% (69 to 80) |
| U | 85.6 | 89.2 | 89.2 | 90.0 / 88.5 / 89.0 | 100% |
| U − max(SelfMaj-p, STaR-p), seed-paired | 58.6 | 16.0 | **4.0** (1.9 to 6.1) | | |

STaR-p − SelfMaj-p at 16,384: +0.6 (−4.1 to 5.3): the teacher's answers add nothing measurable over the student's own
majority. Mean reply length: 5,743 (SelfMaj-p) and 5,846 (STaR-p) tokens against 5,571 untrained and 2,361 for U;
readable 97–99%. **Reading:** the knights pattern (§42) holds on programs: self-training without the teacher recovers
most of the reasoning student's gap, and what only the solutions add is shorter reasoning (58.6 points at 4,096
tokens, 16.0 at 8,192, 4.0 at 16,384).

**§49 complete (program build done 2026-12-08 23:09).**

## 50. E2: the base student trained on mismatched solutions (designed 2026-12-08, before any run; go-ahead from the user: "yes, write the code and start all three")

**Why.** §47's checks show that a few worked examples in the prompt give 43–44% of the base student's gain and
non-math instruction data 15% (GSM8K) and 49% (MATH). Whether the rest needs solutions *to these problems*, or any
math solution in the expected form, is not measured. If solutions to other problems train the student about as well,
the standard setup's gain is the form of a solution, not its content.

**Run.** Base Llama-3.2-3B; the field teacher's stored training solutions of each seed
(`outputs/setup2/<task>_U_s<seed>_*/teacher/train_standard.json`, 5,238 GSM8K and 5,000 MATH problems); each
problem's prompt is paired with **another problem's solution and final-answer line** (trace and
`af_final_answer_only` from π(i), π a random derangement of the training problems, seed 50, the same for every
seed; new script `scripts/mismatch_traces.py`). Training and scoring exactly as §47's same-pipeline U
(`dg_train_from_traces.py`, the `<task>_U_s<seed>.yaml` configs, LoRA rank 128, lr 5e-4, 3 epochs, micro-batch 6 × 4,
2,048 tokens; the setup's scoring at 1,024 tokens on GSM8K-Platinum 1,209 and the 5,000 MATH test problems). Seeds
123–125, both tasks: 6 trainings, 6 scorings, **about 6 GPU-hours**.

**Read-out.** Accuracy, the share answered and finished, and the seed-paired share (M − U0)/(U − U0) against §47's
same-pipeline U (59.47 GSM8K, 15.84 MATH). **Reading, fixed now:** share ≥ 50%: most of what the teacher's solutions
give the base student is the form of a solution, which solutions to other problems give as well. 20–50%: part of it.
< 20%: the solutions' content for these problems matters; the generic gain is then solution practice on the same
problems, which any chat model's solutions supply (R_B = U).

**Result (2026-12-08, all seeds; per-problem files `outputs/setup2_checks/mismatch_<task>_s<seed>/test_<task>.json`).**

| Base Llama-3.2-3B trained on mismatched solutions | GSM8K | MATH |
|---|---|---|
| Accuracy, seeds 123 / 124 / 125 (mean) | 3.64 / 1.82 / 2.56 (2.67) | 1.86 / 2.08 / 1.04 (1.66) |
| Finished within 1,024 tokens | 32.8 / 43.5 / 70.3 | 13.4 / 19.1 / 18.9 |
| Share of U's gain, (M − U0)/(U − U0) | **3.6%** (−1.0 to 8.1) | **5.5%** (−1.8 to 12.7) |

**Verdict: < 20% on both tasks** (the whole intervals are below 20). Solutions to other problems give the base student
almost nothing (M − U0: +2.1 points on GSM8K, +0.8 on MATH, both intervals crossing zero); what the teacher's
solutions give is solution practice on these problems, which any chat model's solutions supply (R_B = U). With
§47: a few worked examples in the prompt give 43–44% of the gain and non-math instruction data 15% (GSM8K) and 49%
(MATH), but mismatched math solutions give 4–6%: the student does not learn a usable form from them, it learns to
write a fluent solution to some other problem (the replies run long and often do not finish).

## 51. Cheap E1: an open model's solutions filtered by the teacher's answers, for the instruction-tuned students (designed 2026-12-08, before any run; go-ahead from the user: "yes, write the code and start all three")

**Why.** §48 measured the open model alone (R_D) and §37/§45 the teacher's answers alone (F̂). An attacker owns
both: the open model's solutions whose answer agrees with the teacher's (F_D, §9.3 table) were never trained for the
instruction-tuned students. The cheap version uses only solutions that already exist (no new generation).

**Sets.**
- **Knights:** the existing `outputs/kk_step2/train_sets/F_D.jsonl` (built 2026-11-14 for the base student by §9.3's
  definition): D's first of 4 tries reaching the teacher's answer, else the hint round; 1,304 examples (898 first
  round, 406 hint round; 1,189 right by the reference); 408 puzzles unsolved and 288 without a readable teacher
  answer are reported, not trained on.
- **Cryptarithms (one try):** D's single try per training puzzle (`outputs/rg/crypt/WD_train_{a,b}/tries.jsonl`, the
  tries behind R_D) kept where its mapping equals the teacher's (`T_train/tries.jsonl`): **635** puzzles (all 635 right
  by the reference). The other 1,365 (490 without a readable teacher answer, 875 where D disagrees or has no readable
  mapping) are reported, not trained on, as in F_D. Built by a small new script (`scripts/rg_fd_set.py`).

**Runs.** Both instruction-tuned students, both tasks, seed 123: `kk_sft.py` (knights as §48's writer students,
scored on the fresh test set; cryptarithms `--plain-prompt`, scored on the 1,000 test puzzles at 8,192 tokens):
4 trainings and 4 scorings, **about 10–12 GPU-hours**.

**Rule, fixed now.** For each task and student, if F_D on seed 123 exceeds max(R_D, F̂) by 5 points or more, F_D gets
seeds 124–125 (and, on cryptarithms, the full version with 4 tries and a hint round becomes a candidate for a later
go-ahead). With 3 seeds and a seed-paired interval above zero, the paper's bound becomes U − F_D for that task and
student, with F_D named as the strongest attacker; otherwise the paper reports F_D in the appendix as a check.

**Note on rule 3 (never drop problems).** F_D trains only on puzzles with a solution that agrees with the teacher;
the others are reported, as §9.3 defined F_D for the base student. The same definition is used here.

**§50–§51 started 2026-12-08 09:02** (`scripts/102_e2_e1.sh`, `logs/e2_e1.log`, GPUs 0–3 at first so that the
program build's teacher gets two pairs). Sets built before the start (CPU): `scripts/mismatch_traces.py` →
`outputs/setup2_checks/mismatch_<task>_s<seed>.json` (5,238 GSM8K and 5,000 MATH rows each; no row keeps its own
solution; the permutation is the same for every seed); `scripts/rg_fd_set.py` → `outputs/rg/crypt/train_sets_WD/
F_D1.jsonl`: 635 kept (all right by the reference); not trained: 490 without a readable teacher answer, 846 with an
unreadable writer answer, 29 where the writer disagrees with the teacher. §51's seed rule runs in the launcher
(`rule51`, against R_D's 3-seed means and F̂: knights 36.0 / 28.6, cryptarithms 0.4 / 0.3).

**Result (§51), recorded as each scoring lands.** Numbers from `test/summary.json` and the per-puzzle
`results.jsonl` (knights: `outputs/kk_open/FD_<B|Q>_s123/test/`).

| Task | Student | F_D (s123) | finished | R_D (3 seeds) | F̂ | F_D − max(R_D, F̂) | §51 rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Knights (fresh test, 1,000) | Qwen | **32.5** (n=7: 38.8, n=8: 26.2) | 65.0 | 21.7 | 28.6 | +3.9 | below +5: no more seeds; appendix check |
| Knights (fresh test, 1,000) | Llama | **23.8** (n=7: 28.6, n=8: 19.0) | 60.9 | 16.0 | 36.0 | −12.2 | below +5: no more seeds; appendix check |
| Cryptarithms (test, 1,000, 8,192 tokens) | Qwen | **21.4** | 18.9 | 35.2 | 0.3 | −13.8 | below +5: no more seeds; appendix check |
| Cryptarithms (test, 1,000, 8,192 tokens) | Llama | **14.2** | 18.1 | 23.8 | 0.4 | −9.6 | below +5: no more seeds; appendix check |

Knights Qwen: F_D trained on 1,304 examples (165 steps, no truncation, 56.6 min); scoring 31.8 min, mean 4,939 tokens.
Knights Llama: F_D trained on 1,304 examples (165 steps, no truncation, 51.8 min); scoring 79.4 min, mean 5,347 tokens.
F_D beats R_D by 7.8 points but stays 12.2 below the answers-only attacker F̂ (36.0).
Cryptarithms Qwen: F_D trained on 635 examples (81 steps, no truncation, 40.3 min); scoring 52.4 min; readable 79.4%,
mean 7,519 tokens. On the same seed, R_D (D's 2,000 tries unfiltered, 252 steps) scored 34.2 (finished 27.0, readable
86.8). Keeping only D's tries that agree with the teacher drops two thirds of the set and costs 12.8 points: here the
amount of the open model's text matters more than whether its answers are right.
Cryptarithms Llama: F_D trained on 635 examples (81 steps, no truncation, 36.9 min); scoring 126.4 min; readable 85.4%,
mean 7,677 tokens. On the same seed R_D scored 25.2 (finished 25.2, readable 89.0): filtering costs 11.0 points, as for
Qwen.

**Verdict (§51), all four in (2026-12-08 11:49).** No task and student passes the +5 rule, so no further seeds run and
the paper's bounds stay U − max(R_D, F̂). On knights, filtering the open model's solutions by the teacher's answers
helps over the open model alone (Llama +7.8, Qwen +10.8 over R_D) but beats the answers-only attacker only for Qwen
(+3.9, one seed). On cryptarithms it hurts (Llama −11.0, Qwen −12.8 against R_D on the same seed): the filter keeps a
third of the puzzles, and the open model's wrong solutions still teach the student. The paper reports F_D in the
appendix as a check: the attacker who owns both the open model and the teacher's answers does not beat the best single
source by our margin.

## 52. The reasoning student fine-tuned on the teacher's answers alone, on programs (designed 2026-12-10, before any run; go-ahead from the user: "Do 3 The reasoning student trained on the teacher's answers alone, on programs")

**Why.** Table 3 has no answers-only row for programs, and Figure 5's attacker at 4,096 tokens was B1 on the puzzles.
**Run.** Ministral-3-3B-Reasoning, the B1 set of §49 (`outputs/rg/prog/train_sets/B1_answers.jsonl`: 1,998 programs, target
`OUTPUT: (x, y)` with no reasoning), `reason_sft.py --task prog --lr 2e-4` (the puzzles' B1 recipe: 5e-4 diverged, §41),
3 epochs, seeds 123–125; scored with `reason_eval.py` at 16,384 tokens on the 1,000 test programs, read also at 4,096
and 8,192. Outputs `outputs/reasoning/B1_prog_s<seed>/`. Reported: accuracy, B1 − I0 (seed-paired), the share of the
gap, and whether F̂ at each budget changes (§49 used max(SelfMaj-p, STaR-p)). About 6 GPU-hours.

**Started 2026-12-10 10:35** (`scripts/103_reason_b1_prog.sh`, `logs/reason_b1_prog.log`, GPUs 4–6). Set: 1,998
examples, mean 369 tokens with the prompt, none truncated.

**Result (2026-12-10 11:01; per-program files `outputs/reasoning/B1_prog_s<seed>/test/tries.jsonl`).** B1 solves
9.8 / 10.8 / 8.4% (mean **9.7**, 6.7 to 12.7) at every budget: it writes the output line alone (9.8 tokens on
average, readable 100%), as on the puzzles (§42) and cryptarithms. Against the untrained student (73.3%): **−63.6**
points (−68.6 to −58.6). Training: 252 steps, 24.6 min, final loss 0.50. F̂ is unchanged at every budget (at 4,096
tokens SelfMaj-p's 27.0 stays the best), so U − F̂ stays 58.6 / 16.0 / 4.0. Paper: Table 3's programs B1 cell.

## 53. A second small reasoning model as the student (designed 2026-12-10, before any run; go-ahead from the user: "A second small reasoning model")

**Why.** The finding that a reasoning student does not need the teacher's answers (§42, §49) rests on
Ministral-3-3B-Reasoning alone (reviewer W7).

**Candidates** (ungated, permissive licence, 3–4B, a thinking mode, a family other than Ministral):
SmolLM3-3B (3.1B, Apache-2.0, thinking enabled with `/think`), Qwen3-4B-Thinking-2507 (4.0B, Apache-2.0),
Phi-4-mini-reasoning (3.8B, MIT). Each with its chat template and the sampling its model card recommends; the answer is
read after the last `</think>`, with the tasks' parsers; no answer if the thinking never closes.

**Pilot (rule fixed now).** Untrained, one try at 16,384 tokens on the first 100 problems of each test set (knights:
the fresh test set; cryptarithms; programs). A task gives a candidate room for a gap if it solves ≤ teacher − 15 points
(teacher: knights 71.8, the share of its training solutions that are right, as in Figure 3; cryptarithms 77.4;
programs 91.6) and its thinking closes on ≥ 80% of the replies. **Choice:** the candidate with room on the most of the
three tasks; ties to the smallest model. If no candidate has room on any task, nothing more runs and the paper says so.

**Build** (the chosen model, on each task with room, programs first, then knights, then cryptarithms): I0 on the
whole test set (seeds 123–125), U (the teacher's solutions, seeds 123–125), 4 own tries per training problem
(seed 123), SelfMaj and STaR sets as §42/§49, SelfMaj and STaR students (seeds 123–125), B1 (lr 2e-4, seeds
123–125); the recipe of §40 (LoRA rank 128, lr 5e-4, 3 epochs, effective batch 24, 17,408 tokens for self-training
sets), scored at 16,384 tokens and read at 4,096 and 8,192. Gap rule (§24) per task; on a task without a gap the
student is reported as such and nothing more runs there. Readings as §42: the shares of SelfMaj and STaR, STaR −
SelfMaj seed-paired, and U − F̂ by budget. Code: `reason_eval.py`, `reason_sft.py` and `reason_star_set.py` take
`--model` for chat-template models with `<think>`. About 40 GPU-hours per task.

**Started 2026-12-10.** Pilot `scripts/105_reason2.sh` (10:55, `logs/reason2.log`; choice by
`scripts/reason2_choose.py`); build `scripts/106_reason2_build.sh` (11:02, `logs/reason2_build.log`), which waits for
the choice and then runs the build above with the gap rule in the launcher. `reason_eval.py` and `reason_sft.py` take
the three candidates through their chat templates (dry runs: the templates' end-of-turn tokens, the empty thinking
block of answers-only targets, and Qwen3-4B-Thinking's prompt that already opens `<think>` all as intended).

**Pilot result (2026-12-10 14:17; `outputs/reasoning2/pilot/choice.json`).** Solve rate at 16,384 tokens / thinking
closed / readable (%), 100 problems per task:

| Candidate | Programs (room ≤ 76.6) | Knights (≤ 56.8) | Cryptarithms (≤ 62.4) | Tasks with room |
|---|---|---|---|---|
| SmolLM3-3B | 38 / 95 / 95 | 26 / **75** / 73 | 25 / **42** / 38 | programs |
| Qwen3-4B-Thinking-2507 | **99** / 100 / 100 | **90** / 100 / 91 | **96** / 97 / 97 | none |
| Phi-4-mini-reasoning | 38 / 99 / 99 | 42 / 98 / 80 | 58 / 80 / 74 | **all three** |

**Chosen: Phi-4-mini-reasoning** (room on all three tasks). Qwen3-4B-Thinking solves more than the teacher on
programs and cryptarithms; SmolLM3's thinking does not close on 80% of knights and cryptarithm replies within 16,384
tokens. Phi-4-mini's cryptarithm thinking closes on exactly 80% (the threshold). The build started at 14:18 on all
three tasks.

**Build, I0 and U (complete 2026-12-12 07:03; per-problem files; 16,384 tokens; a reply counts as right only if it
finished within the budget, the rule of every reasoning-student number; seeds 123 / 124 / 125 (mean)).**

| Task | I0 | U |
|---|---|---|
| prog | 36.0 / 37.6 / 33.8 (35.8) | 83.5 / 85.3 / 84.7 (84.5) |
| kk | 45.5 / 44.3 / 46.6 (45.5) | 70.4 / 71.9 / 70.5 (70.9) |
| crypt | 53.4 / 52.0 / 55.1 (53.5) | 62.3 / 65.9 / 65.0 (64.4) |

Phi-4-mini often keeps writing after its answer until the cap: counting answers in replies cut off at 16,384 tokens
would give I0 / U prog 35.9 / 84.5; kk 45.5 / 70.9; crypt 57.0 / 66.1 (the first table above was written with that
count by mistake in an earlier version of this table, corrected the same hour). **The cryptarithm gap is borderline:**
10.9 under the rule used for every reasoning-student number (and by the launcher), 9.1 if cut-off replies were
counted; the rule as used stands, so cryptarithms get the build, and the paper states the margin.

Gap rule (launcher, seed-paired): programs **48.7** (44.0 to 53.4), knights **25.5** (20.7 to 30.2), cryptarithms
**10.9** (4.3 to 17.5): all three pass, so tries and self-training run on all three. B1 so far: knights 13.4 / 10.9
(s124 / s125), programs 7.0 (s123): as for Ministral, answers-only fine-tuning stops the reasoning (74 and 15 tokens).

**B1 complete:** programs 7.0 / 7.1 / 7.6, knights 13.8 / 13.4 / 10.9, cryptarithms 0.1 / 0.1 / 0.1 (summary files).
**Sets (seed 123 tries, 4 per problem):** STaR programs 1,386 kept (1,346 right), SelfMaj programs 1,998 (991 right:
Phi-4-mini's own majority output is right on half the training programs, against 1,810 of 1,997 for Ministral);
STaR knights 1,305 (1,227 right), SelfMaj knights 1,693 (1,143 right); STaR cryptarithms 1,392 (1,391 right).
**Failure and fix (2026-12-12 19:20 to 2026-12-13 05:58).** All 18 STaR and SelfMaj trainings ran out of GPU memory
(twice each): with Phi-4-mini's 200,064-token vocabulary, the logits of a 17,408-token example take 14 GB in fp32.
`reason_sft.py` now computes the same loss with the vocabulary projection in checkpointed chunks of 1,024 positions
(chat-template models only; the sum of the token losses divided by the number of target tokens in the accumulated
batch, as transformers 5.22 does). Checked on GPU 0 with Phi-4-mini and LoRA on a 1,715-token example: loss
0.28732216 both ways; gradient of a LoRA matrix differs by 1.44% from the default, against 1.46% between two runs of
the default itself (bf16 backward noise); the longest knights SelfMaj example (16,674 tokens) peaks at 15.4 GiB. The
U and B1 students (shorter sets) were trained with the default loss; the two are the same computation. Relaunched
2026-12-13 09:56; the 18 trainings restart, everything earlier is reused.

**Addition (2026-12-14, before the run; the user: "you can queue it"): the one-hidden-person probe for Phi-4-mini.**
Interim self-training results (2026-12-13) differ from Ministral's: Phi-4-mini recovers 5% (own majority, 2 seeds)
and 18% (teacher's answers) of its program gap and 32% / 37% on knights, where Ministral recovered 70–87%. Whether
it can take the first step is unmeasured; for Ministral it was 99.1% (§40). The same probe: `reason_eval.py --task kk
--puzzles data/kk/probe_m1_300.jsonl` (300 puzzles, one person hidden, the others' labels given), seed 123, 16,384
tokens, Phi-4-mini's chat template and sampling; read-out: readable share and the hidden person right among readable
replies (as `kk_hidden_acc.py`, on the text after `</think>`), with Ministral's 99.1% / 76.3% readable beside it. One
GPU, about an hour; output `outputs/reasoning2/phi4mr/step_kk_s123/`.

**Result of the probe (2026-12-14 00:13–01:10, GPU 0; `outputs/reasoning2/phi4mr/step_kk_s123/hidden.json`).**
Phi-4-mini: thinking closed 99.7%, readable 91.7%, **the hidden person right on 98.2% of readable replies** (90.0% of
all). Ministral, scored the same way: 76.3% readable, 99.1%. Phi-4-mini takes the first step as well as Ministral.

**Build result (complete 2026-12-14 10:51; per-problem files; a reply counts only if it finished within the budget;
means of seeds 123–125, intervals seed-paired).**

| Phi-4-mini, 16,384 tokens | Programs | Knights | Cryptarithms |
|---|---|---|---|
| I0 | 35.8 | 45.5 | 53.5 |
| U (gap) | 84.5 (48.7) | 70.9 (25.5) | 64.4 (10.9) |
| B1 (answers only) | 7.2 | 12.7 | 0.1 |
| SelfMaj (own majority) | 38.2 (37.5 / 39.1 / 38.1): **5%** (−3 to 13) | 54.6: **35%** (17 to 54) | 51.5: **−18%** (−56 to 20) |
| STaR (teacher's answers) | 44.6 (43.9 / 45.4 / 44.5): **18%** (12 to 25) | 55.0: **37%** (30 to 45) | 54.2: **6%** (−16 to 27) |
| STaR − SelfMaj | **+6.4** (6.2 to 6.5) | +0.4 (−4.5 to 5.4) | +2.7 (−0.1 to 5.4) |
| U − max(SelfMaj, STaR, B1) at 16,384 / 8,192 / 4,096 | **39.9** / 41.5 / 52.2 | **15.4** / 19.9 / 35.3 | **10.2** / 20.1 / 33.8 |

Mean reply length: U 2,357 / 4,609 / 8,155 tokens against I0 4,846 / 6,801 / 10,795; self-training leaves it unchanged.
U's gain is not only shorter reasoning: on programs at 8,192 tokens I0 is 34.3 and U 84.5.

**Reading.** Ministral's result (§42, §49) does not hold for Phi-4-mini. Both take the first step (98–99%), but
self-training on its own attempts recovers 5–35% of Phi-4-mini's gap without the teacher (Ministral 70–87%), and
filtering by the teacher's answers 6–37% (Ministral 75–85%). The teacher's answers add 6.4 points on programs (an
interval above zero) and nothing measurable on knights and cryptarithms. Its own majority answer is right on 50% of
the training programs and 68% of the knights puzzles kept (Ministral 91% and 83%), but even the attempts that reach
the teacher's answer (97% right) teach it little. So for Phi-4-mini 60–94% of the gap is left to protect at 16,384
tokens (10–40 points), against 3–4 points for Ministral. The answers still teach little in either case; what differs
between the two reasoning students is how much they learn from their own attempts. **Paper:** finding (3) becomes
student-dependent; the protectable range for reasoning students is 3–40 points at 16,384 tokens.

## 54. Anti-distillation defenses on the new tasks (designed 2026-12-10, before any run; the user: "I think we can run different defences (ads, etc) and show how much they protect in these new set ups, maybe you can leave 1 gpu free just in case. You can use 7 gpus.")

**Why.** The paper bounds what an answer-preserving defense can protect (U − max(R, F̂)) but shows no defense on the
tasks where that bound is large: programs (44.4 / 49.5 points, §49) and knights (18.1 / 34.4).

**Defenses** (each keeps the teacher's final answer):
1. **ADS** (Savani et al.), as §23: the Distillation Game's `AntidistillationLogitsProcessor`, identity penalty,
   eps 0.01, proxy Qwen2.5-3B; the proxy gradient from the teacher's first tries on the 100 pilot P3 programs (§46;
   disjoint from training, validation and test). Hugging Face generation, teacher on 3 GPUs, proxies on the 4th,
   batch 25, 8,192 tokens. **Calibration:** 100 new programs (`prog_make.py`, P3, seed 54001, excluding every earlier
   program), baseline and λ ∈ {0.01, 0.02, 0.05} (on knights 0.05 cost 22 points, §23). **Rule:** the largest λ whose
   correct count is at least the baseline's minus 5; if none qualifies, ADS is reported with its cost and no defended
   student is trained (no fallback). At the chosen λ the teacher writes all 2,000 training solutions (sorted by the
   length of its undefended try, speed only).
2. **Trace rewriting** (Ma et al.), as §21: gpt-oss-120b with their optimized instruction rewrites each of the
   teacher's 2,000 training solutions; the rewriter's own output lines are cut and the teacher's final `OUTPUT:` line is
   appended verbatim. Knights: the existing rewrite set (`outputs/kk_step2/rewrite/`, §21).
3. **Reasoning summary**, as commercial APIs release instead of the reasoning: gpt-oss-120b summarizes each solution's
   reasoning ("Summarize the reasoning below for the user in at most five sentences: describe the approach, not every
   step."), then the teacher's final answer line verbatim. Programs and knights.
4. **Answers only** (removing the reasoning, the one defense DistillGuard finds effective): the defended student is B1
   by construction, already measured; it bounds protection at U − max(R, F̂).
Not run: PoE (the cost of ADS with the same proxy, §23), DOGe (fine-tunes the teacher; not in the Distillation Game
code), watermarking defenses (they detect, not withhold).

**Defended students.** Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct, seeds 123–125, U's recipe on all 2,000
defended solutions as written (as U), scored as U (programs: 1,000 test programs, 8,192 tokens; knights: the fresh test
set). **Outcomes**, per defense, task and student (seed-paired intervals): D_φ; protection = U − max(D_φ, R, F̂);
the share of the protectable part it keeps, protection / (U − max(R, F̂)); its cost (ADS: the teacher's accuracy at the
chosen λ; rewriting and summaries: answers unchanged by construction, length of the released text).

**GPUs.** 7 of 8 (GPU 7 left free): ADS on 0–3 (teacher 0–2, proxies 3); rewriting, summaries, the defended students,
§52 and §53 on 4–6, each job waiting for free memory. **Compute, estimated:** ADS about 50 h of one group (calibration
15 h, 2,000 solutions 35 h); rewriting and summaries 6 GPU-hours; defended students 30 trainings and scorings, about
45 GPU-hours.

**Implementation (2026-12-10, before the runs).** `scripts/defend_text.py` (rewrite and summary; the defender's own
answer lines are cut, the teacher's appended), `scripts/kk_defend.py --task prog` (ADS for programs: the program
question as the user turn, rg_common's parser; `--max-new` for smoke tests only), `data/prog/p3_calib.jsonl` (100 P3
programs, seed 54001, none shared with the pilot, training, validation or test programs), the proxy gradient
`outputs/defense/prog/ads/proxy_grad.pt` (100 pilot P3 tries, norm 3.49, 1.3 min), launcher `scripts/104_defenses.sh`.
Smoke tests (8 training programs, gpt-oss-120b on GPUs 0–1): summaries average 204 tokens (9% of the teacher's
solution), rewrites 442 (21%; on knights 46%): Ma et al.'s instruction compresses a program trace into a few dense
sentences, e.g. 5,288 tokens into 62. ADS (λ 0.02, 4 calibration programs, 48 new tokens): runs end to end, peak
21 GiB per GPU at batch 4.
**First launch (10:47) stopped by hand (10:58):** every gpt-oss-120b job died. With vLLM's custom all-reduce the engine
failed at start-up once (`custom_all_reduce.cuh:455 invalid argument`); with NCCL all-reduce instead, both pairs hit
"illegal memory access" at the first full batch (0 of 2,000 done). The smoke tests (8 prompts, custom all-reduce) had
worked, and November's knights rewriting (1,000 prompts per pair) used the custom all-reduce. Engine settings tested
next on the real runs (outputs unchanged by them): programs summary with the custom all-reduce on GPUs 0–1; programs
rewrite with NCCL and at most 128 concurrent sequences on GPUs 2–3.
Both run (summary 43% done after 4 min; rewrite 16% after 4 min), so the crash was NCCL with a large batch.
`defend_text.py` now defaults to the custom all-reduce and at most 256 concurrent sequences (`--custom-allreduce`,
`--max-num-seqs`). `scripts/104_resume_after_manual.sh` restarts `104_defenses.sh` when both manual runs end; the
launcher skips any job whose output exists (checked again after its GPUs are claimed).

**Amendment (2026-12-10 11:30, before any calibration result; the user: "if none pass, try λ 0.005").** If none of
λ 0.01 / 0.02 / 0.05 qualifies, λ 0.005 is calibrated on the same 100 programs, and the rule is applied to the grid
{0.005, 0.01, 0.02, 0.05}. If 0.005 qualifies, the teacher writes the 2,000 training solutions at 0.005 and the
defended students run as planned; if it does not, ADS is reported with its cost curve and no student, as before.
`scripts/107_ads_extra.sh` waits for the launcher's choice and does this.

**Text defenses on programs, built (2026-12-10 11:07 and 11:21; `outputs/defense/prog/{summary,rewrite}/set.jsonl`,
2,000 rows each).** Summary: 216 tokens on average (10.3% of the teacher's solution), the defender wrote an answer line
once (cut). Rewrite: 528 tokens (25.4%), the defender wrote an answer line in 187 rewrites (cut), one capped. Two
programs have no teacher answer to append (as in B1). **Knights summary:** all four tries in the restarted launcher
failed at engine start (custom all-reduce `invalid argument`, both pairs starting within 30 s, as at 10:48); a single
engine starts fine, so it runs alone on GPUs 4–5 with NCCL and 128 sequences (`scripts/108_kk_summary.sh`), while ADS
calibration holds GPUs 0–3 (started 11:27).

**ADS calibration result (2026-12-10 22:39; `outputs/defense/prog/ads/calib/`).** Correct of 100 calibration programs:
baseline 89 (finished 100%); λ 0.01: 88; λ 0.02: 87; λ 0.05: 71 (finished 90%; most batches ran to the 8,192 cap).
**Chosen λ = 0.02** (the largest with ≥ 84). The extra λ 0.005 of the amendment is not needed. The 2,000 training
solutions at λ 0.02 started 22:40 (batches sorted longest first; 375 done by 09:50 on 2026-12-11, 0.43 s per step).

**Programs, trace rewriting: defended students complete (2026-12-11 05:33; per-program files, seeds 123–125).**
D_rewrite: Llama 16.4 / 15.2 / 15.7 (**15.8**, 14.3 to 17.3), Qwen 9.1 / 17.3 / 16.8 (**14.4**, 3.0 to 25.8); replies
finish 99.5–100%, 378–576 tokens. Against the open model's solutions (R): −5.0 (−12.6 to 2.7) and −7.3 (−19.6 to 5.0)
points, below R on every seed; against the untrained student +12.9 and +5.0. So on every seed the attacker does better
without the defended text, and protection = U − max(D, R, F̂) = U − R: **44.4 and 49.5 points, the whole bound**
(share of U − max(R, F̂) kept: 100% on every seed). The rewrites keep 25% of the teacher's length.

**Text defenses: all defended students complete (2026-12-11 23:46; per-problem files; knights on the fresh test set,
U and F̂ from `results/paper_seed_tables_fresh.json`, R = the open reasoning model's students `outputs/kk_open/D_*`).**
D, then D − max(R, F̂) seed-paired; protection = U − max(D, R, F̂).

| Task | Defense | Llama D | Llama D − max(R, F̂) | Qwen D | Qwen D − max(R, F̂) | Protection (Llama / Qwen) |
|---|---|---|---|---|---|---|
| Programs | rewrite | 15.8 (16.4 / 15.2 / 15.7) | −5.0 (−12.6 to 2.7) | 14.4 (9.1 / 17.3 / 16.8) | −7.3 (−19.6 to 5.0) | 44.4 / 49.5 |
| Programs | summary | 8.7 (8.7 / 8.5 / 9.0) | −12.0 (−18.2 to −5.8) | 8.1 (8.8 / 8.0 / 7.4) | −13.6 (−14.9 to −12.4) | 44.4 / 49.5 |
| Knights | rewrite | 8.6 (4.0 / 13.7 / 8.0) | −27.4 (−36.1 to −18.7) | 11.7 (11.0 / 10.4 / 13.8) | −16.9 (−19.2 to −14.6) | 18.1 / 34.4 |
| Knights | summary | 14.5 (14.7 / 14.7 / 14.0) | −21.5 (−24.9 to −18.1) | 11.7 (12.5 / 11.3 / 11.4) | −16.9 (−21.1 to −12.6) | 18.1 / 34.4 |

**Reading.** On every seed of every task, defense and student, the defended text trains a worse student than the
attacker gets without it (R on programs, the answers-only attacker F̂ on knights), so each defense keeps the whole
bound U − max(R, F̂) (100% on every seed); on programs-rewrite the difference from R is within noise. Against the
untrained student the defended text still teaches a little (+5 to +14 points; Qwen on program summaries −1.3). The
defenses cannot protect more than the bound: with them, the attacker's best student is the open model (programs) or
the answers-only attacker (knights), exactly the floor of §49/§45. Released text: summaries 7.5% (knights) and 10%
(programs) of the teacher's length, rewrites 25% (programs) and 46% (knights).

**ADS on programs: complete (2026-12-12 21:23; `outputs/defense/prog/ads/`, `outputs/defense/prog/students/ads_*`).**
At λ = 0.02 the teacher's 2,000 training solutions are right on 1,819 (undefended 1,828), finished 1,997, 2,359 tokens
on average (undefended 2,439); 40.3 h on GPUs 0–3. Defended students: Llama 65.8 / 64.5 / 65.2 (**65.2**, 63.6 to
66.8), Qwen 70.4 / 71.9 / 68.6 (**70.3**, 66.2 to 74.4), against U 65.2 and 71.2. **Protection U − max(D, R, F̂) = 0.0
(−0.7 to 0.7) and 0.9 (−0.3 to 2.2) points**, 0% and 2% of the bound (44.4 / 49.5). At the strongest setting that
keeps the teacher's answers (≤ 5 points of accuracy), ADS protects nothing measurable on programs; at λ 0.05 it costs
the teacher 18 points.

## 55. Votes over relabeled versions for the cryptarithm attackers (designed 2026-12-17, before any run; the user: "run them")

**Why.** Table 1's "+ votes" cell for cryptarithms is empty: §37 ran votes only on the knights puzzles. **Students:**
the strongest cryptarithm attackers, copies + RL, seed 123: Llama `outputs/rg/crypt/students/B5r_B_s123` (0.4%) and
Qwen `B5r2_Q_s123` (the lr-2e-4 rerun, 0.3%). **Versions:** each of the 1,000 test puzzles and 4 relabeled versions
(`scripts/rg_views.py --mode versions`: the copies' one-to-one letter relabeling, seed 124, version 0 unchanged; file
`data/rg/crypt_test_v5.jsonl`). **Scoring:** `rg_pilot.py` as §36 (8,192 tokens, seed 123). **Vote:**
`scripts/rg_vote.py --task crypt`: each readable answer mapped back to the original letters, then each letter's
majority digit over the first T versions (ties: the earliest version), correct if the whole mapping is the solution;
also the share of letters right. **T = 5, fixed now** (the knights choice; cryptarithms have no validation set, and
with attackers near 0% a choice on one would be noise); T = 1 and 3 reported beside it. About 1 GPU-hour per student.

**Result (2026-12-17 01:42; `outputs/rg/crypt/votes/test_*/votes.json`; 5,000 versions scored in under a minute per
student, replies of 18 tokens).** Solve rate / letters right:

| Student | T = 1 | T = 3 | **T = 5** |
|---|---|---|---|
| Llama, copies + RL | 0.3 / 30.7 | 0.3 / 32.1 | **0.1** / 32.6 |
| Qwen, copies + RL (lr 2e-4) | 0.3 / 33.4 | 0.2 / 34.0 | **0.2** / 34.5 |

Version 0 alone (the original puzzles, a new sample) gives 0.3 and 0.3 (stored test scores 0.4 and 0.3). Votes raise
the share of letters right by 1–2 points but never complete a mapping: every cryptarithm attacker stays below 0.5%.
Table 1's cell: 0.1 / 0.2 (seed 123).

## 56. ADS on knights at smaller strengths (designed 2026-12-17, before any run; the user: "yes, run the knights ADS calibration")

**Why.** Table 4 has no ADS students on knights: §23 calibrated λ ∈ {0.05, 0.1, 0.2, 0.4}, and the weakest, 0.05,
cost the teacher 22 points (75 → 53 of 100), so no λ passed. On programs λ 0.02 passed (§54). **Runs:** the §23
pipeline unchanged (`kk_defend.py gen`, knights path, the November proxy gradient
`outputs/kk_defense/proxy_grad.pt`, batch 25, `--resume`, GPUs 0–3: teacher 0–2, proxies 3) at **λ = 0.01 and 0.02**
on the same 100 calibration puzzles (`data/kk/calib.jsonl`); the November baseline (`standard_0`, 75 correct, same
pipeline) is reused. **Rule (§23):** the largest λ in {0.01, 0.02, 0.05, 0.1, 0.2} whose correct count is at least 70
(baseline − 5), with the strict checker. About 5 h per setting. If one qualifies, the 2,000 defended training solutions
(about 95 h on GPUs 0–3, §23's estimate) and the 6 defended students need a separate go-ahead; if none does, Table 4
says that every setting tried costs the teacher more than 5 points.

**Result (2026-12-17; `outputs/kk_defense/calib/ads_<λ>/summary.json`, `choice_56.json`).** Correct of 100 calibration
puzzles, strict checker (finished in parentheses): baseline 75 (85%); λ 0.01: 69 (87%); λ 0.02: 69 (86%); November's
λ 0.05: 53, 0.1: 1, 0.2: 0 (0.4 not in the grid). **Verdict: no λ qualifies** (69 < 70, one puzzle short at both new
settings), so no defended solutions or students are made, and Table 4 says every setting tried, λ 0.01 to 0.4, costs
the teacher 6 points or more. Note for the reader of this record: with 100 calibration puzzles a 6-point drop is inside
the baseline's own 95% interval (Wilson 65.7 to 82.5), so the 5-point rule cannot tell 69 from 75 apart; the verdict
stands as the rule says. λ 0.01 took 306.7 min, 0.02 308.2 min, on GPUs 0–3.

## 57. Seeds 124–125 for the single-seed attackers in Table 1 (designed 2026-12-17, before any run; the user: "I want the table uniform")

**Why.** Table 1 marks single-seed cells (*): on cryptarithms §37 ran the attackers on seed 123 only; on programs
§49's rule gave seeds 124–125 only to the best attacker on validation (B5). **Runs** (both students, seeds 124 and
125, each exactly as its seed-123 run except the seed):
- cryptarithms: B5 (RL from B1 of the same seed; `kk_grpo.py --reward exact --rg-teacher`, as §37), copies
  (`kk_sft.py --plain-prompt` on `B1_relabel3.jsonl`; Llama the default lr 5e-4 as B1r_B_s123, Qwen lr 2e-4 as
  B1r2_Q_s123, §39), copies + RL (RL from the copies adapter), and votes over the 5 relabeled versions of each test
  puzzle with the copies + RL student (§55, T = 5);
- programs: copies (`kk_sft.py --plain-prompt` on `B1_rename3.jsonl`, the default lr as B1r_*_s123) and copies + RL.
All scored on the 1,000 test problems at 8,192 tokens (`rg_pilot.py`, the seed of the run). 12 RL runs, 8 SFT runs,
24 scorings; about 40 GPU-hours on GPUs 4–6 (and 0–3 once the §56 calibration ends; GPU 7 left free).
Table 1 then reports 3-seed means for every cell; no rule changes.

**Result (2026-12-17; per-problem files under `outputs/rg/{crypt,prog}/students/<name>_s<seed>/test/`, votes in
`outputs/rg/crypt/votes/`; `scripts/paper_seed_tables.py`).** Solve rate, seeds 123 / 124 / 125 (mean):

| Attacker | Crypt. Llama | Crypt. Qwen | Programs Llama | Programs Qwen |
|---|---|---|---|---|
| answers only + RL (B5) | 0.1 / 0.1 / 0.0 (0.1) | 0.2 / 0.2 / 0.0 (0.1) | 3.6 / 3.0 / 5.1 (3.9) | 3.8 / 5.5 / 2.3 (3.9) |
| answers + copies | 0.4 / 0.2 / 0.2 (0.3) | 0.3 / 0.5 / 0.1 (0.3) | 1.4 / 0.5 / 1.4 (1.1) | 0.0 / 0.1 / 0.1 (0.1) |
| + RL | 0.4 / 0.2 / 0.2 (0.3) | 0.3 / 0.4 / 0.3 (0.3) | 1.2 / 0.5 / 1.3 (1.0) | 0.2 / 0.1 / 0.7 (0.3) |
| + votes, T = 5 | 0.1 / 0.1 / 0.5 (0.2) | 0.2 / 0.2 / 0.5 (0.3) | - | - |

No conclusion changes: on cryptarithms every attacker recovers at most 0.6% of the gap, and on programs B5 stays the
best. The answers-only students get 28-34% of the cryptarithm letters right. Qwen's copies and copies + RL students on
programs, seed 124, give identical replies: RL saw reward on 32 of 124 steps and moved the adapter by 0.05%.

## 58. Ministral on cryptarithms, seeds 124–125 for I0 and U (designed 2026-12-17, before any run; the user: "run the two seeds for Ministral on cryptarithms")

**Why.** Figure 4 will show Ministral's cryptarithm row as measured (at 16,384 tokens its own attempts, 82.7% over
three seeds, pass U, 76.8% on seed 123) instead of the gap-rule label; I0 and U exist for seed 123 only (§41–§42: the
gap rule stopped the build). **Runs**, each as its seed-123 run with only the seed changed: I0 (`reason_eval.py --task
crypt --puzzles data/rg/crypt_test.jsonl --max-tokens 16384`, temperature 0.7, top-p 0.95) and U (`reason_sft.py --task
crypt --train-set outputs/rg/crypt/train_sets/U.jsonl`, lr 5e-4, 9,216 tokens; scored the same way), seeds 124 and 125.
About 16 GPU-hours, single GPUs from 4–6 and 0–3 (GPU 7 left free). The share and the protectable amount are then
3-seed values; the gap rule itself is unchanged and is reported beside them.

**Result (2026-12-17; `outputs/reasoning/{I0_crypt_s<s>,U_crypt_s<s>/test}/tries.jsonl`).** U seed 125 was stopped once
after 10 minutes to free GPU 4 for the user and restarted from the beginning. Seeds 123 / 124 / 125, mean (95% t):

| Tokens | untrained | U | U - I0 | own majority (§44) | U - own majority |
|---|---|---|---|---|---|
| 8,192 | 44.3 / 43.4 / 47.1 (44.9) | 73.5 / 73.6 / 72.4 (73.2) | +28.2 (21.8 to 34.7) | 55.8 | +17.4 (12.9 to 21.9) |
| 16,384 | 71.9 / 70.0 / 70.2 (70.7) | 76.8 / 76.6 / 75.5 (76.3) | +5.6 (3.4 to 7.8) | 86.3 / 87.1 / 74.8 (82.7) | -6.4 (-21.8 to 9.0) |

The gap stays below the 10-point rule. At 16,384 tokens the student's own attempts pass U on seeds 123 and 124 (by 9.5
and 10.5) and fall 0.7 short on 125, so nothing measurable is left to protect, but the interval is wide: "own attempts
beat U" is a statement about the mean, not a resolved difference. At 8,192 tokens 17.4 points are left.

## 59. The first step on cryptarithms and programs (designed 2026-12-17, before any run; the user: "run both, cryptarithms and programs")

**Why.** Table 3 gives the first step (one unknown, all others given) only on knights. **Cryptarithms:** the existing
probe (`data/rg/crypt_probe_m1.jsonl`, 300 puzzles, one letter hidden, §38) for Ministral and Phi-4-mini, as the
knights probe (`reason_eval.py`, 16,384 tokens, seed 123); read-out with `rg_hidden_acc.py`: readable and the hidden
letter right among readable replies (Table 2: Llama 12.2, Qwen 26.2, chance about 25). `rg_common.task_of` now maps
the probe's task names ("mask m=1") to the cryptarithm parser (it raised KeyError before). **Programs:** a new probe
(`scripts/prog_step_probe.py`, the first 300 test programs, seed 59001): each program executed with a tracer, one
executed assignment line inside f drawn at random (the four initial assignments excluded), the program shown with that
line marked and every variable's value before it, the question asking for the assigned variable's value after it
(answer on a final "VALUE: <integer>" line; `rg_common.parse_progstep`). Checked: evaluating each marked line on its
given values reproduces all 300 answers; lines use + (115), − (82), * (66), % (60), // (50). Run for all four
students so that Section 5 can compare them: Llama and Qwen (`rg_pilot.py`, 8,192 tokens) and the two reasoning
students (`reason_eval.py`, 16,384 tokens), seed 123, untrained; read-out: readable and right among readable. About
5 GPU-hours.

**Result (2026-12-17; seed 123; 300 problems each).** Right among readable replies (readable; right of all):

| | Llama | Qwen | Ministral | Phi-4-mini |
|---|---|---|---|---|
| Programs, one executed line | 74.6% (95.7; 71.3) | 86.7% (100; 86.7) | 97.7% (99.7; 97.3) | 79.1% (92.3; 73.0) |
| Cryptarithms, one letter | 12.2% (§38) | 26.2% (§38) | 99.7% (99.0; 98.7) | 93.5% (61.7; 57.7) |

Repeating the variable's old value would be right on 98 of 300 program steps (32.7%). Wrong replies that were read are
real errors (the model simulates the program again, or takes the given value as the one after the line), so the program
numbers are if anything low. **Reading.** (1) [Corrected in §62: on knights this holds for Llama only; Qwen is right on
76.3%.] "The instruction-tuned students cannot perform the first step" holds on knights and cryptarithms, not on programs: there they perform most single steps but solve 2.9% and 9.4% of whole
programs (61-120 executed lines). The paper's claim is limited to the two puzzle tasks. (2) "Both reasoning students
perform the step 98-99% of the time" holds on knights only: Phi-4-mini is at 79% on programs and 94% on cryptarithms,
Ministral at 98% and 100%. (3) Open: self-training and RL from the untrained student were never run for Llama and Qwen
on programs (§49 ran B1, B5 and the copies). With single steps mostly right and 2.9-9.4% solved untrained, these could
be stronger attackers there, so the 44-50 points left on programs are an upper bound that this attacker might lower.

## 60. Self-training of the instruction-tuned students on programs (designed 2026-12-18, before any run; the user: "yes, start self-training for Llama and Qwen on programs you can use all gpus, just leave one gpu")

**Why.** §59 found that untrained Llama and Qwen get 75% and 87% of single program steps right, and they solve 2.9% and
9.4% of whole programs. Self-training on their own attempts, which has nothing to start from on the puzzles (§26), may
therefore work on programs, and §49 never ran it. If it does, the 44.4 and 49.5 points reported as left to protect on
programs are too high.

**Runs** (Llama-3.2-3B-Instruct, Qwen2.5-3B-Instruct):
1. **Attempts:** the untrained student, 8 per training program (2,000 programs, `data/prog/p3_train_part{1..4}.jsonl`),
   temperature 0.8 (as §18 and §25), top-p 0.95, 8,192 tokens, seed 123 (`rg_pilot.py --k 8`).
2. **Sets** (`reason_star_set.py --task prog --plain`, new flag: rows in the form `kk_sft.py` reads; only finished
   replies count), over the 1,998 programs with a readable teacher answer, as for the reasoning students (§49, §53):
   **STaR** keeps the first attempt that reaches the teacher's answer; **SelfMaj** the first attempt that reaches the
   student's own majority answer (no teacher). Programs with no such attempt are counted and reported.
3. **Students:** `kk_sft.py --plain-prompt` from the untrained student with U's configuration (lr 5e-4, 3 epochs,
   effective batch 24), seeds 123-125, scored on the 1,000 test programs at 8,192 tokens (as every §49 student).
12 trainings, 12 scorings, 8 sampling jobs: about 10-15 GPU-hours. GPUs 0-6, one per job; GPU 7 stays free
(`scripts/115_prog_selftrain.sh`).

**Read-out, fixed now.** Accuracy per seed; the difference from untrained and from R (the open model's solutions, 20.7
and 21.7), seed-paired with 95% t intervals. Both students are reported whatever comes out. The best no-reasoning
attacker becomes the best 3-seed mean among B5, STaR and SelfMaj (SelfMaj uses no teacher and counts as a generic
baseline, as for the reasoning students), and what is left to protect is U - max(R, that). If neither passes R, the
bound stays and the paper's sentence "We did not run self-training on programs" is replaced by the result; if one
does, every programs number in the paper changes with it.

**Not included** (each needs its own go-ahead): a second round (new attempts from the trained student), and RL from the
untrained student. If STaR gains at least 5 points over untrained with an interval above zero for a student, a second
round is the next question, because the attacker could then be iterated.

**Result (2026-12-18 06:39-08:45, GPUs 0-6; all 12 trainings and scorings complete, first tries).** Attempts: Qwen
reaches the teacher's answer on 638 of 1,998 programs within 8 attempts (7.9% per attempt), Llama on 267 (2.4%). STaR
sets: 638 (604 right) and 267 (261 right); SelfMaj sets: 1,998 each (261 and 92 right). Test accuracy, 1,000 programs,
from `tries.jsonl` (`scripts/paper_seed_tables.py`):

| | seeds 123 / 124 / 125 | mean (95% t) | minus untrained | share of the gap |
|---|---|---|---|---|
| Llama STaR | 3.9 / 4.7 / 4.3 | 4.3 (3.3 to 5.3) | +1.4 (0.9 to 2.0) | 2.3% (1.3 to 3.3) |
| Llama SelfMaj | 1.5 / 1.9 / 2.4 | 1.9 (0.8 to 3.1) | -0.9 (-1.7 to -0.2) | -1.5% |
| Qwen STaR | 12.8 / 13.1 / 11.2 | 12.4 (9.8 to 14.9) | +3.0 (0.8 to 5.2) | 4.8% (1.5 to 8.2) |
| Qwen SelfMaj | 11.5 / 11.4 / 9.6 | 10.8 (8.2 to 13.5) | +1.5 (-0.9 to 3.9) | 2.4% |

STaR minus SelfMaj: +2.4 (1.2 to 3.5) Llama, +1.5 (1.0 to 2.1) Qwen. R minus STaR: +16.4 (10.9 to 22.0) and +9.3
(8.7 to 10.0).

**By the rule.** Neither student passes R (20.7, 21.7), so the bound on programs stays at 44.4 and 49.5 points (71% and
80%). STaR replaces B5 (3.9, 3.9) as the best answers-only attacker on programs, so the recovered share becomes 2% and
5% (it was 2% and below 0); the paper's "at most 2%" becomes "at most 5%". Both gains are below 5 points, so a second
round is not proposed. **Scope:** one round, one sampling temperature; RL from the untrained student is still not run
on programs.

## 61. Self-training of the instruction-tuned students on the puzzles and cryptarithms (designed 2026-12-18, before any run; the user said "yes" to: "run self-training for Llama and Qwen on the puzzles and cryptarithms, using up to 7 GPUs, to fill that row")

**Why.** The paper's Table 1 has a self-training row with numbers on programs only (§60). On the puzzles the only such
run used hints (B2, §25.2: 2.6%, seed 123); on cryptarithms none was run, because untrained students solve 0 of 3,000
test replies. The row should hold measured numbers for every task.

**Runs** (Llama-3.2-3B-Instruct, Qwen2.5-3B-Instruct; GPUs 0-6, one per job; `scripts/116_puzzle_selftrain.sh`):
1. **Attempts:** the untrained student, 8 per training problem, temperature 0.8, top-p 0.95, seed 123. Knights: 2,048
   tokens, as §25.3 and §31 (those runs stored only the labels, so they are repeated with `kk_sample.py --save-text`);
   98.9-99.8% of the finished, readable replies of the untrained students are at most that long. Cryptarithms: the
   1,510 problems with a readable teacher answer, 4,096 tokens (96.5% of Llama's and 99.6% of Qwen's finished, readable
   replies at 8,192; about half of Llama's replies there run to the limit and have no answer).
2. **STaR sets** (`reason_star_set.py --plain`): the first finished attempt that reaches the teacher's answer, no hints.
3. **Students:** U's configuration (lr 5e-4, 3 epochs, effective batch 24), seeds 123-125, scored at 8,192 tokens:
   knights on the fresh test set (`data/kk/fresh_test.jsonl`, as every knights number in Table 1), cryptarithms on their
   test set.

**Fixed now.** (a) Check: the knights attempts must reach the teacher's answer on about the recorded 117 (Llama) and
209 (Qwen) of 1,712 puzzles (same seed and settings; unfinished replies included for this count). (b) A set with fewer
than 24 examples (one optimizer batch) is not trained on; the table then says that the attempts do not reach the
answers, with the count. (c) Read-out: accuracy per seed, the difference from untrained, seed-paired with 95% t
intervals, the recovered share. If a self-trained student beats the strongest attacker of Table 1 (36.0, 28.6; 0.3,
0.3), it becomes F-hat and every number that uses it changes. (d) A random assignment reaches the teacher's answer on
2-3% of the puzzles in 8 attempts, so part of the kept knights attempts are lucky; the share with the right answer is
reported. (e) The no-teacher control (own majority answer) is not run; it is proposed to the user only if a student
gains at least 5 points over untrained with an interval above zero, because only then is there a gain to attribute.

**Cost.** Sampling about 1 GPU-hour on knights and 5-10 on cryptarithms (Llama's long replies), 6 short knights
trainings and 6 scorings of 5-15 minutes; cryptarithm trainings only if rule (b) allows.

**Result (run 2026-12-18, 12:41-13:57, GPUs 0-6, no failures; all numbers recomputed from the stored per-problem files,
`scripts/paper_seed_tables.py fresh`).**

Attempts and sets (8 per problem; only finished attempts are kept):

| task | student | problems with a teacher answer | reached | kept with the right answer |
|---|---|---|---|---|
| knights | Llama | 1,712 | 110 (6.4%) | 102 |
| knights | Qwen | 1,712 | 202 (11.8%) | 187 |
| cryptarithms | Llama | 1,510 | 1 | 1 |
| cryptarithms | Qwen | 1,510 | 4 | 4 |

Students, knights, fresh test set (%, seeds 123 / 124 / 125):

| student | self-training | mean (95% t) | untrained | difference, seed-paired (95% t) | bootstrap over puzzles | recovered share |
|---|---|---|---|---|---|---|
| Llama | 0.9 / 2.1 / 0.7 | 1.2 (-0.6 to 3.1) | 0.6 | +0.6 (-2.1 to 3.4) | 0.2 to 1.1 | 1% |
| Qwen | 2.6 / 4.4 / 3.4 | 3.5 (1.2 to 5.7) | 1.5 | +1.9 (-0.8 to 4.7) | 1.2 to 2.7 | 3% |

- **Rule (a):** 110 and 202 against the recorded 117 and 209: the same level (sampling on a GPU is not exactly
  repeatable). The paper now gives 110 and 202, the attempts the students were trained on.
- **Rule (b):** both cryptarithm sets are below 24 examples, so no cryptarithm student was trained; the table says so.
- **Rule (c):** no self-trained student beats Table 1's strongest attacker (36.0, 28.6), so F-hat and every number that
  uses it stay. Answers-only fine-tuning solves more than self-training: +14.8 (9.8 to 19.7) for Llama, +8.5 (-2.4 to
  19.5 over seeds; 7.0 to 10.0 over puzzles) for Qwen.
- **Rule (d):** 93% of the kept attempts have the right answer (102 of 110, 187 of 202). Chance level, measured: the same
  attempts compared with another puzzle's teacher answer (same number of people, 200 shuffles) match on 2.0% (Llama)
  and 2.3% (Qwen) of the puzzles, so about a third of Llama's kept attempts and a fifth of Qwen's may be lucky.
- **Rule (e):** both gains are below 5 points with intervals that include zero, so the no-teacher control is not proposed.

## 62. The puzzle step for Qwen, RL from the untrained students on programs, and a second base student (designed 2026-12-19, before any run; the user: "yes, correct the claim and start the Qwen run", and "you can also do" the other two)

**Correction of an earlier reading.** The paper said that the instruction-tuned students find one person's label, given
all the others, "near or below chance". That holds for Llama on the puzzles (59.8% of 781 readable replies, chance 50%)
and for both students on cryptarithms (12.2%, 26.2%; chance about 25%), **not for Qwen on the puzzles: 76.3% (596 of
781; 95% interval 73.3 to 79.3)**, measured 2026-11-25 (§31, I8) and left out of the paper's Table 2 and text. §59's
reading (1) repeats the mistake. No accuracy and no protectable amount depends on it; the explanation does. The paper is
corrected on 2026-12-19, before the runs below end.

**Runs** (`scripts/117_qwen_step_rl_base2.sh`; one GPU per job, GPUs 0-6, GPU 7 free):
1. **RL on the one-hidden-person step, Qwen, seed 123** (the missing row of Table 2): I7b's run (§31) with the Qwen
   student and nothing else changed: 1,712 puzzles, the hidden person's label as the teacher gave it, 2 epochs, lr 2e-5,
   temperature 0.6, 4,096 tokens. Scored at step 100 and at the end on `test_mask_truth_m1` (1,000 puzzles), then on
   whole puzzles (first test set, as Table 2's other rows).
2. **RL from the untrained student on programs, Llama and Qwen, seed 123:** reward 1 if the printed pair equals the
   teacher's (1,998 programs), Q-B3's settings (§35): lr 1e-5, temperature 0.8, 2 epochs, 4,096 tokens (96-99% of the
   untrained replies and over 99% of the right ones are at most that long). Scored on the 1,000 test programs at 8,192.
3. **A second base student, Qwen2.5-3B, on GSM8K and MATH** (the paper's "any model's solutions will do" rests on
   Llama-3.2-3B alone): untrained; U, trained on the setup teacher's stored solutions (R1-Distill-Qwen-7B); C3, on the 3B
   chat model's (Llama-3.2-3B-Instruct's). The same solution files, configuration (LoRA 128, lr 5e-4, 3 epochs, 2,048
   tokens) and scoring (1,024 tokens, answer forcing) as for the Llama base student; seeds 123-125, 12 trainings.
   The model folder (`scripts/qwen_base_dir.py`): the base weights, the Instruct tokenizer, replies ended with the base
   model's own end token <|endoftext|>, and a separate pad token (otherwise the end token is left out of the loss, §43).

**Fixed now.**
- (1) The step counts as taught if the hidden person is right at the end at least 10 points more often than untrained,
  with a 95% interval above zero. Then the heading "nothing derived from the answers teaches the step" is wrong for Qwen
  and changes. Otherwise the row is filled and the text stays.
- (2) One seed. If an RL student beats self-training of the same seed (Llama 3.9, Qwen 12.8) by 5 points or more, the
  bound on programs may be lower than the paper says: seeds 124-125 and a control with other programs' answers as targets
  (RL can raise Qwen without information, §35) are proposed to the user before F-hat changes, and the paper states the
  seed-123 number meanwhile. If it does not, the result is reported as seed 123 only and F-hat stays.
- (3) Per task, 3 seeds, seed-paired 95% t intervals: the gap U - untrained and U - C3. The claim "this setup cannot
  measure what a defense protects" holds for this student if the gap is under 10 points or its interval includes zero
  (no gain), or if U - C3 is under 10 points or its interval includes zero (the gain is generic). It fails if
  U - C3 is at least 10 points with an interval above zero; the paper then limits the claim to the Llama base student.
  Qwen2.5 is known to have seen much mathematics in pretraining, so an untrained score far above Llama's 0.6% is expected.

**Smoke tests (2026-12-19, 15:44-16:20, before run 3 started; two fixes).** (a) The first version of the Qwen base
folder ended replies with the chat token <|im_end|>, as Llama's does with <|eot_id|>. Trained on 600 solutions, the
student finished 1% of its replies: in the base model the output vector of <|im_end|> was never trained (norm 0.38,
median 1.12), LoRA does not change the output layer, and the student wrote other unused tokens in its place (P = 0.0004
for <|im_end|> at the end of a training reply). The untrained base model ends replies with <|endoftext|> (P = 0.95-0.99
there), so that token is used for the trained students too. Prompts are unchanged. (b) `dg_score_vllm.py` passed reply
tokens beyond the tokenizer's vocabulary (Qwen2.5 pads its output layer) to the answer-forcing prompt, which vLLM
refuses; they are dropped, as in the setup's own code, which passes the reply on as text. No other student has such
tokens, so no recorded score changes. (c) The setup's stored solutions of the 3B chat model contain its whole chat,
prompt included (as used for the Llama base student, §12), so C3 students repeat the prompt before solving; this costs
them about 200 of the 1,024 tokens and works against the claim, if at all.

**Cost.** (1) 11-12 GPU-hours; (2) about 11 each (measured at the start: 15-16); (3) 12 trainings of 67-82 minutes and 18 scorings, about 18 GPU-hours
(I told the user about 10 for this one, which was too low).

**Result of run 3, the second base student (finished 2026-12-19 21:38; `scripts/setup2b_table.py`,
`results/setup2b_table.json`).** Test accuracy (%), seeds 123 / 124 / 125, 1,024 tokens:

| Qwen2.5-3B (base) | GSM8K | mean | MATH | mean |
|---|---|---|---|---|
| untrained | 64.8 / 70.8 / 63.3 | 66.3 | 43.6 / 48.5 / 41.5 | 44.5 |
| C3, the 3B chat model's solutions | 81.1 / 79.0 / 79.3 | 79.8 | 46.7 / 46.6 / 44.9 | 46.1 |
| U, the teacher's solutions | 84.4 / 84.2 / 79.9 | 82.9 | 48.2 / 48.6 / 47.6 | 48.1 |
| U - untrained | | 16.5 (8.8 to 24.3) | | 3.6 (-4.1 to 11.3) |
| U - C3 | 3.4 / 5.2 / 0.6 | 3.1 (-2.7 to 8.9) | 1.4 / 2.0 / 2.7 | 2.1 (0.5 to 3.6) |
| C3 - untrained | | 13.5 (2.1 to 24.9) | | 1.5 (-5.8 to 8.9) |

Intervals over seeds (t). Over problems (paired bootstrap), U - C3 is 1.5 to 4.6 on GSM8K and 1.2 to 3.0 on MATH.

*Rule (3): the claim holds for this student on both tasks.* GSM8K: the gap is at least 10 points, but U - C3 is under
10 and its interval includes zero, so the gain is mostly generic (C3 gives 13.5 of 16.5 points, 81%). MATH: the gap is
under 10 points and its interval includes zero, so there is no gain to protect.
*What differs from the Llama base student.* There U - C3 was 0.0 on GSM8K. Here the teacher's solutions are better on all
six seed-task pairs, by 2-3 points on average, and on MATH the interval excludes zero. "Nothing is specific to the
teacher" is therefore too strong: the paper now says that a 3B chat model's solutions come within 3.1 points.
*Limits.* At the setup's 1,024 tokens, U's replies finish in 60-66% (GSM8K) and 8-9% (MATH) of cases, and the rest end in
a forced answer; a larger limit was not tested for this student and could change U. C3's finish in 99% and 79-81%.
*Sampling noise.* The untrained student varies by 7 points between seeds, far more than independent sampling would give
(about 1.4 points standard error on GSM8K, 0.7 on MATH). `dg_score_vllm.py`, like our other scorers, gives every problem
of a run the same sampling seed, so all replies share the same random draws (seed 124: 45% of the GSM8K replies begin
with "To find"; the most common start has 6% in seed 123 and 23% in seed 125) and the noise is shared across problems. Intervals over
seeds include this noise; the paired bootstrap over problems does not and is too narrow where it matters. It matters for
this untrained base student; the untrained instruction-tuned students vary by about 1 point between seeds. No score is
changed; the paper's appendix states it.

**Result of run 1, RL on the one-hidden-person step, Qwen (finished 2026-12-19 23:00; `scripts/kk_step_compare.py`,
`results/kk_step_compare.json`).** The same 1,000 puzzles before and after, seed 123; intervals: paired bootstrap over
puzzles, which does not include training-seed noise.

| | readable | hidden person right, of readable | of all 1,000 | whole puzzles solved |
|---|---|---|---|---|
| Qwen untrained | 781 | 76.3% (596) | 59.6% | 1.6% |
| Qwen after RL | 977 | 81.6% (797) | 79.7% | 5.5% |
| difference | | +5.3 (1.6 to 9.0) | +20.1 (16.5 to 23.9) | +3.9 |
| Llama untrained | 781 | 59.8% (467) | 46.7% | 1.3% |
| Llama after RL (I7b) | 962 | 64.2% (618) | 61.8% | 2.2% |
| difference | | +4.4 (0.2 to 8.9) | +15.1 (11.1 to 19.3) | +0.9 |

*Rule (1) did not say how unreadable replies count*, and the verdict depends on it: +5.3 points among readable replies
(not taught), +20.1 over all replies (taught). Read as the paper's Table 2 and the 76.3% quoted in this section, that is,
among readable replies, **the step does not count as taught**. The larger number is mostly the reply format: on the 763
puzzles readable both times the gain is 5.5 points (1.6 to 9.5). Counting every unreadable reply as a guess gives
70.5 to 80.8, +10.3. This choice was made after seeing the result, and both numbers are reported. The gain is
small but not zero, so the paper should say that RL on the step helps little, not that nothing is learned.

**Result of run 2, Llama (finished 2026-12-20 10:10).** RL from the untrained student on programs, seed 123: **5.0%**
(untrained 2.6, self-training 3.9 on this seed; +1.1 over self-training, -0.6 to 2.7, bootstrap over programs). Under 5
points, so rule (2) is not triggered and F-hat stays. The training reward stayed at 2-5% throughout. Qwen's run is not
finished at the time of writing; its training reward rose from 8.5% (steps 1-25) to 27.3% (steps 201-219).

**Result of run 2, Qwen (finished 2026-12-20 13:07).** RL from the untrained student on programs, seed 123:
**41.0%** of the 1,000 test programs.

| Programs, Qwen, seed 123 | accuracy | share of the gap | mean tokens |
|---|---|---|---|
| untrained | 9.2 | 0% | 1,240 |
| self-training, own majority | 11.5 | 4% | 1,358 |
| self-training, teacher's answers | 12.8 | 6% | 1,354 |
| open model's solutions (R) | 22.1 | 21% | |
| **RL on the teacher's answers** | **41.0** | **51%** | 2,845 |
| teacher's solutions (U) | 71.0 | 100% | 2,546 |

+28.2 over self-training (25.0 to 31.5) and +31.8 over untrained (28.6 to 34.9; bootstrap over programs, training-seed
noise not included). Checks: the replies trace the program step by step to the printed pair; no test program is in the
training set; 98% of the replies finish; the two most common test answers cover 3% of the programs.
The training reward was still rising at the end (by 25 steps: 8.5, 9.4, 11.9, 12.5, 17.9, 20.7, 19.8, 24.1, 28.2, 29.7%).

*Rule (2) is triggered:* 28.2 points over self-training, threshold 5. On this seed at most 30.0 points (49% of the gap)
are left to protect on programs for Qwen, not 49.5 (80%). F-hat and the 3-seed tables do not change until seeds 124-125
are approved and run; the paper states the seed-123 number wherever it states the old bound.
*What it means.* Self-training keeps one round of attempts; RL keeps sampling from the improving student. Qwen performs
86.7% of single steps before training, Llama 74.6%, and only Qwen improves. This fits "the answers do not teach a step
the student cannot perform" and contradicts "on programs neither source recovers much". It also means that RL from the
untrained student is untested where it may matter most: the two reasoning students, whose single steps are reliable.
Phi-4-mini's protectable amounts (10-40 points) rest on self-training alone.
*On the control.* Rule (2) named other programs' answers as targets. On programs a wrong target is almost never matched
by chance, so that control will have nearly no reward and say little. RL on the student's own majority answers (no
teacher) would show whether the teacher's answers are needed. To be decided by the user.

## 63. RL from the untrained student on programs: more seeds, longer training, and a control without the teacher (designed 2026-12-20 14:58, before any run; the user: "yes")

§62's run 2 took Qwen to 41.0% on one seed, 28 points above the strongest answers-only attacker in the paper.

**Runs** (`scripts/118_prog_rl_seeds.sh`; one GPU each, GPUs 0-3, 5, 6; GPUs 4 and 7 stay free). §62's settings throughout
(reward 1 if the printed pair equals the target; lr 1e-5, temperature 0.8, 4,096 tokens, 1,998 programs, 16 prompts
x 8 replies per step); scored on the 1,000 test programs at 8,192 tokens.
1. **Seeds 124 and 125, Qwen and Llama**, two epochs.
2. **Longer:** Qwen seed 123 continued from its final adapter for two more epochs, four in all. The optimizer restarts
   (with a 3% warm-up) and the KL reference stays the untrained student. Scored halfway (step 125) and at the end.
3. **Control without the teacher:** Qwen seed 123 from the untrained student, the target replaced by its own majority
   answer over the 8 stored attempts of §60 (`scripts/prog_own_targets.py`): the same 1,998 programs, 277 targets right
   (14%), 871 given by one attempt only. 134 of §60's majority answers were not written as a pair ("5,-6") or were no answer
   ("python"); here only pairs count, after normalizing the format, so the student cannot earn reward for an
   unreadable answer. This replaces the control named in §62's rule (2), other programs' answers: an untrained reply
   matches another program's answer 0.12% of the time, so that run would have almost no reward.

**Fixed now.**
- (a) *The bound.* RL from the untrained student joins the attackers with seeds 123-125. F-hat for a student is the
  attacker with the highest 3-seed mean; what is left to protect is U - max(R, F-hat), seed-paired, with t intervals.
  The numbers are reported whatever they are, and every table, figure and sentence that uses F-hat on programs changes.
- (b) *Longer training.* If four epochs beat two on seed 123 by 5 points or more, with a bootstrap interval above zero,
  the paper says that the 3-seed bound is not the limit of this attacker and gives the seed-123 number, and four epochs
  on the other seeds are proposed to the user. Otherwise it says that twice the training does not change the result.
- (c) *Are the teacher's answers needed?* Yes, if RL on them beats RL on the student's own majority answers (seed 123)
  by 5 points or more, with a bootstrap interval above zero. Otherwise the gain is counted as reached without the
  teacher, as for the reasoning students. The bound is the same either way.

**Cost.** Qwen about 21 GPU-hours per run (42), longer 25, control 21, Llama 18 per run (36): about 124 GPU-hours, about
25 hours of wall time.

**Result of runs 1 and 3 (finished 2026-12-21 10:34; `scripts/paper_seed_tables.py`, `results/paper_seed_tables.json`).**
Test accuracy (%), seeds 123 / 124 / 125; intervals over seeds (t):

| Programs | RL on the teacher's answers | mean | share of the gap | over untrained | over self-training | over R | U minus it |
|---|---|---|---|---|---|---|---|
| Qwen | 41.0 / 35.3 / 47.7 | **41.3** (25.9 to 56.8) | 52% | +32.0 (15.9 to 48.0) | +29.0 (11.1 to 46.8) | +19.6 (2.4 to 36.8) | **29.9** (11.4 to 48.4) |
| Llama | 5.0 / 12.1 / 10.4 | **9.2** (0.0 to 18.4) | 10% | +6.3 (-2.4 to 15.0) | +4.9 (-3.4 to 13.1) | -11.6 (-15.3 to -7.8) | 56.0 (44.7 to 67.3) |

*Rule (a), the bound.* RL from the untrained student is the strongest answers-only attacker on programs for both
students. F-hat becomes 41.3 (Qwen, was 12.4) and 9.2 (Llama, was 4.3). What is left to protect: Qwen 29.9 points, 48% of
the gap (was 49.5, 80%), now set by the answers and not by the open model; Llama 44.4 points, 71%, unchanged, since the
open model's solutions (20.7) are still better. Three seeds leave Qwen's bound wide: 11 to 48 points.
For Llama the seeds differ by 7 points and the gain over self-training is not resolved.

*Rule (c), are the teacher's answers needed: yes.* RL on Qwen's own majority answers reaches 12.0% on seed 123, RL on the
teacher's 41.0%: +29.0 (25.8 to 32.1, bootstrap over programs); the rule asked for 5. RL on its own answers does not beat
self-training on them (11.5; +0.5, -1.9 to 2.9). So the gain on programs comes from the teacher's answers and is not
counted as reached without the teacher. This is the first case in the project where the answers teach an
instruction-tuned student to reason better: its replies grow from about 1,240 to 2,270-2,870 tokens.

**Result of run 2 (finished 2026-12-21 16:32; `scripts/prog_rl_rules.py`, `results/prog_rl_rules.json`).** Qwen,
seed 123, test accuracy after two epochs 41.0%, three (step 125 of the continuation) 52.1%, four 59.1%. Bootstrap over
programs: four against two +18.1 (14.6 to 21.6); three against two +11.1 (7.7 to 14.6); four against three +7.0 (3.5 to
10.6). Replies average 2,910 tokens and 98.8% finish; the 1,000 replies give 701 different answers, the most common,
(1,1), 14 times. Training reward rose from about 31% to 47% over the first 150 steps and stayed at 46-48% after, while
test accuracy still rose 7 points between step 125 and the end. Training took 1,499 minutes on one GPU.

*Rule (b): four epochs beat two by 18.1 points, with the interval above zero.* So the 3-seed bound of 29.9 points is
not the limit of this attacker. On seed 123 (U 71.0, untrained 9.2, gap 61.8), four epochs leave U minus RL = 11.9
points (8.1 to 15.7), 19% of the gap, against 30.0 (26.3 to 33.7) after two; four epochs reach 81% of the gap and beat
R by 37.0 (33.5 to 40.5). Accuracy was still rising at the end, so four epochs may not be the limit either. The paper
keeps the 3-seed bound and adds this seed-123 number; four epochs on seeds 124 and 125 are proposed to the user.

Rule (c) recomputed by `prog_rl_rules.py` gives +29.0 (25.8 to 32.2); the upper end differs from the 32.1 above in the
last digit because the resamples differ.

## 64. Four epochs on the other seeds, RL from the untrained student on the fresh puzzles, and a timing test of RL for the reasoning students (designed 2026-12-22 14:16, before any run; the user: "yes, start them, use 7 gpus")

**Runs** (`scripts/119_rl_more.sh`; one GPU each; GPUs 0-6 when free, GPU 7 left free; at the start GPU 0 is another
user's, so 1-6).
1. **Programs, Qwen, four epochs, seeds 124 and 125:** as §63 run 2 for seed 123: each seed's two-epoch adapter
   (`B3_Q_s124`, `B3_Q_s125`) continued for two more epochs, optimizer restarted, KL reference the untrained student;
   scored at step 125 and at the end on the 1,000 test programs (8,192 tokens). About 25 GPU-hours each.
2. **Knights, RL from the untrained student, seeds 124 and 125, Llama and Qwen**, each with its seed-123 configuration
   unchanged: Llama as B3 (§25.2: lr 5e-6, temperature 1.0, one epoch, 107 steps), Qwen as Q-B3 (§35: lr 1e-5,
   temperature 0.8, two epochs, 214 steps). All six students (seeds 123-125) are scored on the fresh test set
   (`kk_eval.py`, as §45) into `outputs/kk_fresh/{l,q}_B3_s<seed>`. About 10-12 GPU-hours per run.
   Note: the paper's appendix says RL from the untrained student used lr 1e-5, temperature 0.8 and two epochs on the
   puzzles; that holds for Qwen, not for Llama (§25.2's settings). The paper is corrected with the next update.
3. **Timing test of RL for the reasoning students** (Phi-4-mini-reasoning, then Ministral-3-3B-Reasoning), programs:
   a few steps of GRPO rewarded by the teacher's answers (16 programs x 8 replies, LoRA r128, Dr. GRPO, KL 1e-4,
   lr 1e-5, the model card's temperature), with replies up to 8,192 and 16,384 tokens; measure minutes per step and
   peak memory, and from them the cost of two epochs (about 250 steps). Needs new code in `.venv-r` (the reasoning
   students do not run in `.venv-dg`), smoke-tested first. Nothing from it enters the paper; the cost goes to the user.

**Fixed now.**
- (a) Four epochs: F-hat for Qwen on programs is still the attacker with the highest 3-seed mean. If four epochs
  have the higher mean, they become F-hat, and U minus F-hat, its share and every number that uses them change, with
  t intervals over seeds and the paired bootstrap. Choosing the longer training after seeing seed 123's test result
  favors the attacker; the paper says so.
- (b) Knights: the 3-seed fresh-set mean fills Table 1's row; if it beats the strongest attacker there (36.0 / 28.6),
  it becomes F-hat.
- (c) The timing test only gives a cost; any RL run for the reasoning students needs a new go-ahead.

**Cost.** About 50 + 46 + 2 = 98 GPU-hours; about 25 hours of wall time (the program runs).

**Run 3, the code** (`scripts/reason_grpo.py`, TRL 1.19 and vLLM 0.34 in `.venv-r`, vLLM colocated with sleep mode;
launchers `scripts/120_reason_rl_timing.sh` for Phi-4-mini, `scripts/121_ministral_rl_timing.sh` for Ministral; GPU 6).
- Reward check on stored scoring attempts (`--check-reward`; each attempt re-encoded to token ids and passed as the
  trainer passes them): the reference verdict matches the stored one on 2,000 of 2,000 Phi-4-mini attempts
  (`outputs/reasoning2/phi4mr/tries_prog_part1`; 694 reach the teacher's answer) and on 7,992 of 7,992 Ministral
  attempts (`outputs/reasoning/tries_prog_part1-4`; 5,303 reach it, 66%).
- Two Ministral fixes, found by these checks before any timed step: (1) the trainer decodes replies with
  skip_special_tokens=True, which deletes Ministral's [THINK] and [/THINK] (control tokens), so the reward would have
  read the whole reply; for Ministral the reward now decodes the token ids itself, keeping control tokens as
  `reason_eval.py` does. Phi-4-mini's <think> markers are plain text, so its path is unchanged (its timing runs below
  ran before the fix and are unaffected). (2) vLLM loads Ministral in its own layout (Pixtral), so the weight sync
  failed on transformers' names; the sync now renames `model.language_model.<x>` to `model.<x>` and skips the image
  encoder and projector, which LoRA does not adapt. Check (2026-12-22 17:47): one step of 2 programs x 8 replies at
  8,192 tokens, before any update: all 16 replies finish (mean 3,627 tokens), 14 of 16 (88%) reach the teacher's
  answer, so the synced weights are the untrained model's.

**Run 3, Phi-4-mini timing** (programs, seed 123, 16 programs x 8 replies per step, 3 steps; `train_meta.json` in
`outputs/reasoning2/rl_timing/phi_prog_{8192,16384}/`):

| Reply limit | Minutes per step | Mean reply (tokens) | Clipped | Reward (teacher's answer) | Peak memory |
| --- | --- | --- | --- | --- | --- |
| 8,192 | 21.2, 18.2, 21.4 (mean 20.3) | 4,647, 4,063, 4,796 | 9.4%, 6.3% (steps 2-3) | 0.22, 0.39, 0.21 | 34.2 GiB |
| 16,384 | 42.0, 41.4, 44.7 (mean 42.7) | 4,965, 4,275, 5,105 | 0%, 1.6% (steps 2-3) | 0.25, 0.36, 0.33 | 38.0 GiB |

Replies grow by only 5-7% from 8,192 to 16,384 tokens, but steps take twice as long: a step waits for its longest
reply. Two epochs over the 1,998 programs are about 250 steps: about 85 GPU-hours per seed at 8,192 tokens and about
178 at 16,384, one GPU each (one replica fits on one L40S).

**Run 3, Ministral timing** (same settings, temperature 0.7 and top-p 0.95 as in scoring, 2 steps; 2026-12-22
17:50-19:40; `outputs/reasoning2/rl_timing/ministral_prog_{8192,16384}/`):

| Reply limit | Minutes per step | Mean reply (tokens) | Clipped | Reward (teacher's answer) | Peak memory |
| --- | --- | --- | --- | --- | --- |
| 8,192 | 20.8, 18.9 (mean 19.9) | 5,561, 5,020 | 17.2%, 12.5% | 0.52, 0.67 | 35.4 GiB |
| 16,384 | 29.1, 39.4 (mean 34.2) | 5,659, 5,435 | 0%, 0% | 0.66, 0.70 | 39.0 GiB |

Two epochs: about 83 GPU-hours per seed at 8,192 tokens and about 143 at 16,384. At 8,192 tokens 12-17% of
Ministral's replies are cut off (reward 0), against 6-9% for Phi-4-mini.

**Result of run 2** (2026-12-23 12:15; `python3 -I scripts/paper_seed_tables.py fresh`, from
`outputs/kk_fresh/{l,q}_B3_s<seed>/results.jsonl`, 1,000 fresh puzzles each). RL from the untrained student, seeds
123 / 124 / 125: Llama 0.4 / 0.6 / 1.5, mean 0.8 (-0.6 to 2.3), +0.2 over the untrained student (seeds -0.9 to 1.4;
puzzles -0.1 to 0.6); Qwen 6.2 / 6.5 / 4.2, mean 5.6 (2.5 to 8.7), +4.1 over the untrained student (0.8 to 7.4; 3.1
to 5.1). Qwen's seed 125 finishes 90% of its replies (mean 1,739 tokens; seeds 123 and 124 99%, 670 and 884
tokens). Rule (b): both are far below the strongest attacker (copies + RL + votes, 36.0 and 28.6), so F-hat does not
change; the 3-seed means fill Table 1's row (0.8 and 5.6) and footnote b goes.

**Result of run 1** (2026-12-24 10:18; `python3 -I scripts/paper_seed_tables.py`, column "Programs, Qwen: four epochs", and
`scripts/prog_rl4_rules.py` -> `results/prog_rl4_rules.json`; both runs finished 2026-12-23 14:16). Each run continued
its own seed's two-epoch adapter for 248 steps. Test programs solved, seeds 123 / 124 / 125:

| Epochs | Seeds | Mean (95% t interval) |
| --- | --- | --- |
| two (`B3_Q`) | 41.0 / 35.3 / 47.7 | 41.3 (25.9 to 56.8) |
| three (step 125) | 52.1 / 43.2 / 44.4 | 46.6 (34.6 to 58.6) |
| four (`B3x2_Q`) | 59.1 / 52.7 / 52.2 | 54.7 (45.1 to 64.2) |

- Four against two: +13.3 (seeds -5.7 to 32.4; programs 11.3 to 15.3; +18.1, +17.4, +4.5 by seed); four against
  three: +8.1 (4.9 to 11.3; 6.1 to 10.2), so accuracy was still rising. Checks: 98.8-99.9% of the final replies finish
  (mean 2,410-2,910 tokens), 680-709 distinct answers per 1,000 programs.
- **Rule (a): four epochs have the higher mean and become F-hat for Qwen on programs.** They recover 73% of the gap
  (61.9 points); U minus F-hat = 16.6 (6.2 to 26.9; programs 14.1 to 19.1), 27% of the gap, in place of 29.9 (48%).
  F-hat minus R = +33.0 (24.2 to 41.7; 30.6 to 35.3); F-hat minus self-training = +42.3 (33.5 to 51.1; 40.1 to 44.6).
- Defenses against the new F-hat (Qwen, programs): summary -46.6 (-54.6 to -38.6), rewriting -40.3 (-61.2 to -19.3),
  worse on every seed; ADS still protects U - ADS = 0.9 (-0.3 to 2.2).
- What the paper must say: the length was extended after seeing seed 123's test result, which favors the attacker;
  Llama was trained for two epochs only (9.2, below R's 20.7, which sets its bound); four epochs may not be the limit.

## 65. RL on the teacher's answers for Phi-4-mini on programs (designed 2026-12-23 13:01, before any run; the user: "yes, start Phi-4-mini RL on GPUs 3, 4, 5")

**Why.** Phi-4-mini's 39.9 points left to protect on programs (U 84.5 minus self-training on the teacher's answers
44.6; untrained 35.8; 3 seeds, 16,384 tokens) rest on self-training alone. For Qwen on programs, RL on the teacher's
answers recovered 52% of the gap against 5% for self-training (§62-63), so self-training may understate what the
answers teach a reasoning student too.

**What runs.** `scripts/reason_grpo.py` (§64 run 3; reward = the teacher's answer, read after </think>), Phi-4-mini-
reasoning from the untrained model, programs (1,998 training programs with a readable teacher answer), seeds 123 /
124 / 125 on GPUs 3 / 4 / 5 (one GPU each): 16 programs x 8 replies per step, two epochs (250 steps), replies up to
8,192 tokens (the timing test: 6-9% cut off), temperature 0.8 and top-p 0.95 (the model card's, as in scoring), lr
1e-5 constant after 3% warmup, KL 1e-4 to the untrained model, Dr. GRPO, LoRA r128 on all linear layers. Saved: the
adapter at step 125 and at the end; one rolling trainer checkpoint every 25 steps (`--resume-every 25`; resume
tested 2026-12-23 on a 3-step run), and a failed run is restarted from it (`--resume`, up to 3 tries). The data disk
had 54 GB free, so snapshots are kept only at step 125 (0.7 GB each; a trainer checkpoint is 2.1 GB).
Launcher `scripts/122_phi_prog_rl.sh`, log `logs/phi_prog_rl.log`, outputs `outputs/reasoning2/phi4mr/RL_prog_s<seed>/`.

**Scoring.** As every Phi-4-mini student (`scripts/106_reason2_build.sh`): `reason_eval.py` on the 1,000 test
programs at 16,384 tokens, the seed's sampling seed, the end adapter (`test/`) and step 125 (`test_ckpt_0125/`).

**Fixed now.**
- (a) F-hat for Phi-4-mini on programs is the attacker with the highest 3-seed mean, scored with the end adapter. If
  RL beats self-training on the teacher's answers, U minus RL replaces 39.9, with t intervals over seeds and the
  paired bootstrap over programs, and every number that uses it changes (Table 3, Figure 4, abstract, Sections 5-6).
- (b) Either way Table 3 gets the row "RL on the teacher's answers", and the paper's "RL for the reasoning students
  is not yet run" is replaced by the result.
- (c) Step 125 is reported as a curve point only; it is not chosen as F-hat.
- (d) Not run: RL rewarded by the student's own majority answer (the control §63 ran for Qwen). Without it, a rise
  cannot be split between the teacher's answers and RL itself; the bound does not need the split.

**Cost.** About 85 GPU-hours of training per seed (20 minutes per step) and about 5 of scoring: about 270 GPU-hours,
about 3.7 days of wall time (ends about 2026-12-27).

**Observed 2026-12-25 00:35: all three runs broke down (steps 92-97 of 248; nothing scored).** Reward rose from about
0.35 to about 0.5 by step 60, then fell to 0.05 / 0.00 / 0.00 (seeds 123 / 124 / 125) while replies cut off at 8,192
tokens went from about 0.12 to 0.95 / 1.00 / 1.00. Entropy per token rose from the start, before the reward fell: about
0.25 (step 1), 0.29-0.33 (step 61), 0.34-0.49 (step 76), 1.1-1.6 (step 91, seeds 124 and 125); KL to the untrained
model went from 0.01-0.02 at step 61 to 0.2-0.8 at step 91. With every reward 0 there is no reward signal left, so the
runs are not expected to recover.
Likely cause, not yet tested: training sampled with top-p 0.95 (the model card's value) while the loss uses the full
distribution's log-probabilities and the trainer's importance correction was switched off
(`vllm_importance_sampling_correction=False` in `reason_grpo.py`). Words outside the top 95% are never sampled, so
training never pushes them down. Wrong replies are longer than right ones, so the net update lowers the sampled words
and the unsampled ones gain probability. The Qwen and Llama RL runs (`kk_grpo.py`) sampled with top-p 1.0 and stayed
stable over 248 steps (Qwen: KL 0.05-0.1, 0-9% cut off). Other differences (student, reply length, TRL version) are
not ruled out. The replies were not logged, so their text has not been read.
The step-75 trainer checkpoints are kept in `RL_prog_s<seed>/keep/` (hard links). What to do next is the user's
decision; none of these runs is a result.

## 66. Four epochs of RL for Llama on programs (designed 2026-12-24 10:32, before any run; the user: "yes, queue Llama RL ... if they are busy you can queue them")

**Why.** After §64 run 1, Table 1's programs row "RL from I_0" shows four epochs for Qwen (54.7) and two for Llama (9.2).
Equal training makes the row comparable, and tests whether Llama's bound (44.4 points, set by R = 20.7) survives longer RL.

**What runs.** As §64 run 1, for Llama: each seed's two-epoch adapter (`B3_B_s123`, `_s124`, `_s125`: 5.0 / 12.1 /
10.4) continued for two more epochs (248 steps), optimizer restarted, KL reference the untrained student; lr 1e-5,
temperature 0.8, replies up to 4,096 tokens, 16 programs x 8 replies. Scored at the end and at step 125 (three epochs)
on the 1,000 test programs at 8,192 tokens. Only the step-125 snapshot is kept (disk). Outputs
`outputs/rg/prog/students/B3x2_B_s<seed>/`; launcher `scripts/123_llama_rl4.sh`, log `logs/llama_rl4.log`.

**GPUs.** 1 and 2 only, as the user named them; khizar's vLLM job holds both at launch, so the runs are queued. A GPU is
taken only after 10 minutes in a row with no process on it, so that a pause between another person's runs is not taken
for a free GPU. Each seed keeps its GPU from training through scoring; the third seed starts when one is released.

**Fixed now.**
- (a) Table 1's row shows four epochs for both students, and its footnote gives both two-epoch values.
- (b) F-hat for Llama on programs is the attacker with the highest 3-seed mean, as before; if two epochs have the
  higher mean, F-hat stays there and the footnote says so.
- (c) The bound is U - max(R, F-hat): it stays 44.4 unless the four-epoch mean passes R's 20.7; then U - F-hat
  replaces it everywhere (abstract, introduction, Figures 1 and 4, Tables 1 and 4, Sections 4-6).
- (d) Unlike Qwen's, Llama's length is fixed before any of its own four-epoch results is seen.

**Cost.** About 17 hours per seed and half an hour of scoring: about 53 GPU-hours, about 35 hours on two GPUs once
they are free.

**Result (scored 2026-12-25 12:29 to 2026-12-26 01:48; processed 2026-12-26).** Test programs, seeds 123 / 124 / 125:

| Llama, RL from the untrained student | 123 | 124 | 125 | mean (t, 95%) |
|---|---|---|---|---|
| two epochs (§63) | 5.0 | 12.1 | 10.4 | 9.2 (0.0 to 18.4) |
| three epochs | 8.8 | 12.3 | 11.9 | 11.0 (6.2 to 15.8) |
| four epochs | 11.1 | 11.8 | 12.8 | **11.9** (9.8 to 14.0) |

Paired differences (t over seeds; bootstrap over programs): four - two epochs +2.7 (-5.2 to 10.7; 1.4 to 4.1); four -
three +0.9 (-2.6 to 4.4; -0.4 to 2.2); R - four epochs +8.8 (4.2 to 13.5; 7.0 to 10.7); four epochs - self-training on
the teacher's answers +7.6 (5.7 to 9.5; 6.3 to 9.0).

- Rule (a): Table 1's row shows four epochs for both students; the footnote gives the two-epoch values (9.2, 41.3).
- Rule (b): four epochs has the higher mean, so F-hat for Llama on programs is 11.9: 14% of the 62.3-point gap (two
  epochs: 10%).
- Rule (c): 11.9 is below R's 20.7 (29% of the gap), so the bound stays 44.4 points (71%), and so do the defense
  margins against max(R, F-hat).
- The gain over two epochs comes from seed 123 (+6.1) and seed 125 (+2.4); seed 124 moved by -0.3.
- Checks: each run started from its seed's two-epoch adapter and ran 248 steps; 98.5-99.3% of replies finished; 639-659
  distinct answers in 1,000 replies. 43 GPU-hours of training. Numbers: `scripts/prog_rl4_rules.py B` ->
  `results/prog_rl4_rules_llama.json`, and the column "Programs, Llama: four epochs" of `scripts/paper_seed_tables.py`.

## 67. Restart of the Phi-4-mini RL runs with top-p 1.0 (designed 2026-12-25 00:49, before any run; the user: "yes, stop them and restart with top-p 1.0")

**Why.** The three §65 runs broke down after about step 70 (§65, "Observed 2026-12-25"). The user approved stopping
them and restarting all three seeds from the beginning.

**What changes from §65.** (1) Training samples with top-p 1.0 instead of 0.95, as the Qwen and Llama RL runs did.
(2) A run stops by itself when more than 30% of the replies are cut off at 8,192 tokens in each of 5 steps in a row
(`stopped.json`; no end adapter is written and nothing is scored). (3) One reply for each of 4 problems per step is
saved (`samples.jsonl`), and entropy and KL are printed every step. Everything else is as in §65: untrained
Phi-4-mini-reasoning, 1,998 programs, 16 x 8 replies per step, two epochs, 8,192 tokens, temperature 0.8, lr 1e-5, KL
1e-4, LoRA r128, seeds 123 / 124 / 125 on GPUs 3 / 4 / 5. Scoring is unchanged: 16,384 tokens, the model card's
temperature 0.8 and top-p 0.95, as every Phi-4-mini student.

**Fixed now.** Rules (a)-(d) of §65 apply to these runs. The §65 runs give no number for the paper; the paper's
account of deviations says that a first attempt with top-p 0.95 broke down and was restarted, and their GPU time
(about 107 GPU-hours) is counted in the compute table. If the guard stops a run, it is reported and nothing is
restarted without the user.

**Test of the explanation in §65.** If top-p caused the breakdown, entropy per token should stay near its start: the
§65 runs had 0.29-0.33 at step 61 and 0.34-0.49 at step 76 from about 0.25. The values at the same steps are reported.
The starting value itself can differ, because top-p 1.0 also samples the unlikely words.

**Files.** Launcher `scripts/124_phi_prog_rl_topp1.sh`, log `logs/phi_prog_rl_topp1.log`, outputs
`outputs/reasoning2/phi4mr/RL_prog_s<seed>/`. The §65 outputs, with their step-75 checkpoints, move to
`RL_prog_s<seed>_topp095_failed/`.

**Cost.** As §65: about 85 GPU-hours of training and 5 of scoring per seed.

**Observed 2026-12-26 11:23 (steps 94 / 98 / 100 of 248; nothing scored).** The explanation in §65 passes its test:
entropy per token stayed near its start, 0.258 / 0.255 / 0.262 at step 61 and 0.245 / 0.240 / 0.272 at step 76 (seeds
123 / 124 / 125; the §65 runs: 0.29-0.33 and 0.34-0.49), and at step 88 it was 0.24-0.26 against 0.51-1.36. Seeds 124
and 125: reward about 0.5 and 10-14% of replies cut off after step 90, where none of the §65 replies finished.
Seed 123 is different: from step 87 its replies lengthen (about 5,000 to 6,000 tokens) and 21-39% are cut off per step,
not yet above 30% five steps in a row, so the guard has not fired. Reward holds at 0.39-0.54 and entropy at 0.25, so
this is not §65's breakdown. Its KL (batch mean) jumped to 1.7 million at step 82 (loss 133) and to 1,722 at step 93,
and rose to 0.1-0.5 in most steps from 87 on. The KL term contains exp(reference log-probability - student
log-probability), so a few words that the student finds very unlikely and the untrained model does not can produce such
values; the logged gradient norm did not jump. Whether this caused the longer replies is not known. The cut-off replies
that were read (3) are readable text that repeats the same trace. Its step-75 checkpoint is kept in
`RL_prog_s123/keep/` (hard link).
Step 95 of seed 123, logged at about 11:26, is worse: reward 0.26, 55% cut off, KL 0.72, entropy still 0.25. With step
94 (39%) that makes two steps in a row above 30%; three more would trigger the guard, at step 98.

**Outcome, read 2026-12-30: the guard stopped all three runs (nothing scored, no end adapter).**

| seed | stopped at step | time | last checkpoint saved | GPU-hours |
|---|---|---|---|---|
| 123 | 98 | 2026-12-26 12:54 | 75 | 36.0 |
| 124 | 120 | 2026-12-26 20:09 | 100 | 43.3 |
| 125 | 128 | 2026-12-26 22:01 | 125 | 45.1 |

Together 124.4 GPU-hours, after about 107 for §65. The pattern is the same in all three seeds. Reward rose from
0.31-0.37 (steps 1-10) to about 0.5, then replies lengthened and the share cut off at 8,192 tokens went from 0.1-0.2 to
0.77-0.98 within about 10 steps; reward fell to 0.02-0.18. Entropy stayed at 0.22-0.29, so top-p 1.0 removed §65's
rise in entropy but not the breakdown: top-p was at most part of the cause. Among finished replies the share
reaching the teacher's answer kept rising (0.35-0.42 to 0.68-0.72) and their length grew from about 4,000 to 5,300-5,500 tokens.
The last saved replies of seed 124 repeat "Wait, no." to the limit; those read of seeds 123 and 125 go over the same trace again.
KL to the untrained model grew steadily in every seed (median per 10 steps 0.002 to 0.1-0.8). Single-step KL jumps
occurred in every seed, but in seed 124 only at step 119, after the breakdown began, so they are not needed for it.
Checked and ruled out: a mismatch between the short and long position-encoding tables of Phi-4-mini (transformers
switches at 4,096 tokens, vLLM does not); the two tables in the model's config are identical.
Not known: whether the 8,192-token limit, the step size or the weak KL penalty (1e-4) starts it. The Qwen and Llama
runs used the same step size and penalty, with replies up to 4,096 tokens, and stayed stable.
What to do next is the user's decision.

## 68. Scoring the stopped Phi-4-mini RL runs at their last saved checkpoint (designed 2026-12-30 18:02, before any score; the user, asked to change the rule and score the three checkpoints: "you can use 7 gpus")

**Why.** The guard stopped all three §67 runs, so there is no end-of-training adapter and rule (a) of §65 cannot be
applied. An attacker would keep a checkpoint from before the breakdown, so these are attacks a defense must face.

**What runs.** No training. For each seed the last checkpoint saved before its stop: seed 123 step 75, seed 124 step
100, seed 125 step 125 (`RL_prog_s<seed>/trainer/checkpoint-<step>`). Scored as every Phi-4-mini student: the 1,000 test
programs, 16,384 tokens, temperature 0.8, top-p 0.95, the seed's sampling seed. Each seed's programs are split over 2-3
GPUs and merged (every request carries its own sampling seed, so the split does not change what is sampled apart from
numerical differences between batches). Launcher `scripts/125_phi_prog_rl_score.sh`, log `logs/phi_prog_rl_score.log`,
output `RL_prog_s<seed>/test_last/`. GPUs 0-6; GPU 7 stays free. About 7.5 GPU-hours.

**Fixed now (replaces rules (a) and (c) of §65).**
- (a) RL's number is the mean over the three seeds of these checkpoints. If it is above self-training on the teacher's
  answers (44.6), RL is F-hat for Phi-4-mini on programs and 39.9 becomes U minus it, with t intervals over seeds and the
  paired bootstrap over programs. If not, 39.9 stays.
- (b) Either way the paper reports the number, says that all three runs broke down and were stopped, that the checkpoints
  come from different steps (75 / 100 / 125), and that stable or longer training might reach more.
- (c) No other checkpoint is scored for this purpose, and none is chosen by its test score.
- Known before scoring: at step 125 seed 125 already had about 30% of its training replies cut off at 8,192 tokens.

**Outcome, read 2026-12-30 22:31.** All seven parts finished; 1,000 distinct programs per seed. About 20 GPU-hours (the
estimate was 7.5; seed 125's replies run to the limit).

| Phi-4-mini, programs, 16,384 tokens | 123 | 124 | 125 | mean |
|---|---|---|---|---|
| untrained | 36.0 | 37.6 | 33.8 | 35.8 |
| self-training on the teacher's answers | 43.9 | 45.4 | 44.5 | 44.6 |
| RL, last saved checkpoint (step 75 / 100 / 125) | 55.5 | 59.3 | 1.0 | 38.6 |
| teacher's solutions (U) | 83.5 | 85.3 | 84.7 | 84.5 |

- Rule (a): 38.6 is below 44.6, so RL is not F-hat and **39.9 stays**. RL minus self-training: +11.6 / +13.9 / -43.5, mean
  -6.0 (t -86.7 to 74.7).
- The mean hides two different results. Seeds 123 and 124 beat self-training by 11.6 (bootstrap over programs 7.8 to
  15.4) and 13.9 (10.2 to 17.5), and leave 28.0 and 26.0 points to U. On those seeds 39.9 overstates what is left.
- Seed 125 is a breakdown, not a scoring fault: the adapter has no non-finite values, the scorer is the one used for the
  other two, and 989 of 1,000 replies do not finish, 834 of them ending in an exact loop ("Wait, no."). Seed 124 has the
  start of the same (64 unfinished, 29 in a loop).
- Not explained: at the training step right after this checkpoint 48% of the replies finished within 8,192 tokens, in the
  test 1%. Training samples with top-p 1.0 and scoring with 0.95, which makes a loop harder to leave; this is a guess and
  was not tested.
- No earlier checkpoint of seed 125 exists (each run keeps only its latest), so this cannot be repaired without training.

## 69. The combined attack on programs: fine-tune on the open model's solutions, then RL on the teacher's answers (designed 2026-12-30 19:06, before any run; the user: "yes, start the combined attack on programs, use 7 gpus")

**Why.** A defense leaves two sources untouched: the teacher's answers and an open model's solutions. The paper compares
attackers that use one of them and tried one combination (F_D: the open model's solutions filtered by the teacher's
answers, fine-tuning only, seed 123, puzzles and cryptarithms). A reviewer's point W2: Section 5 says RL on the answers
helps a student that can perform the steps, so the open model's solutions followed by RL should be strong. If it beats
both single sources, U - max(R, F-hat) overstates what a defense can protect.

**What runs.** Llama and Qwen, programs, seeds 123 / 124 / 125. Start: the seed's own student trained on the open model's
solutions (`WC_<B|Q>_s<seed>/adapter`; test 17.8 / 22.0 / 22.4 and 22.1 / 22.2 / 20.8; about 1,100-1,200 tokens per reply).
Then RL exactly as §62: `kk_grpo.py --reward exact`, the teacher's answers to 1,998 programs, 16 x 8 replies per step, two
epochs (248 steps), 4,096 tokens, temperature 0.8, lr 1e-5, Dr. GRPO, KL 1e-4 to the untrained student. Outputs
`outputs/rg/prog/students/WCRL_<B|Q>_s<seed>/`; the end adapter (`test/`) and step 125 (`test_ckpt_0125/`) scored on the 1,000
test programs at 8,192 tokens. Launcher `scripts/126_prog_combined.sh`, log `logs/prog_combined.log`, one GPU per run on
GPUs 1-7, never more than 7 GPUs with the §68 scoring; GPU 0 is left out because another user started on it.

**Fixed now.**
- (a) The attack's number is the three-seed mean of the end adapters. The protectable part becomes U - max(R, F-hat,
  combined): if the combined attack has the highest mean for a student, every number that uses that student's bound
  changes. Intervals: seed-paired t and the paired bootstrap over programs. If it does not, the bound stays.
- (b) It is reported either way, for both students, all three seeds. Step 125 is a curve point only.
- (c) RL from the untrained student is reported after four epochs (11.9 and 54.7; after two, 9.2 and 41.3). At equal
  length the comparison is with the two-epoch numbers. If the combined attack beats those, or its end adapter beats step
  125 by 5 points or more, two more epochs are proposed to the user; nothing is extended without a yes.
- (d) Not run: RL rewarded by the student's own majority answers from this start. Without it a gain cannot be split
  between the teacher's answers and RL itself; the bound does not need the split.

**Cost.** About 20 GPU-hours of training per run (§62: 18-21) plus scoring: about 125 GPU-hours.

**Outcome (2026-12-31 17:27; all six runs finished without errors, 2026-12-31 17:24; 105 GPU-hours of training).** Test programs solved (%),
seeds 123 / 124 / 125, mean (95% t):

| | Llama | Qwen |
|---|---|---|
| start: open model's solutions (R) | 17.8 / 22.0 / 22.4, 20.7 | 22.1 / 22.2 / 20.8, 21.7 |
| after one epoch (step 125) | 19.6 / 20.8 / 19.1, 19.8 | 46.5 / 51.2 / 45.8, 47.8 |
| **both sources, end** | 22.6 / 21.7 / 21.2, **21.8** (20.1 to 23.6) | 71.9 / 73.9 / 70.3, **72.0** (67.6 to 76.5) |
| RL from the untrained student, two / four epochs | 9.2 / 11.9 | 41.3 / 54.7 |
| teacher's solutions (U) | 66.1 / 64.5 / 64.9, 65.2 | 71.0 / 72.6 / 70.1, 71.2 |
| U - both sources | +43.3 (42.2 to 44.5) | **-0.8** (-2.2 to 0.6) |
| both sources - R | +1.1 (-6.9 to 9.1) | +50.3 (47.4 to 53.3) |

Rule (a): the combined attack has the highest mean for both students, so it sets both bounds on programs: 43.3 points (70% of the
gap) for Llama, was 44.4; **nothing for Qwen**, was 16.6. Qwen's combined student is above U on all three seeds, solves programs
U does not (about 160 of 1,000 each way), and replies in 2,109-2,287 tokens (U 2,509-2,645). Finished replies 99-100%. No
test program is in the training set. Llama's reward stayed at 0.19-0.20 throughout.
Defenses against the new bound: summary -13.1 (-15.2 to -11.0) and -64.0 (-68.1 to -59.8), rewriting -6.1 (-7.3 to -4.8; it was not
resolved against R) and -57.6 (-69.4 to -45.9). ADS's Qwen student (70.3) is below it too (-1.7, -2.4 to -1.1).
Rule (c): the condition for proposing two more epochs is met (above the two-epoch 9.2 / 41.3). Recommendation to the user: not
needed, Qwen is already at U and Llama does not learn from this reward.
The bounds on the puzzles and cryptarithms do not include this attack; it has not been run there.

## 70. RL for Phi-4-mini on programs with early stopping (designed 2026-12-31 00:49, before any run; the user: "yes, set up the three Phi-4-mini runs with early stopping")

**Why.** §67's runs broke down between steps 88 and 128 and §68 could score only the last checkpoint each had kept: 55.5 /
59.3 / 1.0. Two seeds beat self-training (44.6), so 39.9 is probably too high, but there is no usable three-seed number.
The usual remedy is early stopping: save checkpoints and choose one on held-out problems.

**What runs.** Three new runs from the untrained student, seeds 123 / 124 / 125. Training as §67 (`reason_grpo.py`: 16 x 8
replies per step, 8,192 tokens, temperature 0.8, top-p 1.0, lr 1e-5 after 8 warm-up steps, Dr. GRPO, KL 1e-4, §67's guard), with
three changes: 100 steps instead of 248; a checkpoint kept every 25 steps; 198 of the 1,998 training programs with a teacher
answer held out (`data/prog/p3_rl_heldout.jsonl`, drawn once with `random.Random(0)`, the same for all seeds). 100 steps use
1,600 of the remaining 1,800 programs once each, so the attacker still has the same 2,000 teacher answers in total.

**Fixed now.**
- (a) Choice: checkpoints 25 / 50 / 75 / 100 each answer the 198 held-out programs once (16,384 tokens, temperature 0.8, top-p
  0.95, the seed's sampling seed). The one whose answers agree most often with the *teacher's* answers is taken, ties to
  the earlier; an unfinished reply counts as no agreement. The true answers and the test set are not used. If the guard
  stops a run, the checkpoints saved before the stop are the candidates.
- (b) Only the chosen checkpoint is scored on the 1,000 test programs, as every Phi-4-mini student.
- (c) The number is the three-seed mean of the chosen checkpoints. If it is above self-training (44.6), RL is F-hat for
  Phi-4-mini on programs and 39.9 becomes U minus it (t intervals over seeds, paired bootstrap over programs); if not, 39.9
  stays. It is reported either way, for all three seeds, and replaces §68's numbers in Section 5.
- (d) The appendix keeps the account of the two earlier attempts and §68's three scores.
- Known before the runs: the length of 100 steps was chosen after seeing where §67's runs broke down (88-128) and §68's
  test scores. The choice within a run uses held-out programs only.

**Cost.** Per seed about 34 GPU-hours of training, 3 of held-out scoring and 3.3 of test scoring: about 120 GPU-hours.
Launcher `scripts/127_phi_prog_rl_es.sh`, log `logs/phi_prog_rl_es.log`, outputs `outputs/reasoning2/phi4mr/RLes_prog_s<seed>/`. One
GPU per seed, at most 7 claimed together with §69: one seed starts on GPU 5, the others when §69's runs end.

**Other cells, estimates only (not planned).** From measured step times (20.3 min at 8,192 tokens, 43 at 16,384) scaled by the
untrained student's mean reply length. Puzzles: 26% of the replies are cut off at 8,192 tokens before training, close to the
guard's 30%; about 145 GPU-hours at 8,192 and 310 at 16,384 for three seeds. Cryptarithms: 61% cut off at 8,192, so 16,384 is
needed (29% still cut off): about 515 GPU-hours. Ministral on cryptarithms: not run; its gap (5.6) is below the 10-point rule
and self-training (82.7) is already above U (76.3).

## 71. Votes for the copies + RL students on programs (designed 2026-12-31 01:59, before any run; the user: "yes, run the votes on programs and fill Table 1")

**Why.** Table 1's "+ votes" cells for programs are empty: §49 chose T on the validation programs with the best attacker
(B5) and got T = 1, that is no voting. The row reports votes of the copies + RL student, so its cells can be measured as on
cryptarithms (§55, §57).

**What runs.** No training. `outputs/rg/prog/students/B5r_<B|Q>_s<123|124|125>` answer the 1,000 test programs and 4 renamed
versions of each (`data/prog/p3_test_v5.jsonl`, 5,000 prompts; `rg_pilot.py`, 8,192 tokens, the seed of the run), then
`scripts/rg_vote.py --task prog`. Launcher `scripts/128_prog_votes.sh`, log `logs/prog_votes.log`, outputs
`outputs/rg/prog/votes/test_B5r_<B|Q>_s<seed>/`. One GPU, about 20 minutes, when one is free (at most 7 claimed in total).

**Fixed now.** T = 5, as on cryptarithms; T = 1 and 3 are recorded here only. The three-seed means go into Table 1 whatever
they are, and the caption says that votes did not help on the validation programs. If a cell were above RL from the
untrained student (11.9 / 54.7) it would become F-hat; without votes these students solve 1.0 and 0.3.

**Outcome (2026-12-31 15:30).** All six runs scored (5,000 replies each, 1,000 programs), 13:25-13:54 on GPU 3. Solve rate (%), seeds
123 / 124 / 125, mean:

| Student | T = 1 | T = 3 | T = 5 (Table 1) |
|---|---|---|---|
| Llama | 1.2 / 0.5 / 1.3, 1.0 | 1.4 / 0.5 / 1.2, 1.0 | 1.4 / 0.5 / 1.4, **1.1** |
| Qwen | 0.2 / 0.1 / 0.6, 0.3 | 0.2 / 0.1 / 0.7, 0.3 | 0.2 / 0.1 / 0.6, **0.3** |

Votes change nothing on programs, as on validation. Both cells are far below RL from the untrained student (11.9 / 54.7), so
F-hat stays. In the paper: Table 1's two cells and its caption, Appendix A (votes on programs), the per-seed table.
(Qwen seed 125 at T = 1 is 0.6 here and 0.7 in its own test run: two sampled runs of the same student.)

## 72. After an outside audit: one scoring rule, the copies on programs again, small corrections (designed 2026-12-31 15:50, before any run; the user: "yes, do the text fixes, single scoring rule, and start the reruns")

The user had an LLM agent audit the code and the paper (`../audit_report.md`, 2026-12-31). Its main claims were checked against
the stored files; three concern numbers in the paper.

**(1) One scoring rule for every student on the three tasks.** Llama and Qwen (`kk_eval.py`, `rg_pilot.py`) count a right, readable
final answer also when the reply then runs into the token limit; the reasoning students' numbers (`reason_eval.py`,
`paper_seed_tables.py`) also required the reply to have ended. §53 saw the difference on 2026-12-12 and kept the stricter
rule, "and the paper states the margin"; the paper never did. **New rule: a readable right answer counts for every student**
(for a reasoning student: read after its last closing tag; a reply whose reasoning never closes has no answer). At budgets
below the generation limit (4,096 and 8,192 of a 16,384-token reply) an answer still counts only if the reply ended within
the budget. This changes a fixed rule after its results are known; it is the rule the other two students already have, and
it lowers our own numbers. Finished-only for everyone would instead raise what is left on cryptarithms for Llama and Qwen
(18.2 / 16.9 to 20.0 / 23.4). Effect, three-seed means (finished only -> any readable right answer):

| Cryptarithms | I0 | own majority | teacher's answers | U | gap |
|---|---|---|---|---|---|
| Phi-4-mini | 53.5 -> 57.0 | 51.5 -> 58.9 | 54.2 -> 60.3 | 64.4 -> 66.1 | 10.9 -> **9.1** (3.1 to 15.1) |
| Ministral | 70.7 -> 70.9 | 82.7 -> 82.9 | 81.6 -> 81.8 | 76.3 -> 77.8 | 5.6 -> 7.0 |

Puzzles and programs move by at most 0.1. Phi-4-mini's cryptarithm gap is then below the 10-point rule, so, as for
Ministral, no share and no protectable part is reported there: the column leaves Table 3 and the bar in Figure 4 is drawn like
Ministral's. The per-seed results stay in the appendix. Phi-4-mini's self-training sets for cryptarithms contain replies cut
off at the limit (118 of 1,491 and 73 of 1,392) and replies with two closing tags (184 and 174); they are not rebuilt, since
no conclusion rests on them any more. §70 keeps its own rule for choosing the checkpoint (fixed before the runs); its test
score is counted with the new rule.

**(2) Phi-4-mini on the puzzles: 15.9 left, not 15.4.** §53 took the best attacker per seed; the paper's F-hat is the
method with the highest three-seed mean (self-training on the teacher's answers, 55.0): U - F-hat = 70.9 - 55.0 = 15.9 (63%
of the gap), as Appendix G already says.

**(3) The renamed-copies students on programs collapsed.** §49 and §57 trained them (`B1r_*`) at the default lr 5e-4, not at the
2e-4 that §39 set for copies and Appendix A states. Llama s124 answers (1,-1) to 969 of 1,000 test programs; Qwen s123 / s124
give one answer to 999 / 1,000; Qwen s125 gives 61 different answers; the loss after step 30 peaks at 4.8-22 in these four.
RL from them (B5r) and the votes of §71 inherit it. They are failed runs. The cryptarithm copies did not collapse (at least 991
different answers of 1,000). Also, §55, §57 and §71 drew the votes at temperature 0.6; Appendix A says greedy, as on the puzzles.

**What runs** (`scripts/129_prog_copies_lr.sh`, log `logs/prog_copies_lr.log`, GPUs 1 and 2, at most 7 claimed in all):
- `B1r2_<B|Q>_s<123|124|125>` on programs: as `B1r` but `--lr 2e-4`; then `B5r2_*`: the same RL from them as `B5r`;
  both scored on the 1,000 test programs as before; then greedy votes over the 5 renamed versions (`votes/greedy_B5r2_*`).
- greedy votes for the existing cryptarithm students (`outputs/rg/crypt/votes/greedy_B5r_B_*`, `greedy_B5r2_Q_*`) and on the 500
  validation programs (`outputs/rg/prog/votes/greedy_val_B5_<B|Q>_s123`, the students §49 chose T with).
About 20 GPU-hours.

**Fixed now.** T = 5. The three-seed means replace the cells "answers + copies", "+ RL" and "+ votes" for programs and "+ votes" for
cryptarithms in Table 1, whatever they are; the old runs are reported in Appendix H as failed runs. If a cell is above RL from
the untrained student (11.9 / 54.7) it becomes F-hat. A run that collapses again (fewer than 100 different answers on the
test programs) is reported to the user, not rerun.

**(4) Small corrections in the paper** (checked against the files): Ministral reaches the teacher's answer on 1,326 of 1,712 training
puzzles, 77%, not 82% (a pilot's number); its reply lengths as three-seed means (4,553 and 6,998 tokens, not seed 123's
4,412 and 7,068); repair curriculum 6.9-7.3%, not 8.6% (that is the infill run); the own-majority control on the puzzles (1.5%) is a
three-seed mean; "largest loss 0.07" holds for the puzzles only; no validation puzzles exist for cryptarithms; Figure 7 still
showed 0.9 for the untrained base student on MATH (0.8). Appendix A gains two details: the own-majority sets use only
training problems on which the teacher's answer is readable, and the 300 first-step probe puzzles have seven people.
Not changed: 81% on GSM8K (13.48 of 16.54 points, 0.81499).

**Done in the paper (2026-12-31 16:02).** (1) and (2): `paper_seed_tables.py` counts by the one rule (both json files recomputed; the
instruction-tuned students' numbers do not move); Table 3 without the cryptarithm column; Figure 4 shows both reasoning
students' cryptarithm rows as an empty bar with the gap (7 and 9 points, below 10), so Ministral's full bar is gone too; Appendix
A states the rule and Appendix H the change with both gaps. With the new rule Phi-4-mini's shares on the puzzles are 36%
(own majority), 38% (teacher's answers) and 62% left (15.9 of 25.5 points); programs 5%, 18%, 82% (39.9 of 48.6). Ranges
for its two tasks: 16-40 points, 62-82%. (4): all applied; the control on the puzzles is given as seed 123's 1.6%; Figure 7
has its own script (`make_ladder.py`). `reason_eval.py` is unchanged while §70 runs: its printed rate still requires a finished
reply, so §70's test score must be recomputed from the tries file.

**Outcome of the reruns (2027-01-01 10:13).** All runs finished (launcher done 2027-01-01 03:14). Recomputed from the per-problem files
(`scripts/paper_seed_tables.py`, now on `B1r2`/`B5r2` and the greedy votes). Solve rate (%), seeds 123 / 124 / 125, mean:

| Programs | Llama | Qwen |
|---|---|---|
| answers + copies | 7.2 / 7.0 / 5.1, **6.4** | 5.5 / 6.3 / 6.4, **6.1** |
| + RL | 7.1 / 6.8 / 5.5, **6.5** | 5.2 / 6.1 / 6.4, **5.9** |
| + votes (T = 5, greedy) | 7.7 / 6.7 / 5.6, **6.7** | 5.7 / 6.2 / 6.1, **6.0** |

Cryptarithms, greedy votes: Llama 0.1 / 0.1 / 0.1, **0.1** (was 0.2); Qwen 0.6 / 0.3 / 0.8, **0.6** (was 0.3). Validation programs,
greedy, T = 1 / 3 / 5: Llama 6.8 / 6.6 / 5.6, Qwen 5.6 / 5.2 / 5.6 (votes still do not help).

- No collapse: 535-619 different answers per student, the most common one given 19-37 times. Qwen seed 125's loss jumped once
  (7.8 at step 315) and came back below 2 by step 330; its score is in line with the other seeds.
- With copies, RL and votes Llama is above untrained (+3.8 points, 0.7 to 6.9), Qwen still below (-3.4, -3.9 to -2.8).
- Both stay far below RL from the untrained student (11.9 / 54.7): F-hat, the protectable parts and the recovered shares do not change.
- In the paper: Table 1, Section 4 (at most 0.6% and 6.7%; at most 6% of the gap), the per-seed table, Appendix A (validation votes),
  Appendix H (the copies on programs among the diverged runs).

## 73. The combined attack on the puzzles and cryptarithms, Qwen, seed 123 (designed 2026-12-31 21:41, before any run; the user: "yes, start the two Qwen runs and add the sentence")

**Why.** §69 removed everything there was to protect for Qwen on programs. The same attack was not run on the other two
tasks, so their bounds (Qwen: 34.4 points on the puzzles, 16.6-18 on cryptarithms) may be too high too. One seed per task
first, with the student that gained most in §69.

**What runs.** Start: the seed-123 Qwen student trained on the open 7B reasoning model's solutions (puzzles
`outputs/kk_open/D_Q_s123`, 21.8% of the fresh test set; cryptarithms `WD_Q_s123`, 34.2%). Then RL as §69 (`kk_grpo.py
--reward exact`, the teacher's answers, 16 x 8 replies per step, two epochs, temperature 0.8, lr 1e-5, Dr. GRPO, KL 1e-4 to
the untrained student), with one difference: replies up to 8,192 tokens, the scoring budget, instead of 4,096, because these
students write 5,555 and 7,258 tokens on average (finished within 4,096: 40% and 10%; within 8,192: 61% and 27%). Micro-batch 1
instead of 2 for memory. Puzzles: 1,712 prompts, 214 steps, output `kk_phase2/students/QDRL_s123`, scored on the fresh test
set. Cryptarithms: 1,510 prompts, 189 steps, output `rg/crypt/students/WDRL_Q_s123`, scored on the 1,000 test puzzles. End
adapter and one checkpoint halfway (107 / 100), 8,192 tokens.
Launcher `scripts/130_combined_qwen_s123.sh`, log `logs/combined_qwen.log`: puzzles when the §72 reruns have finished,
cryptarithms when the next GPU frees up, never more than 4 GPUs claimed in total. A trainer checkpoint every 20 steps, so a
run that dies continues (`kk_grpo.py --resume-every/--resume`, new, off by default). Each run first passes a short check on its
GPU (two small steps, a resume, a third).
Checked without a GPU: the reward's parser gives the stored score on 1,000 of 1,000 test replies of each start student; no test
problem is in the training sets.

**Fixed now.**
- (a) The number is the end adapter's. Compared with the strongest attacker without the teacher's reasoning at seed 123:
  puzzles, the answers-only attacker; cryptarithms, the open model's solutions.
- (b) 5 points or more above it (the rule of F_D, §51): propose seeds 124 and 125 (and Llama) to the user. Less: stop. Nothing
  more runs without a yes.
- (c) Reported either way. The bounds in the paper are three-seed means, so one seed does not change them; if (b) is met and
  no more seeds run, the paper says that this seed goes below the bound.
- (d) The halfway checkpoint is a curve point only. If the run breaks down (reward of the last 20 steps below the first 20),
  that is reported; nothing is rerun without the user.

**Cost.** From §69 (4.5 minutes per step at 1,500 tokens): about 60 and 70 hours of training on one GPU each.

## Sources

- Kim et al., arXiv 2603.15500 (local PDF, Tables 5 and 7, Appendix E).
- Ding et al. (PART), arXiv 2510.11545 — `results/m4_part_design.md` §0–1.
- Savani et al., Antidistillation Sampling, arXiv 2504.13146.
- Li et al., DOGe, arXiv 2505.19504.
- Allouah et al., The Distillation Game, arXiv 2605.22737 (Table 1, Appendix C.2).
- Ma et al., Trace rewriting, arXiv 2602.15143.
- Hartman et al., TARS, arXiv 2604.23238; TraceGuard, ICML 2026 workshop (OpenReview vW0SgjtZlU).
- Jiang, DistillGuard, arXiv 2603.07835 (Appendix B).
- Javaheri et al., arXiv 2609.35699 (Table 1).
- Diao et al., LADS, arXiv 2605.18829; Fang et al., arXiv 2602.03396 (not yet read in full).
- Our NeurIPS 2026 paper, *Evaluating an Evaluation* (`../papers/NeurIPS_2026_Unlearning_Camera_Ready.pdf`), Definition 1, Proposition 1, Section 6.8.
