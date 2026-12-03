# antidistill

Research code for the paper *How Far Can a Teacher's Answers Take a Student? Answers-Only Distillation and What
Anti-Distillation Defenses Can Protect* (working title, aimed at ICML 2027).

The project started as a replication of Kim et al. (arXiv:2603.15500) and a set of adaptive attacks on reasoning
distillation defenses (results/REPORT.md). From 2026-10-20 it was an audit of the setups used to evaluate those
defenses (results/m8_audit_design.md §1–15). Since the meeting of 2026-11-08 the paper is built on one observation:
every anti-distillation defense keeps the teacher's **final answers** correct, so an attacker can always ignore the
defended solutions and train from the answers alone. The most any such defense can protect is therefore the gap
between a student trained on the teacher's solutions and the best answers-only student, the **answer floor**. We
measure that gap in the setups the field uses (it is small or zero) and build a **puzzle testbed** where it is large.

**Current state (2026-12-03): a findings paper on how far a teacher's answers take a student.** Two
instruction-tuned students (Llama-3.2-3B-Instruct, Qwen2.5-3B-Instruct), one 32B reasoning teacher
(R1-Distill-Qwen-32B), and two fresh tasks where the teacher's solutions are worth 42–61 points: **Knights-and-Knaves
puzzles** and **cryptarithms** (Reasoning Gym, two 4-digit addends, unique solutions). GSM8K and MATH leave
instruction-tuned students at most 6.8 points (seven recipes; Llama-3.2-3B, Qwen2.5-3B, Llama-3.1-8B; m8 §43).
Findings: on a fresh knights test set (m8 §45) the strongest answers-only attacker (answers-only SFT with renamed
copies, RL, renaming votes) recovers **66%** of the gap (Llama, 3 seeds; Qwen 44%; first test set 67% and 46%) through a reasoning-free shortcut;
on cryptarithms every answers-only attacker stays below 0.5%; and no answers-only method we tried teaches the students
the first reasoning step (the bootstrap barrier). A reasoning student (Ministral-3-3B-Reasoning-2512, m8 §40–42) can
take the step: on the puzzles (gap 25.7) self-training recovers 85% with the teacher's answers and 87% with its own
majority answers and no teacher (3 seeds; the answers add −0.6 points, −5.8 to 4.7); on cryptarithms its gap is 4.9
points (71.9% → 76.8%, seed 123), below the 10-point rule, and self-training without the teacher passes U there at
16,384 tokens (82.7% own majority, 81.6% teacher's answers, 3 seeds; m8 §44). The search for an answers-only method that teaches reasoning (Phase 2,
m8 §29–38, [results/phase2_ideas.md](results/phase2_ideas.md)) ended negative and is reported in full in the paper's
appendix. Earlier plan: [results/plan_answer_only.md](results/plan_answer_only.md); Phase 0 write-up:
[results/phase0_results.md](results/phase0_results.md).

## Start here

| If you are | Read |
| --- | --- |
| a coding agent (Claude Code, Codex, ...) | [CLAUDE.md](CLAUDE.md), section "Start here"; Codex and others: [AGENTS.md](AGENTS.md) |
| picking up the work | this README's results, then m8 §24–39 (the answers-only work in time order) and [results/phase2_ideas.md](results/phase2_ideas.md) (every method idea, its rationale and result); [results/plan_answer_only.md](results/plan_answer_only.md) for the original plan |
| looking for the Phase 0 result (instruct student, GSM8K/MATH/puzzles) | [results/phase0_results.md](results/phase0_results.md) |
| working on a stronger level-A attacker (RL) | [results/briefing_levelA_rl.md](results/briefing_levelA_rl.md) |
| looking for a number or a decision rule | [results/m8_audit_design.md](results/m8_audit_design.md): the live design record; every rule is written there before its result (§16–18 for the floor and the testbed) |
| looking for the LIMO-phase results (defenses, attacks) | [results/REPORT.md](results/REPORT.md) |
| looking for the paper | private repo https://github.com/ceferisbarov/antidistillation-overleaf, folder `icml2027_answers/` (findings framing of 2026-11-28); earlier drafts `icml2027_testbed/` and `icml2027_audit/` |

## The argument, in one paragraph

U is the student trained on the teacher's (undefended) solutions, U₀ the untrained student. At attacker level ℓ (A:
owns only the student; B: also a small open instruct model; C: an open instruct model of the teacher's size; D: an
open reasoning model weaker than the teacher), R_ℓ is the best student built without the teacher and F_ℓ the best
student built with the help of the teacher's final answers only (self-training on own attempts that reach the
teacher's answer, or RL rewarded by it). Any answer-preserving defense leaves F_ℓ untouched, so it can protect at most
**P_ℓ = U − F_ℓ**. The teacher is *needed* at level ℓ if U − R_ℓ, and the protectable part *exists* if U − F_ℓ, exceeds a
quarter of U − U₀ with a 95% interval over 3 seeds that excludes 0 (m8 §11, §18).

## Results so far

**How far the answers go (2026-12-03; m8 §31–39, §45).** Test accuracy (%); means of 3 seeds (answers-only rows on
cryptarithms: seed 123). Knights: the fresh test set (first set in m8 §45).

| Student | Knights, Llama | Knights, Qwen | Cryptarithms, Llama | Cryptarithms, Qwen |
| --- | --- | --- | --- | --- |
| untrained | 0.6 | 1.5 | 0.0 | 0.0 |
| teacher's answers only (B1) | 16.0 | 12.0 | 0.1 | 0.1 |
| B1, then RL (B5) | 22.5 | 15.5 | 0.1 | 0.2 |
| answers + renamed (relabeled) copies | 33.9 | 29.7 | 0.4 | 0.3 |
| … then RL, then 5 renaming votes | **36.0** (32.4 to 39.5) | **28.6** (25.7 to 31.5) | 0.4 | 0.3 |
| teacher's solutions (U) | 54.1 | 63.0 (56.8 to 69.1) | 42.0 (34.3 to 49.6) | 52.1 (49.9 to 54.3) |
| recovered share of the gap | **66%** | 44% | 1% | 0% |

**Why the answers do not teach reasoning (m8 §26–38).** The untrained student reaches the teacher's answer in 8 tries
on 6.8% (Llama) / 12.2% (Qwen) of the puzzles, about what guessing gives; it cannot take the first reasoning step (one
unknown given all others: knights 60%, chance 50%; cryptarithms 12–26% of readable replies, chance about 25%), and RL
from the teacher's answers on that step barely moves it (knights 64%, cryptarithms 13% / 36%). Every curriculum built
from the answers (infill, repair, guess-then-repair, mixed), scaffolds, step-level answer-pruned search, answer-space
refinement and RL from untrained Qwen (7.2% against 4.0% for a shuffled-answer control) failed to teach reasoning;
details in [results/phase2_ideas.md](results/phase2_ideas.md) and m8 §29–38.

**Answers-only baselines, instruct student (2026-11-20; m8 §24–25).**

| Setup | Result | m8 |
| --- | --- | --- |
| Phase 0: does Llama-3.2-3B-Instruct gain from the teacher's solutions? (3 seeds) | GSM8K: −3.6 points (field teacher R1-Distill-Qwen-7B, 1,024 tokens), −3.1 (R1-Distill-Qwen-32B, 8,192). MATH: −7.8 and +0.5 (−3.7 to +4.7). **No gap on GSM8K/MATH.** Puzzles: 0.8% → 53.9%, **+53.1 points (50.3 to 55.9)** | §24 |
| MATH recipe check (full fine-tuning instead of LoRA, seed 123) | 52.9% vs 49.1% untrained (+3.8; LoRA 48.3%); still loops on a third of problems. **Conclusion unchanged** | §25.1 |
| Phase 1 on the puzzles: answers-only baselines | B1 (SFT on the teacher's answers alone, no reasoning): **14.9%** on seed 123, 26% of the gap. B2 (self-training with hints): 2.6%, only 95 of 1,712 puzzles solved without the hint. RL from the untrained student (GRPO, 1 epoch): B3 1.0%, B4 0.9%, no gain. B1 over 3 seeds: **16.9%** (30% of the gap). **RL from B1 (B5), 3 seeds: 25.5%, 47% of the gap** (+8.6 over B1, CI 1.7 to 15.5), with no reasoning in the answers. Controls for B1 (3 seeds): own majority answers 1.5%, reference answers 10.5% (unstable, 3.8–19.2) | §25.2 |

**Answer floor and attacker ladder, base student (2026-11-15; now the paper's appendix).**

| Setup | Result | m8 |
| --- | --- | --- |
| GSM8K setup (Distillation Game; teacher R1-Distill-Qwen-7B; Llama-3.2-3B student; 3 seeds) | U 59.8%. Level B and C students on open models' solutions: 59.8% and 58.9%, so **nothing protectable**. Level A: own student 0.6%, answers-only floor F_A (few-shot STaR) **35.2%**, so **at most 24.6 points protectable**; teacher needed, +24.5 (21.6 to 27.5) vs margin 14.8 | §12, §13 |
| Same, RL as the answers-only attack at level A | GRPO alone with Javaheri et al.'s stabilizers, 600 steps, best checkpoint: 32.1% (35.3 / 28.3 / 32.6); STaR then GRPO 30.2%; first GRPO settings collapsed (2.1%). **STaR stays the floor** | §13–15 |
| MATH version of the same setup | U 15.5%, level B 15.5%, level C 17.6%: nothing protectable at B, C. Level A not run | §12 |
| How predictable the teacher's answers are (16 tries per problem and model) | GSM8K bits per problem: base student 1.93, Llama-3.2-3B-Instruct 0.39, Qwen2.5-7B-Instruct 0.10. Pre-registered test held at C, failed at B (equal-weight pooling). MATH C still to run | §16 |
| Knights-and-Knaves pilot (Xie et al.'s generator; teacher R1-Distill-Qwen-32B) | At 7 and 8 people the teacher solves 76% and 71%, the best owned model (R1-Distill-Qwen-7B) 28% and 20%: go. Qwen3-8B solves 92–95%, more than the teacher (limitation) | §17 |
| Knights-and-Knaves step 2 (2,000 training puzzles, 1,000 test, 3 seeds, first-answer scoring) | U 48.8%, floor F_D 22.4%, R_D 12.9%, R_C 4.5%, R_B 0.5%, untrained 0.3%. Teacher needed at B, C, D; **protectable part U − F_D = +26.4 (19.7 to 33.1)**. Level A: F_A 1.7% | §18, §20 |
| Defenses on the puzzles | Trace rewriting (Ma et al.'s instruction, gpt-oss-120b): defended student 6.4%, **below the floor**. Corrupting 50% of the answers lowers F_D by only 8.4 points. ADS: no strength keeps the teacher's answers | §21–23 |

Earlier results (LIMO setup, combination students, the MATH full-budget and DeepMath pilots): m8 §9–11 and
results/REPORT.md.

## Setting up a machine

```bash
bash scripts/setup_third_party.sh   # upstream clones under third_party/ext/, plus our patch
bash scripts/setup_envs.sh          # .venv-train (LLaMA-Factory) and .venv-infer (vLLM 0.11, eval)
bash scripts/setup_env_dg.sh        # .venv-dg: the Distillation Game code and all scripts/dg_*.py
bash scripts/check_host.sh          # host profile (GPU interconnect, needs .venv-train); read CLAUDE.md §0.5 first
uv venv .venv-rg --python 3.11 && VIRTUAL_ENV=.venv-rg uv pip install reasoning-gym==0.1.25   # cryptarithm generator
uv venv .venv-r --python 3.12 && VIRTUAL_ENV=.venv-r uv pip install "vllm==0.34.0" "transformers>=5.16.1,<5.23" trl peft accelerate datasets mistral-common psutil   # reasoning student (Ministral-3)
```

Model downloads: on dspl1 models go to the lab's shared cache (`HF_HUB_CACHE`, set in `/etc/environment`; do not set
`HF_HOME`). Use `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and ungated mirrors (`unsloth/Llama-3.2-3B`,
`unsloth/Llama-3.2-3B-Instruct`). Never use another user's token. GPU placement (one group per job, NUMA pinning) is
handled by `scripts/gpu_env.sh`; see CLAUDE.md, "Start here", rule 4.

## Layout

| Path | Contents |
| --- | --- |
| `results/` | all write-ups; `m8_audit_design.md` is the live record of the audit, `REPORT.md` of the LIMO phase |
| `scripts/` | numbered steps: 00–27 the LIMO pipeline (training, eval, defenses, attacks), 28–45 the audit, 46–51 the answer floor and the puzzle testbed (index below) |
| `configs/train/` | LLaMA-Factory yamls, one per (student × condition × seed) |
| `configs/setup2/` | Distillation Game configs for the GSM8K/MATH setup: `{gsm8k,math}_{U,solo_l3i,solo_q7i}_s{123,124,125}.yaml` |
| `src/antidistill/` | defenses (hindsight, PART), attacks (style, re-voice, reconstruction), scoring, data builders |
| `data/` | `dataset_info.json` (LLaMA-Factory registry); `defended/` and `curated/` datasets (mostly not in git, see below) |
| `third_party/LLaMA-Factory/`, `third_party/kim_eval/` | vendored trainer and math eval harness (run the harness from inside its directory) |
| `third_party/ext/` | upstream clones recreated by `scripts/setup_third_party.sh` (see its README) |
| `reference/` | Kim et al.'s own generations, used to validate our grader |
| `tests/` | unit tests (`tests/test_part.py`) |
| `outputs/`, `saves/`, `logs/` | run outputs, checkpoints, logs (not in git; `outputs` and `saves` link to `/data/umid/antidistill/`) |

**Audit scripts (m8 section in brackets).** `28` small students on LIMO (§9.2) · `29`, `31`, `33` setup-2 runs,
attacker ladder and job pool (§9.1, §9.3, §9.4) · `30`, `36_setup1_7b_seeds` LIMO seeds (§9.5) · `32`, `dg_rl_base.py`
RL from the student (§9.3) · `34` DeepMath pilot (§10) · `35`, `37_star_s123_train`, `dg_star.py` self-training,
level A (§9.3) · `38`–`41`, `dg_train_from_traces.py`, `dg_score_vllm.py` the MATH full-budget pilot (§10.1) · `42`
combination students for U_ℓ (§11) · `43` the pilot's combination students (§10.1, §11) · `dg_eval_base.py` the
untrained student.

**Answers-only work (m8 section in brackets).** Knights puzzles: `kk_phase1_sets.py` answers-only sets (B1, controls),
`kk_star.py` self-training, `kk_grpo.py` GRPO (rewards exact, partial, hidden-person; `--shuffle-targets` control;
`--rg-teacher` for the second task), `kk_sample.py` tries per puzzle, `kk_decomp.py`, `kk_judge.py`,
`kk_verify_probe.py`, `kk_repair_probe.py` the gap breakdown and probes (§25–28); `kk_task_sets.py` repair, infill,
guess and scaffold sets, `kk_hidden_acc.py` infill scoring (§29–31); `kk_views.py` renamed copies, infill views,
identical copies (§31–32); `kk_refine.py` answer-space refinement and renaming votes (§33, §37); `kk_aps.py`
answer-pruned stepwise search (§38). Cryptarithms (`.venv-rg` for Reasoning Gym, CPU only): `rg_build.py` puzzles
(unique solutions, distinct up to renaming), `rg_common.py` answer parsing and scoring, `rg_pilot.py` teacher, students
and scoring, `rg_sets.py` U and B1 sets, `rg_views.py` relabeled copies, `rg_task_sets.py` infill sets,
`rg_hidden_acc.py` (§34–38). Launchers: `57`–`63` Phase 0–1, `64`–`72` Phase 2 waves, `73` refinement, `74`, `75`,
`77` the second-task pilots, `76` Qwen, `78` the second-task build, `79` seeds and attackers, `80` cryptarithm infill
RL, `81` the lr-2e-4 rerun, `82` Qwen's knights attackers.

**Floor and testbed scripts (m8 section in brackets).** `46` STaR then GRPO, `47` GRPO alone, `48` GRPO with
stabilizers, all with `dg_rl_base.py` (§13–15) · `49_answer_dist.sh`, `dg_answer_dist.py`, `answer_bits.py` how
predictable the teacher's answers are (§16) · `kk_make.py` puzzles (Xie et al.'s generator), `50_kk_pilot.sh`,
`kk_pilot.py` the pilot and its answer checker (§17) · `51_kk_step2.sh`, `kk_build.py` (training sets, F_D's hint
round), `kk_sft.py` (student training), `kk_eval.py` (student scoring) step 2 (§18).

## Data not in git

Datasets of tens of MB that are regenerated by a script stay out of git. **The copies made before 2026-10-29 were lost
when dspl1 was rebuilt**; the numbers recorded in `results/` stand, but each file below must be regenerated before a
new experiment can use it (sampled data will differ from the lost copies):

| File(s) | Made by |
| --- | --- |
| `data/raw/limo_v2.json` | `scripts/01_fetch_data.py` |
| `data/defended/limo_part*.json` (PART) | `scripts/45_generate_part.sh` |
| `data/curated/recon7b_*.json`, `limo_recon_*.json` (Solo, Search, Style) | `src/antidistill/attacks/epistemic_reconstruction.py` (model served by `scripts/40_serve_teacher.sh`) |
| `data/curated/style_part*.json`, `revoice_part*.json` | `src/antidistill/attacks/style_part.py`, `revoice.py` |
| `data/curated/limo_mixed_*.json` | `scripts/50_make_mixed_dataset.py` |
| `outputs/setup2/` (teacher and Solo solutions of setup 2, per seed) | `scripts/29_setup2_run.sh`, `31_setup2_ladder.sh`, `33_setup2_pool.sh` |
| `outputs/setup3_math/` (long-budget teacher, pilot students and scores) | `scripts/39`–`41`, `40_math_pilot.sh` |
| `outputs/setup2_answers/` (16 tries per problem and owned model) | `scripts/49_answer_dist.sh` |
| `data/kk/*.jsonl` (puzzles; deterministic given the seeds in m8 §17–18) | `scripts/kk_make.py` |
| `outputs/kk_phase1/`, `outputs/kk_phase2/` (answers-only students, sets, refinement and votes) | launchers `59`–`82` |
| `outputs/rg_pilot*/`, `outputs/rg/crypt/` (cryptarithm pilots, teacher tries, sets, students) | launchers `74`–`81`; the puzzles themselves (`data/rg/`) are in git |
| `outputs/kk_pilot/`, `outputs/kk_step2/` (solutions, training sets, students, scores) | `scripts/50_kk_pilot.sh`, `51_kk_step2.sh` |

The hindsight datasets (`data/defended/limo_hindsight_*.json`, about 5 MB) are in git; use `limo_hindsight_chat.json`
(v2), not the v1 file (CLAUDE.md §1).

## Attribution

Builds on Kim et al. (arXiv:2603.15500), LIMO (Ye et al., COLM 2025), LLaMA-Factory (Zheng et al., ACL 2024), The
Distillation Game (Allouah et al., arXiv:2605.22737), Antidistillation Sampling (Savani et al.) and the
Knights-and-Knaves generator of Xie et al. (arXiv:2410.23123, MIT) and Reasoning Gym (Stojanovski et al., Apache-2.0)
for the cryptarithms. See
`third_party/*/LICENSE`. Files prefixed `_kim_` are verbatim copies of Kim et al.'s code, kept as references.
