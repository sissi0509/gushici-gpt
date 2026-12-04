# classical-chinese-poetry-gpt · 古诗词 GPT (gǔ shī cí: classical poetry)

A small GPT (18–30M parameters) I built from scratch that writes **classical Chinese poems**: 4- and 8-line regulated verse, and 藏头诗 (acrostic poems whose lines start with given characters).

> 萧森绿树倚云齐，酒熟山家日易西。不道好时来客少，隔墙时有鹧鸪啼。
>
> *Dense green trees lean up to the clouds; the wine is ready at the mountain house, and the sun slips west too soon. Who would think, on such a fine day, so few guests would come: only, beyond the wall, a partridge calling now and then.*
>
> *(written by the 30M model; none of its lines appears in the 500,590 real poems)*

**What I found**
- **More poems beat a bigger model:** adding 274k ordinary poems raised taste by +0.38 (out of 10); making the model 1.5× bigger, only +0.11 to +0.16.
- **Lower loss ≠ better poems:** form is learned (the model follows the tone rules, 平仄 *píngzè*, in 81% of poems vs 74% for real ones), meaning is not (taste: best model 4.76 vs real poems 6.99).
- **Reading classical prose didn't help,** in three designs (prose added, mixed windows, prose instead of more poems): with the same data size, prose scored 0.62 below adding nothing. It reduced overfitting, but less overfitting ≠ better poems.
- **A short poem-only fine-tune gives the best model** (ft-v2-60k): taste 4.76, 藏头诗 4.82.

**How it's judged:** fair loss on held-out poems · code checks of form (rhyme, tones, repeats) · blind LLM judges for taste, with real poems mixed in (藏头诗 shown side by side). [Details](#how-a-model-is-judged-loss-is-not-the-only-standard)

**More:** [FINDINGS.md](FINDINGS.md) (what I learned, with numbers) · [checkpoints/EXPERIMENTS.md](checkpoints/EXPERIMENTS.md) (every run) · [glossary](#glossary-for-english-readers)

## Glossary for English readers
| term | pinyin | meaning |
|---|---|---|
| 古诗词 | gǔ shī cí | classical poetry: 诗 *shi* (poems) and 词 *ci* (song lyrics) |
| 近体诗 | jìn tǐ shī | "regulated verse": fixed length, rhyme and tone rules (from the Tang dynasty on) |
| 绝句 / 律诗 | jué jù / lǜ shī | 4-line / 8-line regulated poem; 五绝, 七绝, 五律, 七律 = with 5 or 7 characters per line |
| 平仄 | píng zè | the tone pattern: every character is "level" (平) or "oblique" (仄), and each position in a line has a rule |
| 平水韵 | píng shuǐ yùn | the standard rhyme book of regulated verse (106 rhyme groups, 13th century) |
| 藏头诗 | cáng tóu shī | acrostic poem: the first characters of the lines spell a given word ("head") |
| 唐 宋 金 元 明 清 | | dynasties: Tang (618–907), Song (960–1279), Jin (1115–1234), Yuan (1271–1368), Ming (1368–1644), Qing (1644–1912) |
| 唐诗三百首 / 千家诗 | | *Three Hundred Tang Poems* / *Poems of a Thousand Poets*: the classic school anthologies (the "curated" poems here) |
| 功夫在诗外 | gōng fu zài shī wài | "the real skill of poetry lies outside poetry" (Lu You): read widely, not only poems |


## Why character-level
- In classical Chinese, one character is usually one word.
- Poem rules are counted in characters: 5 or 7 per line, rhyme on the last character, a given first character for 藏头诗 (acrostic poems). With one token per character, all of these are easy to check and to enforce while generating.
- Big models like DeepSeek use byte-level BPE (common words merge into one token). That works for general text, but one token could then cross a line boundary in a poem.

## How it developed

| step | what changed | key result | lesson |
|---|---|---|---|
| **v1** | 226k Tang and Song poems, 18M parameters (6 layers × 384), 20k steps | fair loss 3.93, rhyme 82% | the form comes fast; the meaning wanders |
| **v2** | + 274k poems from later dynasties (Jin, Yuan, Ming, Qing): 500k in all | taste **+0.38** | more poems, even ordinary ones, is the biggest gain |
| v2 bigger | 12 layers, or width 512 (~30M parameters) | loss −0.04 to −0.06, taste +0.11 to +0.16 | lower loss, barely better poems |
| **v3** "Beyond Poems" | + 55.5M characters of classical prose, half of every batch, tagged `<POEM>` / `<PROSE>` | taste 3.99–4.50 vs 4.85 for poems only (round 5) | prose didn't help; more nonsense |
| **v4** + fine-tune | prose and poems in the same window; then 5k steps on poems only | ft-v2-60k **4.76** vs v2-60k 4.70 (round 6) | the fine-tune helps (prose models +0.3); poems only still wins |
| **v5** "same size" | v1 poems + prose = v2's size, instead of more poems | taste 4.09 vs 4.71 (nothing added) and 4.72 (more poems) (round 7) | prose is worse than adding nothing; less overfitting ≠ better poems |

Taste = blind LLM judge, out of 10 (real poems ≈ 7); compare only within one round. Analysis: [FINDINGS.md](FINDINGS.md) · every run: [checkpoints/EXPERIMENTS.md](checkpoints/EXPERIMENTS.md) · best poems: [judge/BEST_POEMS.md](judge/BEST_POEMS.md).

## How a model is judged (loss is not the only standard)
- **Fair loss:** every held-out poem scored from its own first character, the same test for every model (`evaluate.py`).
- **Form:** code checks rhyme (平水韵 rhyme book), the 平仄 tone pattern and repeats on 500 poems per model, with real poems as the yardstick (`score_samples.py`, `checker.py`).
- **Taste:** fresh blind LLM judges score sense, coherence, imagery and feeling, with real poems mixed in (`judge/PROMPT.md`).
- **藏头诗:** the same 50 unseen heads × 3 seeds for every model; each head's poems are shown side by side and ranked (`judge/acrostic_grouped.py`).
- **Copying:** lines found word for word in the 500,590 real poems (`judge/copies.py`).

Can the LLM judge be trusted? On 250 real and model poems it ranks famous > little-known > random real > model poems, and a second strong judge (DeepSeek) agrees at 0.91: [FINDINGS, question 5](FINDINGS.md#5--can-an-llm-judge-taste-yes-after-checking-it).

**Ideas for later:** titles (`<题>秋月<诗>…` = title "Autumn Moon", then the poem) · fine-tuning on the best poems · DPO / RL with a code-checked reward (rhyme, tones) · poet style · sampling temperature 0.8 · comparing with a LoRA fine-tune of a small pretrained model (Qwen).

## Data
| data | source | license | kept |
|---|---|---|---|
| poems v1 | [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry): Tang + Song poems, the school anthologies 唐诗三百首 and 千家诗 | MIT | 226,160 poems |
| poems v2 | [Werneror/Poetry](https://github.com/Werneror/Poetry): Jin, Yuan, Ming, Qing poems | MIT | + 274,430 |
| classical prose (v3, v5) | [NiuTrans/Classical-Modern](https://github.com/NiuTrans/Classical-Modern), chinese-poetry, Wikisource (文选 *Selections of Refined Literature*), Daizhige (周易 *Book of Changes*, training only) | MIT · CC BY-SA · see SOURCE | 55.5M characters |

Only regulated verse is kept (4 or 8 lines × 5 or 7 characters), converted to simplified characters and deduplicated; poem val/test sets never change, so every model is tested on the same poems. Raw files are not in the repo. Downloads, licenses and the full book list: [data/SOURCE.md](data/SOURCE.md) · checksums: [data/MANIFEST.md](data/MANIFEST.md) · prose cleaning: [data/PROSE_REPORT.md](data/PROSE_REPORT.md).

## Run it yourself
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# download the raw data first: see data/SOURCE.md
.venv/bin/python prepare_data.py                                       # data v1: clean, dedup, vocab, split (~20 s)
.venv/bin/pytest -q
.venv/bin/python train.py --name my-run --max-iters 5000               # 18M model, ~2 h on an M3
.venv/bin/python sample.py checkpoints/my-run/ckpt.pt                  # write poems
.venv/bin/python sample.py checkpoints/my-run/ckpt.pt --head 春夏秋冬    # 藏头诗 (acrostic)
.venv/bin/python evaluate.py checkpoints/my-run/ckpt.pt                # fair loss
.venv/bin/python score_samples.py checkpoints/my-run/ckpt.pt           # form checks
```
- **Data versions** (`train.py --data`): `v1` (default) · `v2`: build with `python -m preprocess.v2` · `v3`: `python -m preprocess.prose`, then `python -m preprocess.v3`, train with `--poem-frac 0.5` · `v5`: the v3 prose, `--poem-frac 0.434` · `v6`: v1 poems + all the prose; `--poems N` trains on N poems (same mix of forms, smaller sets inside bigger ones), `--poem-frac 0.0` = prose only.
- **Early stop:** `--patience K` stops when the val loss hasn't improved for K evals.
- **Large-model test:** `llm/` writes poems with a pretrained base model (Qwen2.5-7B) using the same seeds and 藏头诗 (acrostic) heads as our models: a page of 4 little-known example poems (no titles), the heads forced one Chinese character at a time. `scripts/qwen_generate.sbatch`.
- **Fine-tune:** `--init-from checkpoints/<run>/ckpt.pt --lr 1e-4 --lr-decay --warmup 200 --max-iters 5000`.
- **Code:** `model.py` (the *Let's build GPT* model with nanoGPT refinements: all heads as one tensor, fused attention) · `train.py` · `tokenizer.py` (one character = one token; vocab 9,813) · `checker.py` (rhyme and tone rules) · `judge/` (LLM judging) · `notebooks/` (step-by-step walkthroughs of the tokenizer, model and training).
