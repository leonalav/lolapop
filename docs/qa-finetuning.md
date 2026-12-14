# Q&A fine-tuning — round 1 (2026-12-14)

Base: `runs/ab/gla/best.pt` (decoupled-gate GLA, IF spikes on, 2,000-step / ~4-minute TinyStories pretrain).
Data: `raincandy-u/TinyChat` (Apache-2.0, 100k child-level dialogues → 94.5k train / 2k held out),
speaker A = User, B = Assistant. Out-of-domain check: `HuggingFaceTB/everyday-conversations-llama3.1-2k` test split.

Format: `User: {q}\nAssistant: {a}<EOS>` per turn. EOS ends every reply, so the existing EOS stop works.

```bash
python -m src.data.qa tinychat --output-dir data/qa_tinychat   # needs data/qa_raw/tinychat/3.json
python -m src.data.qa everyday --output-dir data/qa_everyday
bash scripts/qa_experiments.sh                                  # 4 arms + eval → runs/qa/eval.json
```

## Results (K=1, L40S, bf16 + compile, batch 32 × 512, lr 3e-4, ~3 min per 1,000 steps)

| arm | held-out answer CE | out-of-domain answer CE | story CE (forgetting) | stops with EOS | memory probes |
|---|---|---|---|---|---|
| base (no fine-tune) | 4.054 | 6.419 | **2.038** | 13% | 1/8 |
| masked (answer-only loss, 1k steps) | 0.773 | 6.702 | 3.762 | 100% | 3/8 |
| full (loss on all tokens, 1k steps) | 0.775 | 6.641 | 4.017 | 100% | 4/8 |
| **mix25** (masked + 25% stories, 1k steps) | 0.879 | **6.163** | **2.122** | 100% | 3/8 |
| masked_long (masked, 2k steps) | **0.663** | 6.776 | 4.166 | 100% | 2/8 |

Findings:
- The model learns the Q&A format quickly. It gives short, on-topic answers ("A dog has four legs.", "The sky is blue.") and always stops.
- Without rehearsal, fine-tuning on chat badly damages story ability: story CE goes from 2.04 to 3.8–4.2. Mixing in 25% stories keeps story CE at 2.12 and gives the best out-of-domain score. The cost is +0.1 nats of in-domain answer CE. **Use mix25 as the default.**
- Answer-only vs all-token loss: no measurable difference at this scale.
- 2k steps still improves held-out answer CE, but the train/held-out gap grows from 0.02 to 0.07, and forgetting gets worse.
- **The model barely uses facts from earlier turns.** It answers "What is my name?" with "My name is Tom." after being told "Sam", and gets cat colour wrong. Its "hits" on dog name ("Max") and age ("7") are also TinyChat's most common answers. The probe set is small (8) and confounded, so it needs to be replaced by randomized recall data.
- Adult assistant Q&A (out-of-domain) stays poor (CE ≈ 6.2–6.8). The model has no general knowledge beyond TinyStories.

# Round 2: multi-turn recall, attention A/B (2026-12-14)

Recall data (`python -m src.data.recall --output-dir data/qa_recall --probe-out data/qa_recall/probes.jsonl`):
38k synthetic chats. The user states 1–3 facts (name, pet, sibling, colour, place, age, food, toy), 0–6 TinyChat turns follow, then the user asks about the facts.
The 600 test questions use names, places, foods and toys from a disjoint pool **never seen in training**. They also contain no echo of the value in the assistant's reply, so a correct answer has to be copied from the user's earlier turn.

Every arm uses TinyChat + recall data + 25% stories, 1,500 steps, the same data order and answer-only loss. Only the starting checkpoint differs (`bash scripts/qa_round2.sh`).

| arm (start checkpoint) | TinyChat answer CE | recall accuracy | adult-assistant CE | story CE |
|---|---|---|---|---|
| round-1 mix25 (no recall data) | 0.879 | 2.7% | 6.16 | 2.12 |
| legacy attention, spikes on | 0.851 | **1.7%** | 6.03 | 2.13 |
| **new attention (gla), spikes on** | 0.846 | **14.8%** | 6.18 | 2.11 |
| new attention, spikes off | **0.750** | **25.5%** | 6.09 | **2.01** |

Recall accuracy by unrelated turns between the fact and the question (0 → 6): gla 0.20 → 0.12, no-spike 0.36 → 0.18, legacy ≈ 0 throughout.

Findings:
- **The attention fix is what makes recall possible.** The legacy model learns the answer *form* ("Your name is Mark.") but fills it with a random training value. Its recall stays at the no-recall-data control level. The new attention gets 9× more right. With 600 probes the standard error is about ±1.5 points, so this is not noise, though it is a single seed.
- **Spikes cost about 40% of recall** (14.8% vs 25.5%), consistent with the pretraining A/B.
- **Most of the recall is choosing from small closed sets, not copying new words.** By slot (gla / no-spike): age 75% / 74% (10 options), colour 24% / 84% (13 options). Novel names, places, foods and toys score 0–13%; the model mostly answers with a value from its *training* pool. The training pools are small (142 names, 84 places), so memorizing the pool is easier than learning to copy.
- Adding recall data did not hurt anything else: TinyChat answer CE improved (0.879 → 0.846) and story CE stayed about 2.1.

# Round 3: invented values to force copying (2026-12-14), negative result

Same recipe as round 2, but in the recall chats 70% of names, places, foods and toys are invented words ("Planprik", "Korcust"; `--invent 0.7`, `data/qa_recall_open`, `bash scripts/qa_round3.sh`). The hypothesis: if memorizing a value pool is useless, the model has to copy. Scored on the **same** round-2 test questions.

| starting checkpoint | round 2 recall | round 3 recall | round 3 TinyChat answer CE |
|---|---|---|---|
| old attention, spikes on | 1.7% | 1.3% | 0.858 |
| **new attention, spikes on** | **14.8%** | 8.3% | 0.852 |
| new attention, spikes off | 25.5% | 5.3% | 0.753 |

Findings:
- **The hypothesis was wrong at this scale.** Recall got worse, not better. The models learned to put *some* invented-looking word in the answer slot ("You live in Bloun.", "Your favorite toy is a klendklai.") instead of copying the one from the chat. Novel names and places still score 0–5%.
- Even closed-set slots fell: the no-spike model's age recall went from 74% to 13%, which is about chance. Either the invented-word data disrupted what the model had learned, or round 2's numbers carry large run-to-run variance. Every arm so far is a single seed, so the two can't be told apart yet.
- **One finding holds across both rounds:** the old attention never learns recall (1–2%), and the new attention always beats it.
- Other skills are unchanged: answer CE, story CE (≈2.1) and EOS stopping are the same as in round 2.

**Current best recipe remains round 2:** TinyChat + closed-pool recall chats + 25% stories, starting from the new-attention checkpoint (`runs/qa2/recall_gla`, spikes on).

# Seed repeats of round 2 (2026-12-14)

The round-2 recipe was run again with seeds 43 and 44 (`bash scripts/qa_seeds.sh`, results in `runs/qa2_seeds/eval.json`). The seed changes only the fine-tuning shuffle order. Mean ± standard deviation over 3 seeds:

| starting checkpoint | recall accuracy | per-seed recall | TinyChat answer CE | story CE |
|---|---|---|---|---|
| **new attention, spikes on** | **14.9% ± 2.8** | 14.8 / 12.2 / 17.8 | 0.845 ± 0.001 | 2.109 ± 0.002 |
| new attention, spikes off | **27.3% ± 1.7** | 25.5 / 28.8 / 27.5 | 0.749 ± 0.001 | 2.011 ± 0.000 |

Findings:
- **Round 2 replicates.** The spike cost on recall (~12 points, about 45% relative) is far larger than the seed spread. Losses barely move between seeds (sd ≈ 0.001).
- **Round 3's drop was real, not noise.** Spiking 8.3% and no-spike 5.3% are both below every round-2 seed. Invented-value training data genuinely hurts at this scale.
- Most of the spiking model's seed variance comes from colour recall (14% / 24% / 46%). Recall of novel names, pets, places and foods is the same in every seed (0–7%, ~24% for no-spike food), so **no seed copies unseen words**.
- Recall declines with distance in every seed (spiking: ~19% at 0 unrelated turns → ~11% at 6).

Likely bottleneck: the base checkpoints come from a 4-minute pretrain. Exact copying of new words usually emerges only with much more pretraining, so the 4-hour checkpoint is the next real test. Rerun `scripts/qa_round2.sh` (and `qa_seeds.sh`) with `runs/ab/*` replaced by the new checkpoints.
