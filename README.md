# Detecting machine refinement with local edit supervision

This repository contains our three-vote method for **AIGCTrustDetect at COLING 2027, Shared Task 1, Phase 2**. See the [technical report](technical_report.pdf) for training objectives, model choices, validation and limitations.

For each article, two Qwen3 classifiers read the boundaries and the complete text respectively. A Qwen4 classifier scores three possible answer digits. We take the equal-weight geometric mean of the three probability vectors, then apply three training-derived punctuation rules. The final model uses no learned formatting correction. All decisions use one article at a time. Batching is for computation only.

## Data and checkpoints

Use the official releases under the [competition rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#rules). The scripts download the files and verify SHA-256 digests. This repository contains code and documentation only. Run all commands from its root. Start with empty `data/`, `artifacts/` and `outputs/` directories.

| Source | Use |
| --- | --- |
| [Official training set](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) | Split 19,200 groups before expanding each group into three articles. Reserve 1,920 groups with seed 2027. |
| [Official Phase 2 data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) | Independent prediction on 1,000 records. IDs are used for output and integrity checks only. |
| [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1) | Both Qwen3 branches use the same base weights and tokenizer. |
| [Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) | Train on UD-Q4_K_XL and apply the selected adapter to UD-IQ2_XXS. The program verifies both shards for each format. |

## Setup

We used Linux, Python 3.13, `curl`, CUDA 13.0 and separate environments for training and inference. Use a compatible NVIDIA driver. The two Qwen4 model downloads total about 60 GB before cache overhead. Keep enough CPU memory for automatic layer offloading. Run each stage in a fresh process. When changing machines, preserve the named artifacts at the same relative paths.

**Qwen3 training** used the versions in [requirements.txt](requirements.txt) on Colab. Keep the CUDA build of PyTorch.

```bash
python -m pip install -r requirements.txt
python reproduce.py prepare
python reproduce.py train-short
python reproduce.py train-long
```

The initial run used an L4 with BF16 and the continuation used a T4 with FP16. Run `prepare` in each fresh environment to populate the model cache. Keep `artifacts/edit17_main/` between training commands. The continuation verifies the second epoch and the original group split. Use `python reproduce.py train-long --resume` with the same training directories to restore a saved optimizer step.

**Qwen3 inference** used a Kaggle T4 with PyTorch 2.11.0+cu130, Transformers 5.20.2 and PEFT 0.22.0. Use an isolated environment or a fresh Kaggle runtime with the corresponding PyTorch build.

```bash
python -m pip install transformers==5.20.2 peft==0.22.0 tokenizers==0.23.3 safetensors==0.8.0 accelerate==1.15.0 huggingface-hub==1.33.0 numpy==2.1.3 scipy==1.16.3 scikit-learn==1.6.1
python reproduce.py prepare
python reproduce.py qwen3
```

The last command loads `artifacts/edit17_main/epoch2.safetensors` and `artifacts/long17_main/epoch1.safetensors` in succession. It writes `artifacts/qwen3/testp2_short.npz` and `artifacts/qwen3/testp2_whole.npz`. Rerun with the same environment and weights to reuse verified 144-article blocks. Full-article inference can need more memory than the training windows. Start with an empty GPU.

**Qwen4** used a Colab GPU runtime for training and a Kaggle T4 for inference. The [wheel lock](qwen4_requirements.txt) lists the packages layered over a provisioned Python 3.13 GPU runtime. It assumes the underlying scientific Python stack, CUDA PyTorch, Triton, Hugging Face Hub, Accelerate and PEFT. Our training runtime had PyTorch 2.14.1+cu130 and Triton 3.8.0. The inference runtime had PyTorch 2.11.0+cu130 and Triton 3.6.0. Run the following setup on each Qwen4 runtime, outside the Qwen3 environment.

```bash
python -m venv --system-site-packages --without-pip .venv-q4
Q4=.venv-q4/bin/python
python -m pip --python "$Q4" install --ignore-installed --no-deps peft==0.22.0
python -m pip --python "$Q4" install --ignore-installed --no-deps --only-binary=:all: --require-hashes -r qwen4_requirements.txt
```

### Train and replay Qwen4

On a sufficiently large BF16 GPU, run `"$Q4" qwen4.py train`. To reproduce the hardware switch, use the two commands below instead. Transfer `artifacts/qwen4/progress.pt` after the first command. Only load checkpoints that you created yourself.

```bash
"$Q4" qwen4.py train --stop-at 2208
"$Q4" qwen4.py train --resume
```

Steps 1–2,208 ran on L4 with four three-article microbatches per optimizer update. Later steps ran on A100 with one batch of twelve. Training keeps the original 4,320-step cosine schedule and exports at the selected step 2,880, after 11,520 fitting groups. Only the answer digit contributes to the loss.

Run the next command on the inference runtime with the saved `artifacts/qwen4/step2880.safetensors`. The two IQ2 shards occupy about 23.4 GB. Prediction uses FP16 and three prompts per batch. The last batch is padded with copies of its final prompt and surplus outputs are dropped.

```bash
"$Q4" qwen4.py predict
```

### Combine all three model outputs

Restore the two Qwen3 score files and `artifacts/qwen4/testp2.npz` under the same project root. Return to the Qwen3 inference environment.

```bash
python reproduce.py combine
```

The command checks the release and ID order, reads the verified scores and writes **`outputs/prediction.json`**. It assigns one integer label per original ID. Human-written text maps to 0, generated text to 1 and machine-refined human text to 2. The program performs no submission or external upload.

### Validation and reproducibility

The following optional commands replay the same procedure on the held-out training groups. Use the corresponding environment for each command.

```bash
python reproduce.py qwen3 --validation
"$Q4" qwen4.py validate
python reproduce.py combine --validation
```

The report distinguishes the T4 single-model measurements from the cross-device ensemble checks on the same 5,760 articles. No hidden labels enter the pipeline. The final prediction file was generated from three T4 outputs. These are the original run's SHA-256 digests, provided to identify the artifacts. Retraining, library versions and differences between GPU kernels can affect the weights and predictions.

| Artifact | SHA-256 |
| --- | --- |
| Qwen3 epoch 2 | `c304cd6f3be5ef05fb4790ea9becbc3e884abcebb8982260af1d5fc990ae71ea` |
| Qwen3 continuation | `f0128ad7decdf91f5a998e82d252063abfeda7c9836bb79afde10a8dc0fe5e0b` |
| Qwen4 step 2,880 | `e7556973b8badc4324fed525444c57e4acb7fe4a35672c9ed54147c3fe1bf2b5` |
| Phase 2 prediction JSON | `67a23456bbab5440190fba4e861726d816f6ad2a77256846ec5ce92ba1cfa81e` |

## Verify the formatting rules

The [rule statistics script](audit_rule_support.py) only opens the official training file. It verifies the SHA-256 digest, counts each article at most once per literal and reports class frequencies for the complete training file, the fitting split and the held-out split. It does not require a model, GPU or test file.

```bash
python audit_rule_support.py
```

In the original run, the human and generated counts were zero for all three literals. The counts below are for class 2. A document can match multiple literals.

| Raw substring | All 19,200 refined articles | Fitting split | Held-out split |
| --- | ---: | ---: | ---: |
| `**` | 2,543 | 2,303 | 240 |
| `..` | 970 | 871 | 99 |
| `#` | 567 | 500 | 67 |
| At least one | 3,767 | 3,395 | 372 |

Only the fitting split determines whether a literal is retained. It must occur in at least 40 refined articles and in zero articles of either other class. A retained literal assigns label 2 to a matching article. Transfer to other domains is uncertain because punctuation and formatting conventions can differ.
