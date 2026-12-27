"""Build README.md from scratch using the result files written by the notebook.

Run from the repository root (the folder that holds README.md):
    python build_readme.py

It works with a tidy layout (notebooks/ and results/ folders) or with all files in one folder.
"""
import sys
from pathlib import Path

USER = "Malik-Saif-Ullah"
REPO = "Transformer-based-movie-sentiment-analysis-on-IMDB-Dataset-and-comparison-with-RNNs-and-LSTM"
NOTEBOOK = "Transformer_Sentiment_and_ViT.ipynb"

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results" if (ROOT / "results" / "results_table.md").exists() else ROOT
RES_REL = RES.relative_to(ROOT).as_posix() if RES != ROOT else ""

nb_path = next((p for p in ROOT.rglob(NOTEBOOK) if ".git" not in p.parts), None)
if nb_path is None:
    sys.exit(f"Could not find {NOTEBOOK} inside {ROOT}.")
NB_REL = nb_path.relative_to(ROOT).as_posix()
COLAB = f"https://colab.research.google.com/github/{USER}/{REPO}/blob/main/{NB_REL}"
if nb_path.stat().st_size < 200_000:
    print("WARNING: the notebook is small, so it probably has no outputs. Run it in Colab, then use "
          "File > Download > Download .ipynb and put that file here before pushing.")


def read(name, required=True):
    path = RES / name
    if not path.exists():
        if required:
            sys.exit(f"Missing {path}")
        return ""
    return path.read_text(encoding="utf-8").strip()


def img(caption, fname):
    if not (RES / fname).exists():
        return ""
    ref = f"{RES_REL}/{fname}" if RES_REL else fname
    return f"**{caption}**\n\n![{caption}]({ref})\n\n"


results_table = read("results_table.md")
seed = read("seed_check.md", required=False)
unseen = read("unseen_predictions.md")
attention = read("attention_notes.md")
analysis = read("analysis.md")
vit_table = read("vit_results.md")
vit_analysis = read("vit_analysis.md")

layout = ["```"]
layout.append(f"{NB_REL:<46}the full project, runs top to bottom")
if RES_REL:
    layout.append(f"{RES_REL + '/':<46}tables and figures written by the notebook")
layout.append(f"{'build_readme.py':<46}rebuilds this README from the result files")
layout.append("```")

part1_figs = (img("Figure 1: Transformer training and validation curves", "fig1_transformer_curves.png")
              + img("Figure 2: validation accuracy per epoch, all three models", "fig2_val_accuracy_all.png")
              + img("Figure 3: test F1 and training time", "fig3_f1_and_time.png"))
att_figs = (img("Figure 4: attention heatmap and attention received per word", "fig4_attention_heatmap.png")
            + img("Figure 5: attention of each head", "fig5_attention_heads.png"))
vit_figs = (img("Figure 6: an image cut into 16 patches", "fig6_vit_patches.png")
            + img("Figure 7: ViT training and validation curves", "fig7_vit_curves.png")
            + img("Figure 8: ViT confusion matrix", "fig8_vit_confusion.png")
            + img("Figure 9: ViT sample predictions (green correct, red wrong)", "fig9_vit_predictions.png"))

readme = f"""# Transformer Based Movie Sentiment Analysis on IMDB, Comparison with RNN and LSTM, and a Basic Vision Transformer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})

**CSE848 Class Activity and Assignment 3.** Open the notebook in Colab with the badge above, or use this link: [{NOTEBOOK}]({COLAB})

* **Part 1.** A one block Transformer classifies IMDB movie reviews as positive or negative and is compared with the SimpleRNN and LSTM from Assignment 2, on the same data split, with attention heatmaps and predictions on five unseen reviews.
* **Part 2.** A basic Vision Transformer (ViT), trained from scratch with no pretrained weights, classifies Fashion MNIST images.

## Results at a glance

{results_table}

Test accuracy has a 95% sampling interval of roughly ±1 to 2 points with 2,000 test reviews, so small gaps between models are not reliable on their own.

## Contents

* [How to run](#how-to-run)
* [Experimental setup](#experimental-setup)
* [Part 1 results](#part-1-results)
* [Predictions for five unseen reviews](#predictions-for-five-unseen-reviews)
* [Attention heatmap](#attention-heatmap)
* [Part 1 discussion](#part-1-discussion)
* [Part 2: Vision Transformer](#part-2-vision-transformer)
* [Method notes](#method-notes)
* [Handout checklist](#handout-checklist)
* [Repository layout](#repository-layout)
* [References](#references)

## How to run

**Colab.** Click the badge, then choose **Runtime > Change runtime type > T4 GPU** and **Runtime > Run all**. You only need to be signed in to Google. The notebook downloads both datasets through Keras.

**Local.**

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib ipywidgets jupyterlab
jupyter lab {NB_REL}
```

Seeds are fixed, but GPU kernels can still cause small run to run differences, and timings depend on the hardware.

## Experimental setup

**Part 1: IMDB sentiment**

| Item | Setting |
|:--|:--|
| Data | Keras IMDB, 5,000 word vocabulary, same seed 42 split as Assignment 2 |
| Subsets | 6,000 train, 1,500 validation, 2,000 test reviews, each padded or cut to 120 tokens |
| Embeddings | Token embedding of size 32 plus learned position embedding |
| Transformer | One block, 4 attention heads, skip connection and layer norm after attention and after the feed forward layers, Dense(64, ReLU) then Dense(32), masked average pooling, Dense(1, sigmoid) |
| Padding | Ignored in attention (key mask) and in pooling (masked mean) |
| Training | Adam, binary cross entropy, 3 epochs, batch size 128 |
| Compared with | SimpleRNN(32) and LSTM(32), retrained in the same notebook with the same settings |

**Part 2: Fashion MNIST ViT**

| Item | Setting |
|:--|:--|
| Data | 54,000 train, 6,000 validation (seed 42 split of the official training set), 10,000 official test images |
| Patches | 28 by 28 image cut into 16 patches of 7 by 7 pixels |
| Model | Linear patch embedding to 64 dimensions, class token, learned position embeddings, 3 pre norm Transformer blocks with 4 heads, feed forward width 128 with GELU, Dense(10, softmax) |
| Training | Adam (learning rate 0.001), sparse categorical cross entropy, batch size 128 |

## Part 1 results

The table is in [Results at a glance](#results-at-a-glance). Training curves and comparison charts:

{part1_figs}{"### Supplementary: seed variability (five extra seeds)" + chr(10) + chr(10) + seed + chr(10) if seed else ""}
## Predictions for five unseen reviews

Five reviews from the official test reviews that were never used for training, validation or testing. Five reviews are an illustration, not an evaluation.

{unseen}

## Attention heatmap

{attention}

{att_figs}Attention weights show where the model looked and are not proof of why it decided. Colours show attention relative to the uniform share 1/n on a fixed scale, so a flat pattern looks flat.

## Part 1 discussion

{analysis}

## Part 2: Vision Transformer

{vit_table}

{vit_figs}{vit_analysis}

## Method notes

* **Same split as Assignment 2.** The seed 42 permutations are drawn in the same order, so the training, validation and test reviews are identical. The test set is evaluated once per model, after training, and never used to choose anything.
* **Fair comparison.** SimpleRNN and LSTM are retrained in the same notebook, so all three models share the same machine, seed and optimizer settings, and their training times are comparable.
* **Padding.** Keras pads at the front with id 0. The attention layer receives a key mask so that real words never attend to padding, and pooling averages over real tokens only.
* **Normalisation.** The text Transformer uses post norm as the handout specifies. The ViT uses the pre norm form of the original ViT.
* **Training time.** Wall clock time of `model.fit`, including the validation pass after every epoch, measured after one warm up. Read the times as belonging to the hardware used.
* **Train accuracy in the tables** is measured again on the finished model, because the value Keras reports during training is a running average over the epoch.
* **ViT.** Trained from scratch, with no augmentation and no CNN baseline, so no claim is made about how it compares with a convolutional network.

## Handout checklist

| Required item | Where |
|:--|:--|
| Same data and split, 120 tokens, embeddings of size 32, position embeddings, shapes displayed | Notebook Section 2 |
| Transformer with 4 heads, skip connections, layer norm, feed forward Dense(64) then Dense(32), masked pooling, sigmoid output | Notebook Section 3 |
| Test accuracy, F1, training time, parameter count | Part 1 results table |
| Training and validation accuracy graphs | Figure 1 |
| Predictions for five unseen reviews | Unseen reviews table |
| Attention heatmap and which words receive attention | Attention heatmap section |
| Comparison of the three models | Part 1 discussion |
| Basic ViT on Fashion MNIST with patches and embeddings, no pretrained model | Part 2 |
| Working notebook | `{NB_REL}` |

## Repository layout

{chr(10).join(layout)}

## References

* Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
* Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021.
* Jain and Wallace, "Attention is not Explanation", NAACL 2019.
* Wiegreffe and Pinter, "Attention is not not Explanation", EMNLP 2019.
"""

(ROOT / "README.md").write_text(readme, encoding="utf-8")
print(f"README.md written. Colab link: {COLAB}")
