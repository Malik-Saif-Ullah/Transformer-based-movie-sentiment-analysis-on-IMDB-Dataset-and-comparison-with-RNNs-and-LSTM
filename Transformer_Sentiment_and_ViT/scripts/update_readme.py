"""Fill the result sections of README.md from the files the notebook wrote to results/.

Usage (from the repository root):
    python scripts/update_readme.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
README = ROOT / "README.md"


def read(name, required=True):
    path = RES / name
    if not path.exists():
        if required:
            sys.exit(f"Missing {path}. Run the notebook first and copy its results folder into this repository.")
        return ""
    return path.read_text(encoding="utf-8").strip()


def figure(caption, fname):
    return [f"**{caption}**", "", f"![{caption}](results/{fname})", ""] if (RES / fname).exists() else []


def inject(text, tag, body):
    pattern = re.compile(rf"(<!-- {tag}:START -->).*?(<!-- {tag}:END -->)", re.S)
    if not pattern.search(text):
        sys.exit(f"Marker {tag} not found in README.md")
    return pattern.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(2)}", text)


results = ["### Test set comparison", "", read("results_table.md"), "",
           "Test accuracy has a 95% sampling interval of roughly ±1 to 2 points with 2,000 test reviews.", ""]
results += figure("Figure 1: Transformer training and validation curves", "fig1_transformer_curves.png")
results += figure("Figure 2: validation accuracy per epoch, all three models", "fig2_val_accuracy_all.png")
results += figure("Figure 3: test F1 and training time", "fig3_f1_and_time.png")
seed = read("seed_check.md", required=False)
if seed:
    results += ["### Supplementary: seed variability (five extra seeds)", "", seed, ""]

attention = [read("attention_notes.md"), ""]
attention += figure("Figure 4: attention heatmap and attention received per word", "fig4_attention_heatmap.png")
attention += figure("Figure 5: attention of each head", "fig5_attention_heads.png")

vit = ["### Test set results", "", read("vit_results.md"), ""]
vit += figure("Figure 6: an image cut into 16 patches", "fig6_vit_patches.png")
vit += figure("Figure 7: ViT training and validation curves", "fig7_vit_curves.png")
vit += figure("Figure 8: ViT confusion matrix", "fig8_vit_confusion.png")
vit += figure("Figure 9: ViT sample predictions (green correct, red wrong)", "fig9_vit_predictions.png")
vit += [read("vit_analysis.md")]

text = README.read_text(encoding="utf-8")
for tag, body in (("RESULTS", results), ("UNSEEN", [read("unseen_predictions.md")]), ("ATTENTION", attention),
                  ("ANALYSIS", [read("analysis.md")]), ("VIT", vit)):
    text = inject(text, tag, "\n".join(body).rstrip())
README.write_text(text, encoding="utf-8")
print("README.md updated.")
