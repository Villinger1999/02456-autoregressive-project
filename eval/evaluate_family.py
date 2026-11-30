from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from protgen.data import FAMILIES, total_tokens
from protgen.models.RNN_v import ProteinRNN
from protgen.models.guidance import FamilyHead, hidden_states
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "src/protgen/model_weights"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pretrained RNN
rnn_model = ProteinRNN().to(device)

rnn_model.load_state_dict(torch.load(WEIGHTS / "rnn.pt",map_location=device,weights_only=True))

# Load pretrained classification head
head = FamilyHead().to(device)

head.load_state_dict(torch.load(WEIGHTS / "family_head.pt",map_location=device,weights_only=True))

rnn_model.eval()
head.eval()

BOS_ID = total_tokens.index("<BOS>")
target = FAMILIES.index("HPr")

@torch.no_grad()
def predict_family(sequence):

    # Convert amino acids into token IDs
    tokens = [BOS_ID] + [total_tokens.index(aa) for aa in sequence]

    x = torch.tensor([tokens], device=device)

    # Obtain hidden states from frozen RNN
    out, _ = hidden_states(rnn_model, x)
    
    # Classify using the final hidden state
    logits = head(out[:, -1, :])

    probs = F.softmax(logits, dim=-1)

    predicted = probs.argmax(dim=-1).item()

    return FAMILIES[predicted], probs[0, target].item()


for model in ["cg", "cfg"]:

    results = []

    for lam in ["0.0", "0.5", "1.0", "2.0", "5.0"]:

        path = ROOT / (f"results/sequences/{model}_lambda_{lam}.csv")
        df = pd.read_csv(path, keep_default_na=False)

        predictions = []
        probabilities = []

        for seq in df["sequence"]:
            if not seq or any(aa not in "ACDEFGHIKLMNPQRSTVWY" for aa in seq):
                predictions.append("Invalid")
                probabilities.append(float("nan"))
                continue

            family, prob = predict_family(seq)

            predictions.append(family)
            probabilities.append(prob)

        df["predicted_family"] = predictions
        df["target_probability"] = probabilities

        target_rate = (df["predicted_family"] == "HPr").mean()

        results.append({"lambda": lam,"n": len(df),"target_family_rate": target_rate,"mean_target_probability":df["target_probability"].mean()})

        save_dir = ROOT / f"results/eval/{model}"
        save_dir.mkdir(parents=True, exist_ok=True)

        df.to_csv(save_dir / f"membership_{lam}.csv",index=False)

        print(f"{model.upper()}, lambda={lam}, "f"HPr membership={target_rate:.2%}")

    summary = pd.DataFrame(results)
    summary.to_csv(save_dir / "family_summary.csv",index=False)
    

lambdas = ["0.0", "0.5", "1.0", "2.0", "5.0"]

for model in ["cg", "cfg"]:

    membership_rates = []

    for lam in lambdas:

        df = pd.read_csv(ROOT / f"results/sequences/{model}_lambda_{lam}.csv",keep_default_na=False)

        hits = 0

        for seq in df["sequence"]:

            if not seq or any(aa not in "ACDEFGHIKLMNPQRSTVWY" for aa in seq):
                continue

            family, prob = predict_family(seq)

            if family == "HPr":
                hits += 1

        rate = 100 * hits / len(df)
        membership_rates.append(rate)

        print(f"{model}, lambda={lam}: {rate:.2f}%")

    plt.figure(figsize=(7, 4))

    plt.plot(lambdas, membership_rates, marker="o")

    plt.xlabel(r"Guidance strength lambda")
    plt.ylabel("Predicted HPr membership (%)")
    plt.title(model.upper())
    plt.xticks(lambdas)
    plt.ylim(0, 100)
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        ROOT / f"results/eval/{model}_membership.png"
    )

    plt.close()