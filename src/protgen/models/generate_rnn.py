from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from protgen.data import ProteinDataset, total_tokens
from protgen.models.RNN_v import ProteinRNN

ROOT = Path(__file__).resolve().parents[3]

PAD_ID = total_tokens.index("<PAD>")
BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")


@torch.no_grad()
def generate(model, max_len=127, device="cpu"):
    model.eval()

    tok = torch.tensor([[BOS_ID]], device=device)
    h = None
    tokens = []

    for _ in range(max_len):

        logits, h = model(tok, h)
        logits = logits[0, -1, :]

        logits[PAD_ID] = -float("inf")
        logits[BOS_ID] = -float("inf")

        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)

        if nxt.item() == EOS_ID:
            break

        tokens.append(nxt.item())
        tok = nxt.view(1, 1)

    return torch.tensor(tokens, dtype=torch.long)


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ProteinRNN().to(device)
    model.load_state_dict(torch.load(ROOT / "src/protgen/model_weights/rnn.pt",map_location=device,weights_only=True))
    ds = ProteinDataset(ROOT / "data/test.csv")

    n_sequences = 256

    sequences = [ds.decode(generate(model, device=device)) for _ in range(n_sequences)]

    df = pd.DataFrame({"id": [f"sample_{i}" for i in range(n_sequences)],"sequence": sequences})

    save_dir = ROOT / "results/sequences"
    save_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(save_dir / "rnn_generated.csv", index=False)

    print(df)