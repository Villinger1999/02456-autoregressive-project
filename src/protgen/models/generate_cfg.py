from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from protgen.data import ProteinDataset, FAMILIES, total_tokens
from protgen.models.cfg_c import ConditionalProteinRNN

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "src/protgen/model_weights"

PAD_ID = total_tokens.index("<PAD>")
BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")


@torch.no_grad()
def generate_cfg(model, target_family, lam=1.0,max_len=127, device="cpu"):
    
    model.eval()
    tok = torch.tensor([[BOS_ID]], device=device)

    y_cond = torch.tensor([target_family], device=device)
    y_uncond = torch.tensor([model.null_family_id], device=device)

    h_cond = None
    h_uncond = None
    tokens = []

    for _ in range(max_len):

        logits_cond, h_cond = model(tok, y_cond, h_cond)

        logits_uncond, h_uncond = model(tok, y_uncond, h_uncond)

        # Combine conditional and unconditional predictions
        logits = logits_uncond + lam * (logits_cond - logits_uncond)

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

    # Load pretrained conditional RNN
    model = ConditionalProteinRNN().to(device)

    model.load_state_dict(torch.load(WEIGHTS / "cfg.pt",map_location=device,weights_only=True))

    ds = ProteinDataset(ROOT / "data/test.csv")

    target = FAMILIES.index("HPr")
    n_sequences = 256

    save_dir = ROOT / "results/sequences"
    save_dir.mkdir(parents=True, exist_ok=True)

    for lam in (0.0, 0.5, 1.0, 2.0, 5.0):
        seqs = [generate_cfg(model,target_family=target,lam=lam,device=device) for _ in range(n_sequences)]
        df = pd.DataFrame({"id": [f"sample_{i}" for i in range(n_sequences)],"sequence": [ds.decode(s) for s in seqs]})
        df.to_csv(save_dir / f"cfg_lambda_{lam}.csv",index=False)
        print(f"Generated {n_sequences} sequences for lambda={lam}")

