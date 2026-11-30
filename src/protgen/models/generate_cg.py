from pathlib import Path

import pandas as pd
import torch

from protgen.data import ProteinDataset, FAMILIES
from protgen.models.RNN_v import ProteinRNN
from protgen.models.guidance import FamilyHead, generate

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "src/protgen/model_weights"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pretrained RNN
rnn_model = ProteinRNN().to(device)

rnn_model.load_state_dict(torch.load(WEIGHTS / "rnn.pt", map_location=device,weights_only=True))

# Load pretrained classifier
head = FamilyHead().to(device)

head.load_state_dict(torch.load(WEIGHTS / "family_head.pt",map_location=device, weights_only=True))

rnn_model.eval()
head.eval()

ds = ProteinDataset(ROOT / "data/test.csv")

target = FAMILIES.index("HPr")
n_sequences = 256

save_dir = ROOT / "results/sequences"
save_dir.mkdir(parents=True, exist_ok=True)

for lam in (0.0, 0.5, 1.0, 2.0, 5.0):

    seqs = [generate(rnn_model,head,target_family=target,lam=lam,device=device) for _ in range(n_sequences)]
    df = pd.DataFrame({"id": [f"sample_{i}" for i in range(n_sequences)],"sequence": [ds.decode(s) for s in seqs]})
    df.to_csv(save_dir / f"cg_lambda_{lam}.csv", index=False)
    print(f"Generated {n_sequences} sequences for lambda={lam}")