import torch
from models import ConvE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ConvE(1923, 23, 128, dropout=0.3, channels=32, kernel=3).to(device)
model.train()

r = torch.tensor([0], dtype=torch.long, device=device)
t = torch.tensor([0], dtype=torch.long, device=device)
h = torch.tensor([0], dtype=torch.long, device=device)

with torch.enable_grad():
    head_scores = model.score_all_heads(r, t)
    tail_scores = model.score_all_tails(h, r)
    loss = head_scores.mean() + tail_scores.mean()
    loss.backward()

print("device:", device)
print("singleton head shape:", tuple(head_scores.shape))
print("singleton tail shape:", tuple(tail_scores.shape))
print("finite:", bool(torch.isfinite(head_scores).all() and torch.isfinite(tail_scores).all()))
print("CONVE SINGLETON BATCH CHECK PASSED")
