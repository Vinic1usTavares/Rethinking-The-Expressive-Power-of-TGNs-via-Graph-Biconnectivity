"""Smoke test do ambiente neural: instalação do PyTorch e um treino mínimo."""

import sys

import torch


def main():
    torch.manual_seed(20261125)
    print(f"python {sys.version.split()[0]}")
    print(f"torch {torch.__version__}")
    print(f"cuda {torch.cuda.is_available()}")

    n, d = 256, 8
    x = torch.randn(n, d)
    w = torch.randn(d, 1)
    y = (x @ w + 0.3 * torch.randn(n, 1) > 0).float()

    model = torch.nn.Sequential(
        torch.nn.Linear(d, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    initial = None
    for step in range(201):
        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        if step == 0:
            initial = loss.item()
        if step % 50 == 0:
            print(f"step {step:3d}  loss {loss.item():.4f}")

    with torch.no_grad():
        acc = ((model(x) > 0).float() == y).float().mean().item()
    print(f"loss inicial {initial:.4f}  final {loss.item():.4f}  acc {acc:.3f}")

    if not (loss.item() < initial and acc > 0.9):
        raise SystemExit("treino mínimo não convergiu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
