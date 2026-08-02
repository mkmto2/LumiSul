import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Trains the model for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in dataloader:
        try:
            batch = batch.to(device)
            optimizer.zero_grad()

            output = model(batch)   # [B, n_classes]
            if output is None:
                continue
            if torch.isnan(output).any() or torch.isinf(output).any():
                continue

            loss = criterion(output, batch.y.long())

            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss  += loss.item()
            num_batches += 1

        except Exception as e:
            print(f"Error during training batch: {e}")
            continue

    return total_loss / max(num_batches, 1)


def evaluate(model, dataloader, criterion, device):
    """Evaluates the classification model performance.
    Returns a dictionary containing comprehensive metrics.
    """
    model.eval()
    total_loss = 0
    num_batches = 0

    all_preds   = []
    all_targets = []

    with torch.no_grad():
        for batch in dataloader:
            try:
                batch  = batch.to(device)
                output = model(batch)      # [B, n_classes]

                if output is None or torch.isnan(output).any() or torch.isinf(output).any():
                    continue

                loss = criterion(output, batch.y.long())
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    continue

                total_loss  += loss.item()
                num_batches += 1

                pred_classes  = output.argmax(dim=1).cpu().numpy()
                true_classes  = batch.y.long().cpu().numpy()

                all_preds.extend(pred_classes.tolist())
                all_targets.extend(true_classes.tolist())

            except Exception as e:
                print(f"Error during evaluation batch: {e}")
                continue

    if len(all_preds) == 0 or num_batches == 0:
        return {
            'loss':        0.0,
            'accuracy':    0.0,
            'f1_macro':    0.0,
            'f1_weighted': 0.0,
            'predictions': [],
            'targets':     []
        }

    try:
        accuracy    = accuracy_score(all_targets, all_preds)
        f1_macro    = f1_score(all_targets, all_preds, average='macro',    zero_division=0)
        f1_weighted = f1_score(all_targets, all_preds, average='weighted', zero_division=0)

        return {
            'loss':        total_loss / num_batches,
            'accuracy':    accuracy,
            'f1_macro':    f1_macro,
            'f1_weighted': f1_weighted,
            'predictions': all_preds,
            'targets':     all_targets
        }
    except Exception as e:
        print(f"Error computing metric scores: {e}")
        return {
            'loss':        total_loss / max(num_batches, 1),
            'accuracy':    0.0,
            'f1_macro':    0.0,
            'f1_weighted': 0.0,
            'predictions': all_preds,
            'targets':     all_targets
        }