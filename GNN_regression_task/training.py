
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def get_loss_function(loss_type: str = 'huber', delta: float = 1.0) -> nn.Module:
    if loss_type == 'mse':
        return nn.MSELoss()
    elif loss_type == 'huber':
        return nn.HuberLoss(delta=delta)
    elif loss_type == 'smooth_l1':
        return nn.SmoothL1Loss()
    else:
        return nn.MSELoss()


def train_epoch(model, dataloader, optimizer, criterion, device) -> float:
    model.train()
    total_loss  = 0.0
    num_batches = 0

    for batch in dataloader:
        try:
            batch  = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)

            if output is None or torch.isnan(output).any() or torch.isinf(output).any():
                print("Warning: Model output is invalid, skipping this batch.")
                continue

            loss = criterion(output.squeeze(), batch.y)
            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                print("Warning: Loss value is invalid, skipping this batch.")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss  += loss.item()
            num_batches += 1

        except Exception as e:
            print(f"Error during training batch: {e}")

    return total_loss / num_batches if num_batches > 0 else 0.0


def evaluate(model, dataloader, criterion, device, scaler_target=None):
    model.eval()
    total_loss  = 0.0
    num_batches = 0

    predictions = []
    targets     = []

    with torch.no_grad():
        for batch in dataloader:
            try:
                batch  = batch.to(device)
                output = model(batch)

                if output is None or torch.isnan(output).any() or torch.isinf(output).any():
                    print("Warning: Model output is invalid during evaluation, skipping this batch.")
                    continue

                loss = criterion(output.squeeze(), batch.y)
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    print("Warning: Loss value is invalid, skipping this batch.")
                    continue

                total_loss  += loss.item()
                num_batches += 1

                try:
                    pred_orig   = scaler_target.inverse_transform(output.cpu().numpy().reshape(-1, 1))
                    target_orig = scaler_target.inverse_transform(
                        batch.y.cpu().numpy().reshape(-1, 1))
                    predictions.extend(pred_orig.flatten())
                    targets.extend(target_orig.flatten())
                except Exception as e:
                    print(f"Inverse transformation error: {e}")

            except Exception as e:
                print(f"Error during evaluating batch: {e}")

    if not predictions or not targets or num_batches == 0:
        return 0.0, 0.0, 0.0, -1.0, 0.0, [], []

    try:
        mse  = mean_squared_error(targets, predictions)
        mae  = mean_absolute_error(targets, predictions)
        r2   = r2_score(targets, predictions)
        rmse = np.sqrt(mse)

        mse  = mse  if not (np.isnan(mse)  or np.isinf(mse))  else 0.0
        mae  = mae  if not (np.isnan(mae)  or np.isinf(mae))  else 0.0
        r2   = r2   if not (np.isnan(r2)   or np.isinf(r2))   else -1.0
        rmse = rmse if not (np.isnan(rmse) or np.isinf(rmse)) else 0.0

        return total_loss / num_batches, mse, mae, r2, rmse, predictions, targets
    except Exception as e:
        print(f"Error computing evaluation metrics: {e}")
        return total_loss / num_batches, 0.0, 0.0, -1.0, 0.0, [], []
