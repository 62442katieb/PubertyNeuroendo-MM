#!/usr/bin/env python3
# coding: utf-8

"""
Written by Katherine L. Bottenhorn, 
Based on code from Tong He & CBIG: 
https://github.com/ThomasYeoLab/CBIG/blob/master/stable_projects/predict_phenotypes/He2022_MM/
"""
#import lrp_captum
import torch
import torch.utils.data
import torch.nn as nn
import torch.nn.init as init
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import numpy as np
import os 
import random
import time
from itertools import product
import pandas as pd
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from pathlib import Path
from typing import Optional
from ig_captum import explain_all_targets

class abcd_dataset(torch.utils.data.Dataset):
    """PyTorch dataset class

    Attributes:
        x (torch.Tensor): input features
        y (torch.Tensor): target values
    """

    def __init__(self, x, y, for_finetune=False):
        x = np.asarray(x)
        y = np.asarray(y)
        self.x = torch.from_numpy(x).float()
        if for_finetune:
            # ensure y has shape (N, 1)
            self.y = torch.from_numpy(y).float().view(-1, 1)
        else:
            self.y = torch.from_numpy(y).float()

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

    def __len__(self):
        return self.x.size(0)

def grouped_train_val_test_split(groups, n_folds=5, val_size=0.2, seed=4):
    """
    Yield (fold, train_idx, val_idx, test_idx) for grouped cross-validation.

    Each row is in the test set exactly once, and no group (e.g., family)
    appears in more than one of train, validation, and test within a fold.
    val_size is the fraction of non-test groups used for validation.
    """
    groups = np.asarray(groups)
    outer = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for fold, (dev, test) in enumerate(outer.split(groups, groups=groups)):
        inner = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        tr_i, val_i = next(inner.split(dev, groups=groups[dev]))
        train, val = dev[tr_i], dev[val_i]

        # leakage check
        g_tr, g_val, g_te = (set(groups[i]) for i in (train, val, test))
        assert not (g_tr & g_val or g_tr & g_te or g_val & g_te), "group leakage"

        yield fold, train, val, test


def torch_nanmean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Compute the mean of x excluding positions where mask is True.
    """
    # count non-masked entries
    valid = ~mask
    count = valid.sum()
    if count == 0:
        return torch.tensor(float('nan'), device=x.device)
    total = x.masked_fill(mask, 0.0).sum()
    return total / count


def msenanloss(input, target, mask: Optional[torch.Tensor] = None):
    """MSE ignoring NaN targets, with NaN-safe gradients."""
    if mask is None:
        mask = torch.isnan(target)
    target = torch.where(mask, input.detach(), target)
    return torch_nanmean((input - target) ** 2, mask)


def mics_z_norm(train_y: np.ndarray,
                valid_y: np.ndarray,
                test_y: np.ndarray=None):
    """
    Z-normalize Y arrays based on training set stats.

    Returns:
        train_y_z, valid_y_z, test_y_z, t_sigma
    """
    # compute mean and std on training set, ignoring NaNs
    t_mu = np.nanmean(train_y, axis=0, keepdims=True)
    y_train = train_y - t_mu
    y_valid = valid_y - t_mu
    y_test = None
    if test_y is not None:
        y_test = test_y - t_mu

    t_sigma = np.nanstd(y_train, axis=0)
    # avoid division by zero
    t_sigma_safe = np.where(t_sigma == 0, 1.0, t_sigma)

    # reshape for broadcasting
    if y_train.ndim == 2:
        sigma_b = t_sigma_safe[np.newaxis, :]
    else:
        sigma_b = t_sigma_safe

    y_train_z = y_train / sigma_b
    y_valid_z = y_valid / sigma_b
    y_test_z = None
    if y_test is not None:
        y_test_z = y_test / sigma_b

    return y_train_z, y_valid_z, y_test_z, t_sigma_safe


def nanpearsonr(x, y):
    """
    Compute Pearson’s r between x and y, ignoring any pair where x or y is NaN.
    Returns a float (or an array of floats if x,y are 2D with shape [N, D]).
    """
    x = np.asarray(x)
    y = np.asarray(y)

    # handle 1-D case
    if x.ndim == 1:
        mask = ~np.isnan(x) & ~np.isnan(y)
        if mask.sum() < 2:
            return np.nan
        return pearsonr(x[mask], y[mask])[0]

    # handle multi-output: compute per-column
    corrs = []
    for i in range(x.shape[1]):
        xi = x[:, i]
        yi = y[:, i]
        mask = ~np.isnan(xi) & ~np.isnan(yi)
        if mask.sum() < 2:
            corrs.append(np.nan)
        else:
            corrs.append(pearsonr(xi[mask], yi[mask])[0])
    return np.array(corrs)

def nancod_znormed(real, pred):
    """R² per target, ignoring NaNs. No re-standardizing of predictions."""
    real, pred = np.asarray(real), np.asarray(pred)
    if real.ndim == 1:
        real, pred = real[:, None], pred[:, None]
    out = []
    for t, p in zip(real.T, pred.T):
        ok = ~np.isnan(t) & ~np.isnan(p)
        t, p = t[ok], p[ok]
        out.append(1 - np.sum((t - p)**2) / np.sum((t - t.mean())**2)
                   if ok.sum() > 1 else np.nan)
    return np.array(out)

def print_result(corr, cod, mae, loss, epoch):
    msg = (
        f"Epoch {epoch:3d} — "
        f"Corr: {corr.mean():.3f}, "
        f"R²: {cod.mean():.3f}, "
        f"MAE: {mae.mean():.3f}, "
        f"Val Loss: {loss:.4f}"
    )
    print(msg)


def mics_log(model_str, out_dir, **records):
    """
    Save training records to disk for later analysis.
    `records` might include arrays like tra_los_record, val_cor_record, etc.
    """
    import os
    import numpy as np

    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    for name, arr in records.items():
        path = os.path.join(log_dir, f"{model_str}_{name}.npy")
        np.save(path, arr)
    print(f"Saved logs to {log_dir}")

def mics_infer_metric(dataloader, net, criterion, device,
                      t_sigma=None, need_value=False, output_size=1):
    '''performance inference with net on data from dataloader and calculate
        metric

    Args:
        dataloader: dataloader to load data for PyTorch framework
        net: PyTorch deep learning network
        criterion: criterion for loss calculation
        device: torch device indicate which GPU is running
        t_sigma (float, optional): std of training y data, only use if sex is
            not the behavioral measuers
        need_value (bool, optional): whether return record of real and
            predicted value
        output_size (int, optional): size of network output

    Returns:
        Tuple: if t_sigma is not None, correlation, R^2, MAE and loss are returned.
            If t_sigma is None, auccuracy and loss are returned. If need_value
            set to True, tuple returned also returns record of real and
            predicted y value alongside the metrics. If need_value is false,
            only metrics are returned.
    '''
    # initialize variable for record
    record_loss = 0.0
    net.eval()
    # prepare placeholder shapes
    sample0, target0 = next(iter(dataloader))
    out_dim = net(sample0.to(device)).shape[-1]
    
    if t_sigma is None:
        record_correct = 0.0  # count of correct prediction
        record_total = 0.0  # count of total prediction
        record_real = np.zeros((0,))
        record_pred = np.zeros((0, out_dim))
    else:
        record_real = np.zeros((0, output_size))  # real value
        record_pred = np.zeros((0, output_size))  # prediction value

    # disable grads
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            outputs = net(x)

            # apply mask if needed
            if t_sigma is None:
                loss = criterion(outputs, y)
            else:
                mask = torch.isnan(y)
                loss = criterion(outputs, y, mask=mask)

            record_loss += loss.item()
            record_real = np.concatenate((record_real, y.cpu().numpy()), axis=0)
            record_pred = np.concatenate((record_pred, outputs.cpu().numpy()), axis=0)

            if t_sigma is None:
                _, predicted = torch.max(outputs, dim=1)
                record_total += y.size(0)
                record_correct += (predicted == y).sum().item()

    avg_loss = record_loss / len(dataloader)

    if t_sigma is None:
        accuracy = record_correct / record_total
        if need_value:
            return accuracy, avg_loss, record_real, record_pred
        return accuracy, avg_loss

    # regression metrics
    corr = nanpearsonr(record_real, record_pred)
    cod  = nancod_znormed(record_real, record_pred)
    mae  = np.nanmean(np.abs(record_real - record_pred), axis=0) * t_sigma

    if need_value:
        return corr, cod, mae, avg_loss, record_real, record_pred
    return corr, cod, mae, avg_loss


class dnn_4l(nn.Module):
    '''4 layer DNN model

    Attributes:
        fc1 (torch.nn.Sequential): First layer of DNN
        fc2 (torch.nn.Sequential): Second layer of DNN
        fc3 (torch.nn.Sequential): Third layer of DNN
        fc4 (torch.nn.Sequential): Fourth layer of DNN
    '''

    def __init__(self, input_size, n_l1, n_l2, n_l3, dropout, output_size=1):
        """initialization of 4 layer DNN

        Args:
            input_size (int): dimension of input data
            n_l1 (int): number of node in first layer
            n_l2 (int): number of node in second layer
            n_l3 (int): number of node in third layer
            dropout (float): rate of dropout
            output_size (int, optional): dimension of output data
        """
        super(dnn_4l, self).__init__()
        # Input validation
        assert isinstance(input_size, int) and input_size > 0, "input_size must be a positive integer"
        assert isinstance(n_l1, int) and n_l1 > 0, "n_l1 must be a positive integer"
        assert isinstance(n_l2, int) and n_l2 > 0, "n_l2 must be a positive integer"
        assert isinstance(n_l3, int) and n_l3 > 0, "n_l3 must be a positive integer"
        assert isinstance(output_size, int) and output_size > 0, "output_size must be a positive integer"
        assert 0 <= dropout < 1, "dropout must be in [0, 1)"
        
        '''
        Discussion: Placing dropout before the linear layer is unusual. Typically, dropout is applied after the activation (e.g., ReLU) or between layers to prevent overfitting on the activations rather than the raw input. Applying dropout to the input might randomly zero out entire input features, which could harm performance, especially if the input is normalized or sparse.
        '''
        # self.fc1 = nn.Sequential(
        #     nn.Dropout(p=dropout),
        #     nn.Linear(input_size, n_l1),
        #     nn.ReLU(),
        #     nn.BatchNorm1d(n_l1),
        # )
        # self.fc2 = nn.Sequential(
        #     nn.Dropout(p=dropout),
        #     nn.Linear(n_l1, n_l2),
        #     nn.ReLU(),
        #     nn.BatchNorm1d(n_l2),
        # )
        # self.fc3 = nn.Sequential(
        #     nn.Dropout(p=dropout),
        #     nn.Linear(n_l2, n_l3),
        #     nn.ReLU(),
        #     nn.BatchNorm1d(n_l3),
        # )
        # self.fc4 = nn.Sequential(
        #     nn.Dropout(p=dropout),
        #     nn.Linear(n_l3, output_size),
        # )
        
        # Modified Version
        self.fc1 = nn.Sequential(
            nn.Linear(input_size, n_l1),
            nn.ReLU(),
            nn.BatchNorm1d(n_l1),
            nn.Dropout(p=dropout),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(n_l1, n_l2),
            nn.ReLU(),
            nn.BatchNorm1d(n_l2),
            nn.Dropout(p=dropout),
        )
        self.fc3 = nn.Sequential(
            nn.Linear(n_l2, n_l3),
            nn.ReLU(),
            nn.BatchNorm1d(n_l3),
            nn.Dropout(p=dropout),
        )
        self.fc4 = nn.Sequential(
            nn.Linear(n_l3, output_size),
        )
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                m.bias.data.zero_()

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.fc4(x)
        return x



def train(
    dset,
    features,
    phenotypes,
    tr, val, test,
    runs: int = 1,
    epochs: int = 128,
    seed: int = 4,
    n_nodes: list = [64, 32, 16],
    out_dir: str = './train_output',
    across_dataset: bool = False,
    exp_dataset: bool = False,
) -> float:
    """
    Main training loop with early stopping. Returns best validation loss.
    """
    args = {
    "batch_size":      64,       # ~80 batches/epoch → good CPU/GIL utilization 
    "num_workers":     4,        # parallel data‐loads (macOS uses 'spawn', so keep modest)
    "lr":              1e-3,     # start with 0.001
    "momentum":        0.9,      # classic momentum for SGD
    "weight_decay":    1e-4,     # L2 regularization to combat overfitting
    "dropout":         0.3,      # fairly strong dropout since small data
    "scheduler_decrease": 40,    # drop LR at epoch 40 and 80 (with epochs=128)
    "gamma":           0.1       # LR → 1e-4 and then 1e-5
    }
    # apply any overrides from grid_search.py
    override = globals().get("ARGS_OVERRIDE", {})
    args.update(override)
    
    # reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = (device.type == "cuda")

    # === data split & z-norm y ===
    N = len(dset)
    X = dset[features].values
    Y = dset[phenotypes].values

    x_tr, y_tr = X[tr], Y[tr]
    x_val, y_val = X[val], Y[val]
    x_te, y_te_raw = X[test], Y[test]

    original_train_idx = np.concatenate([tr, val])
    original_train_final_idx, original_val_idx, original_test_idx = tr, val, test

    # y: training statistics only
    t_mu = np.nanmean(y_tr, axis=0)
    y_tr, y_val, y_te, t_sigma = mics_z_norm(y_tr, y_val, y_te_raw)

    # X: training statistics only
    x_scaler = StandardScaler().fit(x_tr)
    x_tr, x_val, x_te = (x_scaler.transform(a) for a in (x_tr, x_val, x_te))
    assert all(np.isfinite(a).all() for a in (x_tr, x_val, x_te)), "NaN/inf in X"

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / "scalers.npz", x_mean=x_scaler.mean_,
             x_scale=x_scaler.scale_, y_mean=t_mu, y_scale=t_sigma)

    loader_args = dict(batch_size=args["batch_size"],
                       num_workers=args["num_workers"], pin_memory=pin_memory)
    # BatchNorm crashes on a training batch of 1
    trainloader = DataLoader(abcd_dataset(x_tr, y_tr), shuffle=True,
                             drop_last=len(x_tr) % args["batch_size"] == 1,
                             **loader_args)
    validLoader = DataLoader(abcd_dataset(x_val, y_val), shuffle=False, **loader_args)
    testLoader = DataLoader(abcd_dataset(x_te, y_te), shuffle=False, **loader_args)

    # prepare logging arrays…
    n_phe = y_tr.shape[1]
    tra_los_record = np.zeros((runs, epochs))
    val_los_record = np.zeros((runs, epochs))
    tra_cor_record = np.zeros((runs, epochs, n_phe))
    val_cor_record = np.zeros((runs, epochs, n_phe))
    tra_cod_record = np.zeros((runs, epochs, n_phe))
    val_cod_record = np.zeros((runs, epochs, n_phe))
    tra_mae_record = np.zeros((runs, epochs, n_phe))
    val_mae_record = np.zeros((runs, epochs, n_phe))
    tes_res_record = np.zeros((runs, epochs, len(x_te), n_phe))
    val_res_record = np.zeros((runs, epochs, len(x_val),    n_phe))

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model_dir = Path(out_dir) / 'trained_model_abcd'
    model_dir.mkdir(exist_ok=True)

    # early stopping
    patience = 10
    best_run_loss = float('inf')

    for run in range(runs):
        best_val_loss = float('inf')
        epochs_no_improve = 0

        net = dnn_4l(
            input_size=x_tr.shape[1],
            n_l1=n_nodes[0],
            n_l2=n_nodes[1],
            n_l3=n_nodes[2],
            dropout=args["dropout"],
            output_size=n_phe
        ).to(device)

        criterion = msenanloss
        optimizer = optim.SGD(
            net.parameters(),
            lr=args["lr"],
            momentum=args["momentum"],
            weight_decay=args["weight_decay"]
        )
        scheduler = MultiStepLR(
            optimizer,
            milestones=[args["scheduler_decrease"], args["scheduler_decrease"]*2],
            gamma=args["gamma"]
        )

        for epoch in range(epochs):
            net.train()
            train_loss = 0.0
            for xb, yb in trainloader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                out = net(xb)
                loss = criterion(out, yb, mask=torch.isnan(yb))
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            tra_los_record[run, epoch] = train_loss / len(trainloader)

            # training metrics
            corr, cod, mae, _ = mics_infer_metric(
                trainloader, net, criterion, device, t_sigma, output_size=n_phe
            )
            tra_cor_record[run, epoch] = corr
            tra_cod_record[run, epoch] = cod
            tra_mae_record[run, epoch] = mae

            # validation
            corr, cod, mae, val_loss, _, val_pred = mics_infer_metric(
                validLoader, net, criterion, device, t_sigma,
                output_size=n_phe, need_value=True
            )
            val_cor_record[run, epoch] = corr
            val_cod_record[run, epoch] = cod
            val_mae_record[run, epoch] = mae
            val_los_record[run, epoch] = val_loss
            val_res_record[run, epoch] = val_pred.squeeze()
            print_result(corr, cod, mae, val_loss, epoch)

            # early stopping
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                epochs_no_improve = 0
                torch.save(net.state_dict(), model_dir/f'best_run{run}.pt')
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Run {run}: early stopping at epoch {epoch}")
                    break

            # test predictions
            _, _, _, _, _, tes_pred = mics_infer_metric(
                testLoader, net, criterion, device, t_sigma,
                output_size=n_phe, need_value=True
            )
            tes_res_record[run, epoch] = tes_pred.squeeze()

            scheduler.step()
            torch.save(net.state_dict(), model_dir/f'run{run}_epoch{epoch}.pt')

        # load best and explain
        net.load_state_dict(torch.load(model_dir/f'best_run{run}.pt'))
        #explain_all_targets(
        #    net, validLoader, device,
        #    feature_names=features,
        #    out_dir=out_dir,
        #    run=run, steps=50, max_batches=50
        #)
        best_run_loss = min(best_run_loss, best_val_loss)

    # final logging
    model_str = 'dnn'
    if across_dataset: model_str += '_across_dataset'
    if exp_dataset:    model_str += '_exp_dataset'

    # Create participant mapping info for easy reconstruction
    participant_mapping = {
        'test_indices': original_test_idx,          # Maps tes_res_record[run, epoch, i] -> original_test_idx[i]
        'val_indices': original_val_idx,            # Maps val_res_record[run, epoch, i] -> original_val_idx[i]
        'train_final_indices': original_train_final_idx,  # Final training set indices
        'split_info': {
            'total_participants': N,
            'train_size': len(original_train_final_idx),
            'val_size': len(original_val_idx),
            'test_size': len(original_test_idx),
            'random_seed': seed
        }
    }

    mics_log(
        model_str, out_dir,
        tra_los_record=tra_los_record,
        val_los_record=val_los_record,
        tra_cor_record=tra_cor_record,
        val_cor_record=val_cor_record,
        tra_cod_record=tra_cod_record,
        val_cod_record=val_cod_record,
        tra_mae_record=tra_mae_record,
        val_mae_record=val_mae_record,
        tes_res_record=tes_res_record,
        val_res_record=val_res_record,
        t_sigma=t_sigma,
        # Add participant index mappings
        original_test_idx=original_test_idx,
        original_val_idx=original_val_idx,
        original_train_final_idx=original_train_final_idx,
        participant_mapping=participant_mapping
    )

    return best_run_loss

def run_cv(dset, features, phenotypes, out_dir="./cv_output", seed=4):
    global ARGS_OVERRIDE
    assert dset["family_id"].notna().all(), "missing family IDs"
    grid = list(product([[64, 32, 16], [128, 64, 32]], [64, 32],
                        [1e-3, 5e-4], [0.3, 0.5]))
    oof = np.full((len(dset), len(phenotypes)), np.nan)  # original units

    for fold, tr, val, test in grouped_train_val_test_split(dset["family_id"], seed=seed):
        results = []
        for c, (nodes, bs, lr, drop) in enumerate(grid):
            ARGS_OVERRIDE = {"batch_size": bs, "lr": lr, "dropout": drop, "num_workers": 0}
            path = Path(out_dir) / f"fold{fold}" / f"config{c:02d}"
            loss = train(dset, features, phenotypes, tr, val, test,
                         seed=seed, n_nodes=nodes, out_dir=str(path),
                         )
            results.append((loss, c, path))

        _, c, path = min(results)
        logs = path / "logs"
        v = np.load(logs / "dnn_val_los_record.npy")[0]
        ep = np.nanargmin(np.where(v == 0, np.nan, v))
        pred = np.load(logs / "dnn_tes_res_record.npy")[0, ep]
        s = np.load(path / "scalers.npz")
        oof[test] = pred.reshape(len(test), -1) * s["y_scale"] + s["y_mean"]
        print(f"fold {fold}: best config {c + 1}, epoch {ep + 1}")
        np.save(Path(out_dir) / "oof_predictions.npy", oof)
    return oof