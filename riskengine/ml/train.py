import copy
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from riskengine.garch import conditional_variance, fit_garch
from riskengine.ml.features import SCALE, Standardizer, build_features, make_windows
from riskengine.ml.models import MODELS, bounded_log_variance, gaussian_nll

CONFIDENCE_LEVELS = (0.95, 0.975, 0.99)


@dataclass
class WalkForwardConfig:
    sequence_length: int = 60
    first_test_date: str = "2018-01-01"
    retrain_every: int = 252
    seeds: tuple = (0, 1, 2)
    max_epochs: int = 60
    patience: int = 8
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    direction_weight: float = 0.2
    validation_fraction: float = 0.2
    anchor: str = "none"
    log_variance_bound: float = 5.0
    model_kwargs: dict = field(default_factory=dict)


@dataclass
class Block:
    start: int
    end: int
    train_end: int


def plan_blocks(dates, sample_end_positions, config):
    test_start = int(np.searchsorted(dates[sample_end_positions], pd.Timestamp(config.first_test_date)))
    blocks = []
    for start in range(test_start, len(sample_end_positions), config.retrain_every):
        end = min(start + config.retrain_every, len(sample_end_positions))
        blocks.append(Block(start=start, end=end, train_end=start))
    return blocks


def _train_one(model_name, n_features, x_train, y_train, up_train, base_train, x_val, y_val, up_val, base_val, config, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MODELS[model_name](n_features, **config.model_kwargs)
    bound = config.log_variance_bound
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    bce = torch.nn.BCEWithLogitsLoss()
    tensors = [torch.from_numpy(a) for a in (x_train, y_train, up_train, base_train)]
    val = [torch.from_numpy(a) for a in (x_val, y_val, up_val, base_val)]
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state, best_epoch, stale = np.inf, None, 0, 0
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        order = torch.randperm(len(y_train), generator=generator)
        for i in range(0, len(order), config.batch_size):
            batch = order[i : i + config.batch_size]
            raw, logit = model(tensors[0][batch])
            log_var = bounded_log_variance(raw, tensors[3][batch], bound)
            loss = gaussian_nll(log_var, tensors[1][batch]) + config.direction_weight * bce(logit, tensors[2][batch])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            raw, _ = model(val[0])
            log_var = bounded_log_variance(raw, val[3], bound)
            val_loss = float(gaussian_nll(log_var, val[1]))
        if val_loss < best_loss - 1e-5:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "val_nll": best_loss}


def _predict(model, x, base, bound):
    with torch.no_grad():
        raw, logit = model(torch.from_numpy(x))
        log_var = bounded_log_variance(raw, torch.from_numpy(base), bound)
    return np.exp(log_var.numpy()), torch.sigmoid(logit).numpy()


def walk_forward_nn(prices, weights, model_name, config=None, verbose=True):
    config = config or WalkForwardConfig()
    features, target = build_features(prices, weights)
    values = features.to_numpy(dtype=np.float64)
    dates = features.index
    _, ends = make_windows(values, config.sequence_length)
    has_target = target.iloc[ends].notna().to_numpy()
    ends = ends[has_target]
    y_all = target.iloc[ends].to_numpy(dtype=np.float32)
    anchor_all = (2 * features["log_ewma_vol"].iloc[ends]).to_numpy(dtype=np.float32)
    up_all = (y_all > 0).astype(np.float32)
    blocks = plan_blocks(dates, ends, config)

    rows, residuals, log, final_model, final_scaler = [], {}, [], None, None
    for block in blocks:
        started = time.time()
        scaler = Standardizer().fit(values[: ends[block.train_end - 1] + 1])
        windows, _ = make_windows(scaler.transform(values), config.sequence_length)
        windows = windows[has_target]
        n_train = block.train_end
        n_val = max(int(n_train * config.validation_fraction), 50)
        split = n_train - n_val
        tr, va, te = slice(0, split), slice(split, n_train), slice(block.start, block.end)
        if config.anchor == "ewma":
            base = anchor_all
        else:
            base = np.full(len(y_all), np.log(np.mean(y_all[:split] ** 2)), dtype=np.float32)
        variances, probs, train_variances = [], [], []
        for seed in config.seeds:
            model, info = _train_one(
                model_name, values.shape[1],
                windows[tr], y_all[tr], up_all[tr], base[tr], windows[va], y_all[va], up_all[va], base[va],
                config, seed,
            )
            v, p = _predict(model, windows[te], base[te], config.log_variance_bound)
            variances.append(v)
            probs.append(p)
            train_variances.append(_predict(model, windows[:n_train], base[:n_train], config.log_variance_bound)[0])
            log.append({"model": model_name, "anchor": config.anchor, "block_start": dates[ends[block.start]].date(), "seed": seed,
                        "train_samples": split, "val_samples": n_val, **info})
        variance = np.mean(variances, axis=0)
        prob = np.mean(probs, axis=0)
        target_dates = dates[ends[te] + 1]
        rows.append(pd.DataFrame({"date": target_dates, "sigma": np.sqrt(variance) / SCALE, "prob_up": prob}))
        residuals[target_dates[0]] = y_all[:n_train] / np.sqrt(np.mean(train_variances, axis=0))
        final_model, final_scaler = model, scaler
        if verbose:
            print(f"{model_name} block from {target_dates[0].date()}: {len(target_dates)} days, {time.time() - started:.0f}s", flush=True)
    forecasts = pd.concat(rows).set_index("date")
    return forecasts, residuals, pd.DataFrame(log), (final_model, final_scaler, list(features.columns))


def baseline_forecasts(prices, weights, block_starts, window=250):
    from riskengine.portfolio import portfolio_returns, simple_returns
    from riskengine.var import ewma_volatility

    r = portfolio_returns(simple_returns(prices), weights)
    ewma = ewma_volatility(r)
    rolling = r.rolling(window).std().shift(1)
    garch_sigma = pd.Series(np.nan, index=r.index)
    residuals = {"ewma": {}, "rolling_normal": {}, "garch": {}}
    starts = list(block_starts) + [r.index[-1] + pd.Timedelta(days=1)]
    for start, stop in zip(starts[:-1], starts[1:]):
        past = r[r.index < start]
        fit = fit_garch(past.to_numpy())
        e = (r - fit.mu).to_numpy()
        v = conditional_variance(e, fit.omega, fit.alpha, fit.beta, initial_variance=float(np.mean(e[: len(past)] ** 2)))
        sigma = np.sqrt(pd.Series(fit.omega + fit.alpha * e**2 + fit.beta * v, index=r.index).shift(1))
        mask = (r.index >= start) & (r.index < stop)
        garch_sigma[mask] = sigma[mask]
        residuals["garch"][start] = (past / sigma[past.index]).dropna().to_numpy()
        residuals["ewma"][start] = (past / ewma[past.index]).dropna().to_numpy()
        residuals["rolling_normal"][start] = (past / rolling[past.index]).dropna().to_numpy()
    sigmas = pd.DataFrame({"ewma": ewma, "garch": garch_sigma, "rolling_normal": rolling})
    return sigmas, residuals, r
