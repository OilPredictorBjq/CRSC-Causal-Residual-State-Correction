"""Preprocessing and network definitions used by the final forecasting runs."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

STEP = pd.Timedelta(minutes=10)
FEATURES = ["ON_STREAM_HRS", "AVG_DP_TUBING", "AVG_WHP_P", "DP_CHOKE_SIZE",
            "AVG_CHOKE_SIZE_P", "AVG_DOWNHOLE_PRESSURE", "AVG_DOWNHOLE_TEMPERATURE"]
TARGET = "BORE_OIL_VOL"

def day(value):
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError("require a finite, timezone-naive daily timestamp")
    return result


def integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def load_calendar(path, well):
    raw = pd.read_excel(path, sheet_name="Daily Production Data",
                        usecols=["DATEPRD", "NPD_WELL_BORE_NAME", *FEATURES, TARGET])
    raw = raw.loc[raw.NPD_WELL_BORE_NAME.eq(well)].copy()
    if raw.empty:
        raise ValueError(f"well not found: {well}")
    dates = pd.to_datetime(raw.pop("DATEPRD"), errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("invalid or duplicate well dates")
    raw.index = pd.DatetimeIndex(dates, name="date")
    raw = raw.sort_index()[[*FEATURES, TARGET]].apply(pd.to_numeric, errors="raise")
    if np.isinf(raw.to_numpy(float)).any():
        raise ValueError("infinite measurement")
    # Missing dates/targets remain missing. They are never fabricated as labels.
    return raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="D", name="date"))


def validate_calendar(frame):
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.empty:
        raise ValueError("nonempty daily calendar required")
    for date in (frame.index[0], frame.index[-1]):
        day(date)
    if not frame.index.equals(pd.date_range(frame.index[0], frame.index[-1], freq="D", name=frame.index.name)):
        raise ValueError("calendar must be unique, ordered and daily; explicitly reindex gaps")


@dataclass
class Preprocessor:
    fit_end: str
    features: list[str]
    medians: dict[str, float]
    minimum: dict[str, float]
    span: dict[str, float]

    @classmethod
    def fit(cls, frame, fit_end, features=None):
        validate_calendar(frame)
        fit_end = day(fit_end)
        features = list(FEATURES if features is None else features)
        if not features or len(set(features)) != len(features) or TARGET in features:
            raise ValueError("distinct external features required")
        columns = [*features, TARGET]
        prefix = frame.loc[:fit_end, columns].copy()
        if prefix.empty or len(prefix[TARGET].dropna()) < 2 or prefix[TARGET].nunique() < 2:
            raise ValueError("insufficient nonconstant training target")
        medians = prefix.median()
        if not np.isfinite(medians.to_numpy(float)).all():
            raise ValueError("feature has no finite training observations; explicit eligibility rule required")
        filled = prefix.ffill().fillna(medians)
        # Target scale is determined by genuine labels, not imputed labels.
        minimum = filled.min()
        maximum = filled.max()
        minimum[TARGET], maximum[TARGET] = prefix[TARGET].min(), prefix[TARGET].max()
        span = (maximum-minimum).where(maximum > minimum, 1.)
        return cls(fit_end.isoformat(), features, medians.to_dict(), minimum.to_dict(), span.to_dict())

    def transform_inputs(self, frame, through):
        validate_calendar(frame)
        through = day(through)
        columns = [*self.features, TARGET]
        prefix = frame.loc[:through, columns]
        if prefix.empty or prefix.index[-1] != through:
            raise ValueError("input availability cutoff outside calendar")
        filled = prefix.ffill().fillna(pd.Series(self.medians))
        scaled = (filled-pd.Series(self.minimum))/pd.Series(self.span)
        # Preserve an explicit unknown state; it is not a closed well.
        hours = frame.loc[:through, "ON_STREAM_HRS"]
        scaled["IS_ON"] = np.where(hours.isna(), .5, (hours > 0).astype(float))
        if not np.isfinite(scaled.to_numpy(float)).all():
            raise ValueError("nonfinite model input")
        return scaled

    def scale_target(self, values):
        return (np.asarray(values, float)-self.minimum[TARGET])/self.span[TARGET]

    def inverse_target(self, values):
        return np.asarray(values, float)*self.span[TARGET]+self.minimum[TARGET]


def samples(frame, prep, targets, horizon, window=30, training=False):
    horizon, window = integer(horizon, "horizon"), integer(window, "window")
    targets = pd.DatetimeIndex([day(t) for t in targets])
    if targets.empty or targets.has_duplicates or not targets.is_monotonic_increasing:
        raise ValueError("nonempty unique ordered targets required")
    if training and targets[-1] > day(prep.fit_end):
        raise ValueError("training labels after fit cutoff")
    origins = targets-pd.Timedelta(days=horizon)
    inputs = prep.transform_inputs(frame, origins[-1])
    arrays, previous, on, observed = [], [], [], []
    for origin in origins:
        start = origin-pd.Timedelta(days=window-1)
        block = inputs.loc[start:origin]
        if len(block) != window:
            raise ValueError("incomplete input window")
        # Delta/persistence use an actual historically available oil observation.
        last = frame.loc[:origin, TARGET].dropna()
        if last.empty:
            raise ValueError("no historical production for delta/persistence")
        arrays.append(block.to_numpy(np.float32))
        previous.append(float(prep.scale_target(last.iloc[-1])))
        observed.append(last.index[-1].isoformat())
        hours = frame.loc[origin, "ON_STREAM_HRS"]
        on.append(None if pd.isna(hours) else bool(hours > 0))
    actual = frame.reindex(targets)[TARGET].to_numpy(float)
    if training and not np.isfinite(actual).all():
        raise ValueError("training targets must be genuine finite observations")
    return {"x": np.asarray(arrays, np.float32), "previous": np.asarray(previous, float),
            "actual": actual, "target": targets, "issue": origins, "on": on,
            "previous_observed_at": observed}


def fill_inputs(group, features, fit_end):
    clock = pd.DatetimeIndex(group.TimeStamp)
    if clock.has_duplicates or not clock.is_monotonic_increasing:
        raise ValueError("Unique ordered input calendar required")
    observed = group.loc[:, features].astype(float).copy()
    if np.isinf(observed.to_numpy()).any():
        raise ValueError("Infinite input observation")
    mask = np.asarray(clock <= fit_end)
    medians = observed.loc[mask].median()
    if not mask.any() or not np.isfinite(medians.to_numpy()).all():
        raise ValueError("Each input needs a genuine legal-training-prefix observation")
    values = observed.ffill().fillna(medians).to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite filled input")
    return values, dict(feature_medians=medians.to_dict(), median_fit_end=str(fit_end),
                        missing_input_rows=int(observed.isna().any(axis=1).sum()),
                        missing_input_cells=int(observed.isna().sum().sum()), targets_imputed=False)

def prepare(frame, task, reg, stage, fill=True, build_windows=True):
    if stage not in ("february", "march"):
        raise ValueError("Unknown stage")
    h, window = int(task["horizon"]), int(reg["window_steps"])
    beginning = pd.Timestamp("2016-02-01T00:00Z" if stage == "february" else "2016-03-01T00:00Z")
    end = pd.Timestamp("2016-03-01T00:00Z" if stage == "february" else "2016-04-01T00:00Z")
    score_start = beginning if stage == "february" else pd.Timestamp(reg["march_scoring_start"])
    fit_end = beginning - h*STEP
    group = frame.loc[frame.Turbine.eq(task["turbine"]) & (frame.TimeStamp < end)].sort_values("TimeStamp").reset_index(drop=True)
    clock = pd.DatetimeIndex(group.TimeStamp)
    if not clock.equals(pd.date_range(pd.Timestamp("2016-01-01", tz="UTC"), end, freq=STEP, inclusive="left", tz="UTC")):
        raise ValueError("Preserve the full 10-minute calendar")
    physical = group.wtc_ActPower_mean.clip(0, reg["rated_power_kw"]).to_numpy(float)
    raw = group.wtc_ActPower_mean.to_numpy(float)
    group = group.copy()
    group["active_power_physical_view"] = physical
    if fill:
        values, meta = fill_inputs(group, reg["features"], fit_end)
    else:
        values = group[reg["features"]].to_numpy(float)
        meta = dict(targets_imputed=False)
    complete = np.isfinite(values).all(axis=1)
    bad = np.r_[0, np.cumsum(~complete)]
    candidates = np.arange(window+h-1, len(group))
    origins = candidates-h
    good = (bad[origins+1]-bad[origins-window+1] == 0) & np.isfinite(physical[candidates])
    eligible = candidates[good]
    train_ids = eligible[clock[eligible] <= fit_end]
    score_ids = eligible[(clock[eligible] >= score_start) & (clock[eligible] < end)]
    scaler = MinMaxScaler().fit(values[np.asarray(clock <= fit_end)])
    transformed = scaler.transform(values)
    scale = float(np.std(physical[train_ids], ddof=1))
    if not len(train_ids) or not len(score_ids) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid observed-label train/score population or training scale")
    power = reg["features"].index("active_power_physical_view")
    def pack(indices):
        item = dict(y=(physical[indices]/reg["rated_power_kw"]).astype("float32"),
                    actual=physical[indices], raw=raw[indices],
                    previous=values[indices-h, power], indices=indices,
                    target_times=clock[indices], issue_times=clock[indices-h])
        if build_windows:
            item["x"] = np.stack([transformed[i-h-window+1:i-h+1] for i in indices]).astype("float32")
        return item
    train, score = pack(train_ids), pack(score_ids)
    if train["target_times"][-1] > score["issue_times"][0]:
        raise ValueError("Training label unavailable at first issue")
    if not ((score["target_times"]-score["issue_times"]) == h*STEP).all():
        raise ValueError("Issue/target misalignment")
    return dict(train=train, score=score, scale=scale,
                preprocessor=dict(**meta, fit_end=str(fit_end), training_n=len(train_ids),
                                  score_n=len(score_ids), target_sd_ddof1=scale,
                                  feature_min=scaler.data_min_.tolist(), feature_max=scaler.data_max_.tolist(),
                                  feature_scale=scaler.scale_.tolist(), feature_offset=scaler.min_.tolist(),
                                  input_policy="causal_ffill_training_prefix_median" if fill else "original_complete_windows"))


def build_neural(model_name, shape, config, tf):
    layers = tf.keras.layers
    inputs = layers.Input(shape=shape)
    if model_name == "transformer":
        width = config["d_model"]
        z = layers.Dense(width)(inputs)
        z = z+layers.Embedding(shape[0], width)(tf.range(shape[0]))
        for _ in range(config["layers"]):
            attention = layers.MultiHeadAttention(num_heads=config["heads"], key_dim=width//config["heads"], dropout=config["dropout"])(z, z)
            z = layers.LayerNormalization()(layers.Add()([z, attention]))
            f = layers.Dense(config["ff_dim"], activation="relu")(z)
            f = layers.Dropout(config["dropout"])(f)
            z = layers.LayerNormalization()(layers.Add()([z, layers.Dense(width)(f)]))
        z = layers.Dense(width, activation="relu")(z[:, -1, :])
    else:
        z = inputs
        for index in range(config["layers"]):
            z = layers.LSTM(config["units"], return_sequences=index < config["layers"]-1)(z)
            z = layers.Dropout(config["dropout"])(z)
        z = layers.Dense(config["dense"], activation="relu")(z)
    z = layers.Dropout(config["dropout"])(z)
    model = tf.keras.Model(inputs, layers.Dense(1)(z))
    optimizer = tf.keras.optimizers.Adam(config["lr"], **({"clipnorm": 1.} if model_name == "lstm" else {}))
    model.compile(optimizer=optimizer, loss="mse", jit_compile=False)
    return model

def build_transformer(input_shape: tuple[int, int], config: dict, tf):
    d_model = int(config["d_model"])
    heads = int(config["heads"])
    if d_model % heads != 0:
        raise ValueError(f"d_model must be divisible by heads: {d_model}/{heads}")
    layers = tf.keras.layers
    inputs = layers.Input(shape=input_shape)
    z = layers.Dense(d_model)(inputs)
    positions = tf.range(start=0, limit=input_shape[0], delta=1)
    z = z + layers.Embedding(input_dim=input_shape[0], output_dim=d_model)(positions)
    for _ in range(int(config["layers"])):
        attention = layers.MultiHeadAttention(
            num_heads=heads,
            key_dim=d_model // heads,
            dropout=float(config["dropout"]),
        )(z, z)
        z = layers.LayerNormalization()(layers.Add()([z, attention]))
        feed_forward = layers.Dense(int(config["ff_dim"]), activation="relu")(z)
        feed_forward = layers.Dropout(float(config["dropout"]))(feed_forward)
        feed_forward = layers.Dense(d_model)(feed_forward)
        z = layers.LayerNormalization()(layers.Add()([z, feed_forward]))
    z = layers.Dense(d_model, activation="relu")(z[:, -1, :])
    z = layers.Dropout(float(config["dropout"]))(z)
    model = tf.keras.Model(inputs, layers.Dense(1)(z))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(float(config["lr"])),
        loss="mse",
        jit_compile=False,
    )
    return model


