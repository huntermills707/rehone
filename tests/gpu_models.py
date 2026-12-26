"""Models that note on which GPU they trained, and when."""

import json
import os
import time
import uuid
from pathlib import Path

from skorch import NeuralNetClassifier
from xgboost import XGBClassifier


def note(start, trained_on):
    """Takes a second first, so that trials overlap."""
    time.sleep(1)
    folder = Path(os.environ["GPU_NOTES"])
    folder.mkdir(exist_ok=True)
    (folder / uuid.uuid4().hex).write_text(json.dumps({
        "start": start, "end": time.time(), "trained_on": trained_on,
        "visible": os.environ["CUDA_VISIBLE_DEVICES"]}))


def uses():
    """What was noted, in order."""
    notes = [json.loads(p.read_text())
             for p in Path(os.environ["GPU_NOTES"]).iterdir()]
    return sorted(notes, key=lambda note: note["end"])


class GpuNet(NeuralNetClassifier):
    # Its `fit` must stay skorch's own, or it isn't trained epoch by epoch
    def notify(self, name, **kwargs):
        if name == "on_train_begin":
            self.start_ = time.time()
        super().notify(name, **kwargs)
        if name == "on_train_end":
            note(self.start_, next(self.module_.parameters()).device.type)


class GpuBooster(XGBClassifier):
    def fit(self, X, y, xgb_model=None, **params):
        start = time.time()
        super().fit(X, y, xgb_model=xgb_model, **params)
        config = json.loads(self.get_booster().save_config())
        device = config["learner"]["generic_param"]["device"]
        note(start, device.split(":")[0])
        return self
