"""How skorch nets train in steps. Imports nothing from skorch."""

from sklearn.base import clone

STANDARD = {"skorch.net", "skorch.classifier", "skorch.regressor"}


def is_net(model):
    return hasattr(model, "fit_loop") and "max_epochs" in model.get_params()


def trains_by_epoch(net):
    """False if a subclass has its own way to fit, which chunks would skip."""
    return all(getattr(net, name).__module__ in STANDARD
               for name in ("fit", "partial_fit", "fit_loop"))


def held_back_warning(net):
    """Why ``net`` won't train on all rows it is given, or None."""
    if not _is_a(net.get_params().get("train_split"), "ValidSplit"):
        return None
    return (f"{type(net).__name__} holds back some of its training rows for its "
            "own validation, also in best_estimator_. Set train_split=None to "
            "train on all rows")


def _is_a(value, name):
    """Whether a class, or an object's class, is or inherits from ``name``."""
    kind = value if isinstance(value, type) else type(value)
    return any(c.__name__ == name for c in kind.__mro__)


class Epochs:
    """Trains a net one epoch per step.

    Not through `partial_fit`: that tells the callbacks each time that training
    begins and ends, and some of them then forget what they know.
    """

    def full_length(self, model):
        return model.get_params()["max_epochs"]

    def fit_to(self, model, previous, done, step, X, y):
        net = previous
        if net is None:
            net = clone(model).initialize()
            net.notify("on_train_begin", X=X, y=y)
        # Callbacks may read the net's own length
        net.set_params(max_epochs=self.full_length(model))
        try:
            net.fit_loop(X, y, epochs=step - done)
        except KeyboardInterrupt as error:  # how skorch's callbacks stop a net
            raise RuntimeError(
                f"A callback, or Ctrl-C, stopped {type(net).__name__} before "
                f"epoch {step}. Remove such a callback: pruning and max_iter "
                "control how long a net trains") from error
        # Otherwise a clone would train longer than this net has
        return net.set_params(max_epochs=step)

    def finish(self, model, net, X, y):
        """Called once, at full length. Some callbacks change the net here."""
        trained = net.max_epochs
        net.set_params(max_epochs=self.full_length(model))
        net.notify("on_train_end", X=X, y=y)
        net.set_params(max_epochs=trained)

    def refuse_early_stopping(self, net, reason):
        callbacks = net.get_params().get("callbacks")
        if not isinstance(callbacks, (list, tuple)):  # None or "disable"
            return
        named = [item if isinstance(item, (list, tuple)) else (
                     getattr(item, "__name__", type(item).__name__), item)
                 for item in callbacks]
        names = [name for name, _ in named]
        for i, (name, callback) in enumerate(named):
            if names.count(name) > 1:  # skorch numbers these
                name = f"{name}_{names[:i + 1].count(name)}"
            # None there turns it off
            callback = getattr(net, f"callbacks__{name}", callback)
            if _is_a(callback, "EarlyStopping"):
                raise ValueError(
                    f"{type(net).__name__} has the callback EarlyStopping. Take "
                    f"it out, or turn it off with callbacks__{name}=None: "
                    f"{reason}")
