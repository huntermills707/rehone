"""How LightGBM trains in steps. Imports nothing from LightGBM."""

from rehone._steps import Resume

# LightGBM's other names for `n_estimators`, which override it. The first one
# set gives the length.
LENGTH_ALIASES = (
    "num_iterations", "n_iter", "nrounds", "max_iter", "num_tree",
    "num_round", "num_trees", "num_rounds", "num_iteration",
    "num_boost_round",
)
BOOSTING = ("boosting", "boosting_type", "boost")
ROW_FREQUENCY = ("subsample_freq", "bagging_freq")
ROW_FRACTION = (
    "subsample", "bagging_fraction", "sub_row", "bagging",
    "pos_bagging_fraction", "pos_sub_row", "pos_subsample", "pos_bagging",
    "neg_bagging_fraction", "neg_sub_row", "neg_subsample", "neg_bagging",
)
COLUMN_FRACTION = (
    "colsample_bytree", "feature_fraction", "sub_feature",
    "colsample_bynode", "feature_fraction_bynode", "sub_feature_bynode",
)


def is_random_forest(params):
    """True in LightGBM's `rf` mode, which can't continue."""
    return not {"rf", "random_forest"}.isdisjoint(_values(params, BOOSTING))


def draws_at_random(params):
    modes = _values(params, (*BOOSTING, "data_sample_strategy"))
    samples_rows = (any(f > 0 for f in _values(params, ROW_FREQUENCY))
                    and any(f < 1 for f in _values(params, ROW_FRACTION)))
    rounds_at_random = (params.get("use_quantized_grad")
                        and params.get("stochastic_rounding", True))
    return (samples_rows or rounds_at_random
            or any(f < 1 for f in _values(params, COLUMN_FRACTION))
            or any(_values(params, ("extra_trees", "extra_tree")))
            or not {"goss", "dart"}.isdisjoint(modes))


def _values(params, names):
    return [params[name] for name in names if params.get(name) is not None]


class LightGBM(Resume):
    """`Resume` with LightGBM's aliases and its warning about random draws."""

    _early_stopping = (*Resume._early_stopping, "n_iter_no_change")

    def __init__(self):
        super().__init__("n_estimators", "init_model")

    def full_length(self, model):
        own = super().full_length(model)
        return next(map(int, _values(model.get_params(), LENGTH_ALIASES)), own)

    def _set_length(self, model, value):
        params = model.get_params()
        names = [a for a in LENGTH_ALIASES if params.get(a) is not None]
        model.set_params(**dict.fromkeys([self.length, *names], value))

    def _chunk_warning(self, model):
        if not draws_at_random(model.get_params()):
            return None
        return ("LightGBM restarts its random draws at each checkpoint, so "
                "this model differs from one trained without stopping")
