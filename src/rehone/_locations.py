"""Where trials run and where sessions are stored.

Ray and MLflow are imported only when a search starts.
"""

import os
import sys
from dataclasses import dataclass
from urllib.parse import urlsplit

# Ray otherwise replaces Python's `print` for good, and what holds the original,
# such as a callback of skorch's, can't be pickled any more. Set on import, as
# the user may start Ray before the first search
os.environ.setdefault("RAY_TQDM_PATCH_PRINT", "0")

CONFIG, ENVIRONMENT, CONNECTION, DEFAULT = (
    "config", "environment", "existing connection", "default")

# The address a search connected with, and the cluster it reached: one cluster
# can have several addresses, such as "localhost:6379"
_own_connection = None


class _Config:
    def __repr__(self):  # a search shows its parameters, also in notebooks
        shown = (f"{name}={value and without_credentials(str(value))!r}"
                 for name, value in vars(self).items())
        return f"{type(self).__name__}({', '.join(shown)})"


@dataclass(frozen=True, repr=False)
class MLflowConfig(_Config):
    """Where sessions are recorded. A field left as None uses MLflow's default.

    Parameters
    ----------
    tracking_uri : str, optional
        The MLflow server or database. Leave credentials out: MLflow reads
        ``MLFLOW_TRACKING_USERNAME`` and ``MLFLOW_TRACKING_PASSWORD``, or
        ``~/.mlflow/credentials``. Its errors show the address as given.
    experiment_name : str, optional
        Created if it doesn't exist.
    artifact_location : str, optional
        Where a new experiment stores files. An existing experiment must
        already store them there.
    """

    tracking_uri: str | None = None
    experiment_name: str | None = None
    artifact_location: str | None = None


@dataclass(frozen=True, repr=False)
class RayConfig(_Config):
    """Where trials run. A field left as None uses Ray's default.

    Parameters
    ----------
    address : str, optional
        The Ray cluster, such as ``"host:6379"``. ``"auto"`` means one that
        exists, including one this process is connected to, and is an error if
        there is none. ``ray://`` addresses are not supported.
    storage_path : str, optional
        Where Ray keeps its own files about the trials. Must be reachable from
        every machine in the cluster.
    """

    address: str | None = None
    storage_path: str | None = None


@dataclass(frozen=True)
class Location:
    """A resolved location and where it came from."""

    value: str
    source: str

    def __str__(self):
        return f"{without_credentials(self.value)} ({self.source})"


def without_credentials(address):
    """The address without user name, password and query string."""
    scheme, separator, rest = address.partition("://")
    if not separator:
        return address
    # Up to the last "@", as a password may hold an unescaped "/" or "?"
    user, _, rest = rest.rpartition("@")
    return f"{scheme}://{'***@' if user else ''}{rest.partition('?')[0]}"


def connect(config):
    """Connect to Ray, or use the existing connection. Returns the address."""
    global _own_connection
    if "ray" not in sys.modules:
        # Ray reads this on import. Otherwise, under `uv run`, it restarts every
        # worker in a copy of the project, without the files in .gitignore
        os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    import ray

    wanted = config.address
    in_environment = os.environ.get("RAY_ADDRESS")
    if ray.is_initialized():
        address = ray.get_runtime_context().gcs_address
        # In Ray, "auto" means the cluster that exists
        if wanted not in (None, "auto", address) and (
                _own_connection != (wanted, address)):
            raise ValueError(
                f"RayConfig names the address {wanted!r}, but this process is "
                f"already connected to Ray at {address!r}. Leave the address "
                "out to use that connection, or call ray.shutdown() first")
        return Location(address, CONNECTION)
    # Ray replaces "auto" with the variable too
    from_environment = in_environment and wanted in (None, "auto")
    if (in_environment if from_environment else wanted or "").startswith(
            "ray://"):
        raise ValueError("Ray Client addresses (ray://) are not supported. "
                         "Run the script on the cluster, for example with "
                         "`ray job submit`")
    ray.init(wanted)
    address = ray.get_runtime_context().gcs_address
    _own_connection = (wanted, address)
    return Location(address, ENVIRONMENT if from_environment else
                    CONFIG if wanted else DEFAULT)


def storage_path(config):
    """Where Ray keeps its files. Creates nothing."""
    from ray.tune import RunConfig

    if config.storage_path is not None:
        return Location(_absolute(config.storage_path), CONFIG)
    return Location(RunConfig().storage_path, ENVIRONMENT
                    if "RAY_STORAGE" in os.environ else DEFAULT)


def tracking(config):
    """The MLflow server."""
    import mlflow

    if config.tracking_uri is not None:
        return Location(config.tracking_uri, CONFIG)
    # `mlflow.set_tracking_uri` sets the variable too
    return Location(mlflow.get_tracking_uri(), ENVIRONMENT
                    if os.environ.get("MLFLOW_TRACKING_URI") else DEFAULT)


def find_experiment(config, client):
    """The experiment, or None if it doesn't exist, and its location."""
    import mlflow

    found = None
    name, source = config.experiment_name, CONFIG
    if name is None:
        # `mlflow.set_experiment` sets the ID, so it comes before the name. It
        # means nothing on another server
        chosen = os.environ.get("MLFLOW_EXPERIMENT_ID")
        name = os.environ.get("MLFLOW_EXPERIMENT_NAME")
        source = ENVIRONMENT if chosen or name else DEFAULT
        current = mlflow.get_tracking_uri()
        if chosen and _server(config.tracking_uri or current) == (
                _server(current)):
            found = client.get_experiment(chosen)
            name = found.name
        elif not name:
            name, source = "Default", DEFAULT
    return (found or client.get_experiment_by_name(name),
            Location(name, source))


def experiment(config, client):
    """Find or create the experiment.

    Returns its ID, and the locations of the experiment and its artifacts.
    """
    from mlflow.exceptions import MlflowException

    found, location = find_experiment(config, client)
    name = location.value
    wanted = config.artifact_location
    if wanted is not None:
        wanted = _absolute(wanted)
    if found is None:
        try:
            client.create_experiment(name, artifact_location=wanted)
        except MlflowException:
            # Another search may have created it in the meantime
            if client.get_experiment_by_name(name) is None:
                raise
        found = client.get_experiment_by_name(name)
    if wanted is not None and _plain(wanted) != _plain(found.artifact_location):
        raise ValueError(
            f"The experiment {name!r} stores its artifacts at "
            f"{without_credentials(found.artifact_location)!r}, but "
            f"MLflowConfig names {without_credentials(wanted)!r}. The location "
            "is fixed when an experiment is created: leave it out, or use "
            "another experiment_name")
    return (found.experiment_id, location,
            Location(found.artifact_location,
                     DEFAULT if wanted is None else CONFIG))


def _absolute(path):
    path = os.fspath(path)
    if urlsplit(path).scheme:
        return path
    return os.path.abspath(os.path.expanduser(path))


def _server(address):
    """The address to compare: the login doesn't make it another server."""
    scheme, separator, rest = address.partition("://")
    return _plain(scheme + separator + rest.rpartition("@")[2])


def _plain(location):
    return location.removeprefix("file://").rstrip("/")
