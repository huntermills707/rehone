# A neural net

[skorch](https://skorch.readthedocs.io) gives a PyTorch net the interface of scikit-learn. rehone trains
it epoch by epoch, so that poor configs are stopped early.

```sh
pip install rehone skorch "torch<2.16"
```

```{warning}
skorch 1.4.0 can't load the nets it saves with torch 2.16, and rehone needs that to bring a net back from
Ray's processes. Use an older torch, as above. If you need torch 2.16, set
`torch_load_kwargs={"weights_only": False}` on the net.
```

This one takes two files, in the same folder. The net:

```{literalinclude} ../../examples/my_nets.py
:caption: my_nets.py
```

The script to run:

```{literalinclude} ../../examples/neural_net.py
:caption: neural_net.py
```

## What to notice

- **Many configs are stopped,** most of them after 3 of the 30 epochs. The others train to the end:
  the promising ones, and sometimes one of the first, which had little to be compared with.
- **The net is in a file of its own.** Defined in the script or in a notebook, it couldn't come back from
  Ray's processes. rehone checks that before the first trial.

## With your own data

A net needs more settings than other models, and most are in the script above: its module in a file of its own,
float32 data, `train_split=None`, a lower `grace_period` and an older torch.

- **Convert it:** `X` to a float32 array, not a DataFrame, and `y` to whole numbers from 0 (int64).
- **More than two classes:** change the 2 in `my_nets.py` to their number.
- **Set `grace_period` lower than `max_epochs`.** The default of 10 is also skorch's number of epochs, and then
  nothing is stopped early.
- **On a GPU:** set `device="cuda"` on the net, and pass `resources_per_trial={"gpu": 1}` to the search.

[Neural nets](../api.md#neural-nets) has more on seeds, callbacks and early stopping.
