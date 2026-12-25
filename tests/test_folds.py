"""Which rows each fold of a cross-validated search trains and is scored on."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from numpy.testing import assert_array_equal
from sklearn.model_selection import (
    GroupKFold, KFold, LeaveOneGroupOut, PredefinedSplit, ShuffleSplit,
    StratifiedKFold, TimeSeriesSplit,
)
from test_split import Gap

from rehone.search import _folds

N = 40
X = np.arange(N).reshape(-1, 1)
Y = np.arange(N) // 25  # sorted, so that stratified folds differ from plain ones
GROUPS = np.arange(N) % 8


def folds(cv, X=X, y=Y, groups=None, classifier=False):
    return _folds(cv, X, y, groups, classifier)


def assert_same(ours, theirs):
    theirs = list(theirs)
    assert len(ours) == len(theirs)
    for our_sides, their_sides in zip(ours, theirs):
        for our_side, their_side in zip(our_sides, their_sides, strict=True):
            assert_array_equal(our_side, their_side)


@pytest.mark.parametrize("cv, classifier, y, expected", [
    (5, True, Y, StratifiedKFold(5)),
    (np.int64(5), True, Y, StratifiedKFold(5)),
    (None, True, Y, StratifiedKFold(5)),
    (4, True, np.arange(N) // 14, StratifiedKFold(4)),  # three classes
    (3, False, Y, KFold(3)),
    (3, False, None, KFold(3)),
    (3, True, None, KFold(3)),
    (3, True, np.eye(2, dtype=int)[Y], KFold(3)),  # multilabel
    (3, True, scipy.sparse.csr_matrix(np.eye(2, dtype=int)[Y]), KFold(3)),
])
def test_whole_number(cv, classifier, y, expected):
    assert_same(folds(cv, y=y, classifier=classifier), expected.split(X, y))


@pytest.mark.parametrize("cv", [
    TimeSeriesSplit(5), StratifiedKFold(3, shuffle=True, random_state=0),
    ShuffleSplit(n_splits=1, random_state=0), PredefinedSplit(GROUPS),
])
def test_exactly_the_rows_of_a_splitter(cv):
    assert_same(folds(cv), cv.split(X, Y))


def test_rows_sorted_by_time():
    for training, validation in folds(TimeSeriesSplit(5)):
        assert training.max() < validation.min()


@pytest.mark.parametrize("cv, number", [
    (GroupKFold(5), 5), (LeaveOneGroupOut(), 8)])
def test_groups_stay_together(cv, number):
    found = folds(cv, groups=GROUPS)
    assert len(found) == number
    for training, validation in found:
        assert not set(GROUPS[training]) & set(GROUPS[validation])


@pytest.mark.parametrize("cv", [5, None])
def test_groups_with_a_whole_number(cv):
    with pytest.raises(ValueError, match="ignores groups.*GroupKFold"):
        folds(cv, groups=GROUPS)


@pytest.mark.parametrize("cv", [5, GroupKFold(5), Gap()])
def test_groups_of_the_wrong_length(cv):
    with pytest.raises(ValueError, match="groups has 39 labels for 40 rows"):
        folds(cv, groups=np.zeros(39))


def test_group_splitter_without_groups():
    with pytest.raises(ValueError, match="groups"):
        folds(GroupKFold(5))


def test_own_splitter():
    assert_same(folds(Gap()), [(range(20), range(30, 40))])


def test_masks():
    held_out = np.arange(N) % 4 == 0
    assert_same(folds([(~held_out, held_out), (held_out, ~held_out)]),
                [(X[~held_out, 0], X[held_out, 0]),
                 (X[held_out, 0], X[~held_out, 0])])


def test_index_arrays_are_positions():
    frame = pd.DataFrame({"a": range(N)}, index=range(100, 100 + N))
    pairs = [(np.arange(30), np.arange(30, 40)),
             (np.arange(10, 40), np.arange(10))]
    assert_same(folds(pairs, frame), pairs)
    with pytest.raises(IndexError):
        folds([pairs[0], (np.arange(100, 130), np.arange(130, 140))], frame)


@pytest.mark.parametrize("cv, message", [
    (1, "n_splits=1"),
    (0, "n_splits=0"),
    (41, "n_splits=41"),
    (0.2, "0.2"),
    ("five", "five"),
    ([], "gives no split"),
    ([(range(30), range(30, 40)), (range(30), [])],
     "Fold 1 .*no validation rows"),
    ([([], range(30))], "Fold 0 .*no training rows"),
    ([(np.zeros(N, bool), np.ones(N, bool))], "no training rows"),
])
def test_not_usable(cv, message):
    with pytest.raises(ValueError, match=message):
        folds(cv)
