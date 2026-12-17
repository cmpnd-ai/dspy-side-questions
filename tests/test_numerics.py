import json
import subprocess
import sys

import numpy as np
import pytest

from dspy_side_questions import Combiner


@pytest.mark.parametrize('kind,k', [('noul', 2), ('choice', 2), ('choice', 4), ('score', 4)])
@pytest.mark.parametrize('seed', [0, 17, 42])
def test_weighted_held_out_predictions(kind, k, seed):
    from sklearn.linear_model import Lasso, LogisticRegression

    rng = np.random.default_rng(seed)
    original = rng.dirichlet(np.ones(k), 200)
    if kind == 'noul':
        original = original[:, 1:]
    side = rng.random((200, 3))
    X = Combiner.identity(kind, original.shape[1], 3).features(original, side)
    y = (side[:150, 0] * k).astype(int)
    weights = rng.uniform(.1, 1.9, 150)
    C = .7
    if kind == 'score':
        ref = Lasso(alpha=1 / (C * len(y)), tol=1e-9)
        ref.fit(X[:150], y, sample_weight=weights)
        expected = ref.predict(X[150:]).clip(0, k - 1)
    else:
        ref = LogisticRegression(C=C, solver='liblinear' if kind == 'noul' else 'saga',
                                 l1_ratio=1., class_weight='balanced', random_state=0, tol=1e-8, max_iter=30000)
        ref.fit(X[:150], y, sample_weight=weights)
        expected = ref.predict_proba(X[150:])
        if kind == 'noul':
            expected = expected[:, 1]
    comb = Combiner.fit(kind, original[:150], side[:150], y, C, 'balanced', weights)
    np.testing.assert_allclose(comb.predict(original[150:], side[150:]), expected, atol=2e-4)


def test_score_without_informative_rows_keeps_original():
    comb = Combiner.fit('score', np.empty((0, 4)), np.empty((0, 2)), np.empty(0))
    assert comb == Combiner.identity('score', 4, 2)


def test_candidate_round_trip_without_dspy():
    fields = {
        'flag': dict(kind='noul', original=[[.1], [.9]], scores=[[1, 0], [0, 1]]),
        'topic': dict(kind='choice', labels=['a', 'b', 'c'], original=[[.8, .1, .1], [.1, .1, .8]],
                      scores=[[1, 0, 0], [0, 0, 1]]),
        'rating': dict(kind='score', original=[[1, 0], [0, 1]], scores=[[1, 0], [0, 1]]),
    }
    code = '''
import json, sys
from dspy_side_questions.numerics import fit_candidate
result = fit_candidate(**json.load(sys.stdin))
assert not {'dspy', 'gepa', 'scipy', 'sklearn'} & sys.modules.keys()
print(json.dumps(result, allow_nan=False))
'''
    request = dict(fields=fields, side=[[], []], n_folds=2)
    result = json.loads(subprocess.check_output([sys.executable, '-c', code], input=json.dumps(request), text=True))
    # Each training fold has one class. Its identity prediction differs from the full fit.
    np.testing.assert_allclose(result['flag']['oof'], [.1, .9])
    np.testing.assert_allclose(result['topic']['oof'], fields['topic']['original'])
    assert result['topic']['combiner']['intercept'][1] == -1000
    assert set(result['topic']['reanchor']['weights']) == {'a', 'b', 'c'}
    assert len(result['rating']['reanchor']['cuts']) == 1
    assert Combiner.from_dict(result['rating']['combiner']).n_levels == 2


def test_separable_side_question_converges_at_weakest_grid_penalty():
    from dspy_side_questions.numerics import fit_candidate

    rng = np.random.default_rng(777)
    side = rng.random((10000, 10))
    y = (side[:, 0] >= .5).astype(int)
    original = rng.dirichlet(np.ones(2), len(side))[:, 1:]
    field = dict(kind='noul', original=original.tolist(), scores=np.eye(2)[y].tolist())
    result = fit_candidate(fields={'flag': field}, side=side.tolist(), C=10.)['flag']
    assert result['reanchor'] is None
    assert result['combiner']['n_side'] == 10
    assert np.mean((np.array(result['oof']) >= .5) == y) > .99
