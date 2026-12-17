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
