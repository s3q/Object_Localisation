"""Classification metrics from predicted classes: confusion matrix, precision, recall, F1 and their averages.

Written from the definitions with NumPy only. tools/classification_metrics.py, tools/audit_project.py and
tests/test_classification.py compare every value with scikit-learn, so this module is the calculation and scikit-learn the check.

    M[i, j]        images of true class i that were called class j (rows = true, columns = predicted)
    precision(k) = M[k, k] / column sum    of all images called k: the share that really is k
    recall(k)    = M[k, k] / row sum       of all images of class k: the share that was found
    F1(k)        = 2 M[k, k] / (row sum + column sum)      the harmonic mean of precision and recall
    support(k)   = row sum                 the number of images of class k
    macro        = plain mean over the classes
    weighted     = mean over the classes, weighted by support
    accuracy     = sum of the diagonal / all images        (always equal to the weighted recall)

A ratio without a denominator (for example the precision of a class that is never predicted) counts as 0. scikit-learn does the
same with zero_division=0.
"""
import numpy as np

AVERAGES = ['macro', 'weighted']
SCORES = ['precision', 'recall', 'f1']


def confusion(y, pred, n_classes=3):
    """Confusion matrix of counts: rows = true class, columns = predicted class."""
    y, pred = np.asarray(y), np.asarray(pred)
    if y.ndim != 1 or y.shape != pred.shape:
        raise ValueError(f'labels and predictions must be two lists of the same length, got {y.shape} and {pred.shape}')
    if len(y) and (min(y.min(), pred.min()) < 0 or max(y.max(), pred.max()) >= n_classes):
        raise ValueError(f'class numbers must lie between 0 and {n_classes - 1}')
    return np.bincount(y.astype(np.int64) * n_classes + pred.astype(np.int64), minlength=n_classes ** 2).reshape(n_classes, n_classes)


def _ratio(a, b):
    """a / b, and 0 where b is 0."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.zeros(a.shape), where=b > 0)


def normalise(M, by='true'):
    """Shares instead of counts. by='true': every row adds up to 1, the diagonal is the recall.
    by='predicted': every column adds up to 1, the diagonal is the precision."""
    M = np.asarray(M)
    return _ratio(M, M.sum(1, keepdims=True) if by == 'true' else M.sum(0, keepdims=True))


def scores(M):
    """Every metric of the module docstring from one confusion matrix."""
    M = np.asarray(M)
    hit, support, called = np.diag(M), M.sum(1), M.sum(0)
    per = {'precision': _ratio(hit, called), 'recall': _ratio(hit, support), 'f1': _ratio(2 * hit, support + called)}
    weight = _ratio(support, support.sum())
    return {**per, 'support': support, 'accuracy': float(_ratio(hit.sum(), M.sum())), 'wrong': int(M.sum() - hit.sum()),
            'macro': {k: float(v.mean()) for k, v in per.items()},
            'weighted': {k: float((v * weight).sum()) for k, v in per.items()}}
