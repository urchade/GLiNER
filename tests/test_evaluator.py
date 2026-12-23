import pytest

from gliner.evaluation import BaseNEREvaluator, BaseRelexEvaluator


def test_ner_missing_prediction_is_not_a_perfect_match():
    entities = [(0, 0, "city")]
    with pytest.raises(ValueError):
        BaseNEREvaluator([entities, entities], [entities]).evaluate()


def test_ner_empty_prediction_still_counts_toward_recall():
    entities = [(0, 0, "city")]
    _, f1 = BaseNEREvaluator([entities, entities], [entities, []]).evaluate()
    assert f1 == pytest.approx(2 / 3)


@pytest.mark.parametrize("n_true, n_pred", [(2, 1), (1, 2)])
def test_relex_rejects_mismatched_sample_counts(n_true, n_pred):
    sample = ([], [])
    with pytest.raises(ValueError):
        BaseRelexEvaluator([sample] * n_true, [sample] * n_pred).transform_data()
