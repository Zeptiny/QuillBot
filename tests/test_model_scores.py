"""Artificial Analysis scores: who a model is compared with, and a chart for whatever is known."""

import io

import pytest
from PIL import Image

from core import model_scores as ms
from core.model_sources import AREAS, Score

from helpers import check


def score(name, intelligence=60.0, effort='', **over):
    return Score(**{
        'id': name + effort, 'name': name, 'effort': effort, 'url': '', 'intelligence': intelligence, 'cost': 1.6,
        'speed': 118.0, 'areas': {a: 40.0 for a in AREAS}, 'version': 5.1, **over,
    })


SCORES = {
    'anthropic/opus': [score('Opus', 58.0, 'low'), score('Opus', 65.0, 'max'), score('Opus', None, 'high')],
    'anthropic/fable': [score('Fable', 62.0)],
    'anthropic/haiku': [score('Haiku', 40.0)],
    'openai/gpt': [score('GPT', 61.0)],
    'openai/new': [score('New', None)],
    'acme/tiny': [score('Tiny', 70.0)],
    'acme/other': [score('Other', 10.0)],
}


def test_ranking_and_rivals():
    check('the best effort counts', ms.best(SCORES['anthropic/opus']).effort == 'max')
    check('nothing measured', ms.best(SCORES['openai/new']) is None)
    check('place among the measured models', ms.rank(SCORES, 'anthropic/opus') == (2, 6), ms.rank(SCORES, 'anthropic/opus'))
    names = [s.name for s in ms.rivals(SCORES, ['anthropic/opus'])]
    check("the best of each major lab, the model's own included", names == ['Fable', 'GPT'], names)
    names = [s.name for s in ms.rivals(SCORES, ['acme/other'])]
    check('a small lab only for its own models', names == ['Tiny', 'Opus', 'GPT'], names)


@pytest.mark.parametrize('new, others', [
    ([score('Opus')], [score('GPT', 61.0), score('Grok', 30.0, cost=None, speed=None, areas={})]),
    ([score(f'M{i}') for i in range(3)], [score('GPT')]),
    ([score('A name far too long for its column ' * 3, 55.0, 'non-reasoning')] + [score(f'M{i}') for i in range(7)], []),
    ([score('Only the index', cost=None, speed=None, areas={})], []),
    ([score('Zero', 0.0, cost=0.001, areas={'legal': 0.0})], []),
])
def test_a_chart_for_whatever_is_known(new, others, monkeypatch):
    for fonts in (ms._FONTS, ()):  # and without a font that has accents
        monkeypatch.setattr(ms, '_FONTS', fonts)
        ms._font.cache_clear()
        image = Image.open(io.BytesIO(ms.render_chart(new, others)))
        check('a sharp PNG', image.format == 'PNG' and image.width == 1440 and 200 < image.height < 2000, image.size)
    ms._font.cache_clear()


def test_money():
    check('cents that matter', [ms.money(v) for v in (12.4, 0.35, 0.004)] == ['12,40', '0,35', '0,004'])
