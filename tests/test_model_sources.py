"""Model sources: one key per model across sources, kinds, and each API's shape."""

import asyncio
import datetime
import json

import aiohttp
import pytest

from core import model_sources as ms
from core.model_sources import SOURCES, SourceError, canonical, kind_from_name

from helpers import check


class FakeSession:
    """Answers ``session.get`` from *answer(url, params, headers)* → JSON, (status, body) or an exception."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def get(self, url, *, headers=None, params=None, allow_redirects=True):
        self.calls.append((url, dict(params or {}), dict(headers or {}), allow_redirects))
        return FakeResponse(self.answer(url, params or {}, headers or {}))


class FakeResponse:
    def __init__(self, result):
        self.result = result
        self.status = result[0] if isinstance(result, tuple) else 200

    async def __aenter__(self):
        if isinstance(self.result, Exception):
            raise self.result
        return self

    async def __aexit__(self, *exc):
        return False

    async def read(self):
        return self.result[1] if isinstance(self.result, tuple) else json.dumps(self.result).encode()


async def fetch(source, answer):
    session = FakeSession(answer)
    return await SOURCES[source].fetch(session), session


@pytest.fixture
def keys(monkeypatch):
    for name in ms.MODEL_WATCH_KEYS:
        monkeypatch.setitem(ms.MODEL_WATCH_KEYS, name, f'secret-{name}')


# --- Identity -----------------------------------------------------------------

@pytest.mark.parametrize('ids', [
    ['anthropic/claude-opus-5.6', 'claude-opus-5-6', 'anthropic/claude-opus-5.6:batch', 'claude-opus-5-6-20261221',
     'vertex/claude-opus-5-6@eu', 'anthropic/claude-opus-5.6-batch'],
    ['openai/gpt-6.2-cyber', 'gpt-6.2-cyber-2026-12-21'],
    ['Qwen/Qwen4-35B-A3B', 'Qwen/Qwen4-35B-A3B-FP8', 'qwen/qwen4-35b-a3b', 'Qwen/Qwen4-35B-A3B-Base'],
    ['zai-org/GLM-5.4', 'z-ai/glm-5.4', 'zai-glm-5-4', 'zai-org/GLM-5.4-BF16', 'zai-org/GLM-5.4-TEE'],
    ['mistralai/mistral-large-4-0', 'mistral/mistral-large-4'],
    ['meta/muse-wonder', 'meta/muse-wonder-1.0'],
    ['meta/muse-video-2', 'meta/muse-video-2.0'],
    ['amazon/nova-2-lite-v1', 'amazon/nova-2-lite'],
    ['google/gemini-nano-banana-3', 'nano-banana-3'],
])
def test_same_model_same_key(ids):
    check('one key', len({canonical(i) for i in ids}) == 1, [(i, canonical(i)) for i in ids])


def test_variations_of_known_models():
    known = {'gpt63', 'deepseekv41flash1214'}
    for i in ('openai/gpt-6.3-fast', 'deepseek/deepseek-v4.1-flash-1214-ultrafast', 'x/GLM-5.3-UNCENSORED-TEE', 'gemma-4-heretic'):
        check(i, ms.is_variation(i, known))
    for i in ('gpt-6.4-fast', 'gpt-6.4', 'gpt-6.3-mini'):
        check(i, not ms.is_variation(i, known))


def test_different_models_keep_different_keys():
    ids = [
        'gpt-6.2', 'gpt-6.2-cyber', 'gpt-6.3', 'claude-opus-5-5', 'claude-opus-5-6', 'claude-sonnet-5-6',
        'deepseek-v4.1-flash', 'deepseek-v4.1-flash-1017', 'deepseek-v4.1-flash-1214', 'grok-4', 'grok-4-fast',
        'gemini-4-argon', 'gemini-4-argon-preview', 'gemini-2.0-flash', 'gemini-2.5-flash', 'gpt-live-1', 'gpt-live-1.1',
        'voxtral-mini-tts-3', 'voxtral-mini-tts-3-1', 'qwen4-35b-a3b', 'qwen4-350b-a3b',
        'gemini-embedding-001', 'gemini-embedding-002', 'text-embedding-004', 'text-embedding-005', 'nova-2-lite-v2',
    ]
    check('all apart', len({canonical(i) for i in ids}) == len(ids), sorted((canonical(i), i) for i in ids))


def test_moving_aliases_are_not_models():
    for alias in ('~google/gemini-helium-latest', 'chat-latest', 'latest', 'openai/gpt-chat-latest'):
        check(alias, canonical(alias) == '', canonical(alias))


@pytest.mark.parametrize('name, kind', [
    ('claude-opus-5-6', 'text'), ('gpt-live-1.2', 'realtime'), ('gpt-realtime-2.1', 'realtime'),
    ('gemini-2.5-flash-native-audio', 'realtime'), ('voxtral-mini-transcribe-realtime-3.1', 'audio'),
    ('qwen-audio-3.1-tts-flash', 'audio'), ('gemini-nano-banana-3', 'image'), ('gpt-image-2', 'image'),
    ('veo-3.1-generate-001', 'video'), ('wan-v2.7-t2v', 'video'), ('text-embedding-3-large', 'embedding'),
    ('omni-moderation', 'other'), ('gemini-decision-2', 'other'), ('deliveroo-1', 'text'),
])
def test_kind_from_name(name, kind):
    check(name, kind_from_name(name) == kind, kind_from_name(name))


# --- HTTP ---------------------------------------------------------------------

@pytest.mark.parametrize('answer, message', [
    ((500, b'oops'), 'HTTP 500'),
    ((302, b''), 'HTTP 302'),
    ((200, b'<html>'), 'resposta inválida'),
    ({'error': 'x'}, 'formato inesperado'),
    (aiohttp.ClientConnectionError('refused'), 'falha de conexão'),
    (asyncio.TimeoutError(), 'tempo esgotado'),
])
async def test_a_source_that_fails_says_why(answer, message):
    with pytest.raises(SourceError, match=message):
        await fetch('openrouter', lambda *a: answer)


async def test_refused_keys_are_reported_without_the_key(keys):
    for source in ('openai', 'anthropic', 'gemini', 'qwen', 'bedrock'):
        with pytest.raises(SourceError) as e:
            await fetch(source, lambda *a: (400, b'bad key'))
        check(source, 'confira a credencial' in str(e.value) and 'secret' not in str(e.value), str(e.value))


async def test_keys_never_go_in_the_url_or_through_a_redirect(keys):
    shapes = {
        'gemini': {'models': []}, 'qwen': {'output': {'total': 0, 'models': []}}, 'bedrock': {'modelSummaries': []},
        'artificial_analysis': {'data': [], 'pagination': {'has_more': False}},
    }
    for source in SOURCES.values():
        if not source.credential or source.key == 'vertex':
            continue
        _, session = await fetch(source.key, lambda *a: shapes.get(source.key, {'data': []}))
        for url, params, headers, redirects in session.calls:
            check(f'{source.key}: header only', 'secret' not in url + str(params) and 'secret' in str(headers), (url, params))
            check(f'{source.key}: no redirects', redirects is False)


# --- Catalogs -----------------------------------------------------------------

def openrouter_row(model_id, **over):
    return {
        'id': model_id, 'canonical_slug': f'{model_id}-20261221', 'name': 'Anthropic: Claude Opus 5.6', 'created': 1797877359,
        'description': 'A  model\nfor work.', 'context_length': 1000000,
        'architecture': {'output_modalities': ['text']}, 'pricing': {'prompt': '0.000004', 'completion': '0.00002'}, **over,
    }


async def test_openrouter():
    rows = [
        openrouter_row('anthropic/claude-opus-5.6'),
        openrouter_row('anthropic/claude-opus-5.6-fast'),
        openrouter_row('x-ai/grok-5'), openrouter_row('x-ai/grok-5-fast'),
        openrouter_row('openrouter/auto', pricing={'prompt': '-1', 'completion': '-1'}),
        openrouter_row('acme/clip', name='Clip', architecture={'output_modalities': ['video']}, pricing={'prompt': '0', 'completion': '0'}),
        openrouter_row('acme/bare', name=None, architecture=None, pricing=None, created=None, canonical_slug=None),
    ]
    entries, session = await fetch('openrouter', lambda *a: {'data': rows})
    by_id = {e.model_id: e for e in entries}
    check('every modality is asked for', session.calls[0][1] == {'output_modalities': 'all'}, session.calls)
    check('routers and speed tiers left out, xAI fast models kept', set(by_id) == {
        'anthropic/claude-opus-5.6', 'x-ai/grok-5', 'x-ai/grok-5-fast', 'acme/clip', 'acme/bare',
    }, set(by_id))
    opus = by_id['anthropic/claude-opus-5.6']
    check('details', (opus.name, opus.lab, opus.kind, opus.context, opus.price_in, opus.price_out, opus.description)
          == ('Claude Opus 5.6', 'anthropic', 'text', 1000000, 4.0, 20.0, 'A model for work.'), opus)
    check('dates', opus.released == datetime.date(2026, 12, 21) and opus.listed.year == 2026, opus)
    check('zero prices mean "priced another way"', by_id['acme/clip'].price_in is None and by_id['acme/clip'].kind == 'video')
    check('missing fields are fine', by_id['acme/bare'].name == '' and by_id['acme/bare'].listed is None)


async def test_vercel_uses_released_and_its_own_types():
    entries, _ = await fetch('vercel', lambda *a: {'data': [
        {'id': 'openai/gpt-live-1.2', 'type': 'realtime', 'name': 'GPT-Live 1.2', 'created': 1755815280, 'released': 1797552000,
         'context_window': 0, 'pricing': {}},
        {'id': 'spacexai/grok-5', 'type': 'language', 'name': 'Grok 5', 'pricing': {'input': '0.000002', 'output': '0.00001'}},
        {'id': 'google/gemini-3-pro-image', 'type': 'language', 'name': 'Gemini 3 Pro Image'},
        {'id': 'vercel/auto', 'type': 'language', 'name': 'Auto'},
    ]})
    live, grok, image = entries
    check('realtime, dated by release', live.kind == 'realtime' and live.released == datetime.date(2026, 12, 18), live)
    check('lab aliases', grok.lab == 'x-ai' and grok.price_out == 10.0, grok)
    check('an image model that also writes', image.kind == 'image', image)


async def test_huggingface_waits_for_the_type_tag_and_needs_every_org():
    def answer(url, params, headers):
        if params['author'] != 'Qwen':
            return []
        return [
            {'id': 'Qwen/Qwen5-9B', 'pipeline_tag': 'image-text-to-text', 'createdAt': '2026-12-03T02:45:46.000Z'},
            {'id': 'Qwen/Qwen5-just-uploaded', 'pipeline_tag': None, 'createdAt': '2026-12-03T02:45:46.000Z'},
            {'id': 'Qwen/Qwen5-classifier', 'pipeline_tag': 'text-classification', 'createdAt': '2026-12-03T02:45:46.000Z'},
        ]

    entries, _ = await fetch('huggingface', answer)
    check('untagged repo left for later, classifier left out', [e.model_id for e in entries] == ['Qwen/Qwen5-9B'], entries)
    check('its fields', entries[0].lab == 'qwen' and entries[0].kind == 'text' and entries[0].listed.day == 3, entries[0])
    # A partial list would make the missing org's models look new next time.
    with pytest.raises(SourceError, match='HTTP 503'):
        await fetch('huggingface', lambda url, params, headers: (503, b'') if params['author'] == 'zai-org' else [])


# --- Labs ---------------------------------------------------------------------

async def test_openai_pages_and_hides_private_models(keys):
    pages = {
        None: {'data': [{'id': 'gpt-6.3-astra', 'owned_by': 'system'}, {'id': 'ft:gpt-6:acme::abc', 'owned_by': 'acme'}],
               'has_more': True, 'last_id': 'x'},
        'x': {'data': [{'id': 'gpt-6.3', 'owned_by': 'openai', 'created': 1797000000}, {'id': 'our-secret-model', 'owned_by': 'org-123'}], 'has_more': False},
    }
    entries, session = await fetch('openai', lambda url, params, headers: pages[params.get('after')])
    check('both pages, no fine-tuned models', [e.model_id for e in entries] == ['gpt-6.3-astra', 'gpt-6.3'], entries)
    check('created tells an old model the key just got access to', entries[1].listed.year == 2026 and entries[1].guessed, entries[1])
    check('two requests', len(session.calls) == 2)
    check('no name in this API', entries[0].name == '')


async def test_lab_lists_with_extra_fields(keys):
    entries, _ = await fetch('mistral', lambda *a: {'data': [
        {'id': 'mistral-5-flash', 'name': 'Mistral 5 Flash', 'max_context_length': 262144, 'released_at': '2026-12-17', 'type': 'base'},
        {'id': 'zai-glm-5-4', 'type': 'base'},
        {'id': 'ft-by-me', 'type': 'fine-tuned'},
    ]})
    flash, glm = entries
    check('own model', flash.lab == 'mistral' and flash.context == 262144 and flash.released.day == 17, flash)
    check("another lab's model it hosts", glm.lab == 'z-ai' and not SOURCES['mistral'].announces(glm), glm)


async def test_a_model_listed_under_its_aliases_is_one_model(keys):
    names = ['mistral-medium-2508', 'mistral-medium', 'mistral-medium-latest']
    entries, _ = await fetch('mistral', lambda *a: {'data': [
        {'id': n, 'aliases': [m for m in names if m != n], 'created': 1} for n in names
    ]})
    check('the dated ID, so the next version is new too', [e.model_id for e in entries] == ['mistral-medium-2508'], entries)
    check('created is the request time here', entries[0].listed is None)
    entries, _ = await fetch('xai', lambda *a: {'data': [
        {'id': 'grok-5-0709', 'aliases': ['grok-5', 'grok-5-latest'], 'created': 1797000000}, {'id': 'grok-6-1217', 'aliases': []},
    ]})
    check('a month-day snapshot goes by the name the catalogs use', sorted(e.model_id for e in entries) == ['grok-5', 'grok-6-1217'], entries)


async def test_anthropic_pages_and_unknown_dates(keys):
    def answer(url, params, headers):
        if 'after_id' in params:
            return {'data': [{'id': 'claude-x', 'display_name': 'Claude X', 'created_at': '1970-01-01T00:00:00Z'}], 'has_more': False}
        return {'data': [{'id': 'claude-opus-5-6', 'display_name': 'Claude Opus 5.6', 'created_at': '2026-12-21T00:00:00Z',
                          'max_input_tokens': 1000000}], 'has_more': True, 'last_id': 'claude-opus-5-6'}

    entries, session = await fetch('anthropic', answer)
    check('details', entries[0].name == 'Claude Opus 5.6' and entries[0].released == datetime.date(2026, 12, 21), entries[0])
    check('an epoch date means unknown', entries[1].released is None, entries[1])
    check('version header sent', 'anthropic-version' in session.calls[0][2])


async def test_ai_studio_pages(keys):
    def answer(url, params, headers):
        if 'pageToken' in params:
            return {'models': [{'name': 'models/gemini-live-1', 'displayName': 'Gemini Live 1'}]}
        return {'models': [{'name': 'models/gemini-helium', 'displayName': 'Gemini Helium', 'inputTokenLimit': 1048576}], 'nextPageToken': 't'}

    entries, _ = await fetch('gemini', answer)
    check('prefix dropped, both pages', [(e.model_id, e.kind) for e in entries] == [('gemini-helium', 'text'), ('gemini-live-1', 'realtime')], entries)


async def test_qwen_pages_until_total(keys):
    rows = [{'model': f'qwen4-{i}', 'name': f'Qwen4 {i}', 'published_time': '2026-12-04 12:00:00',
             'inference_metadata': {'response_modality': ['Text']}, 'model_info': {'context_window': 131072}} for i in range(3)]

    def answer(url, params, headers):
        page = int(params['page_no'])
        return {'output': {'total': 3, 'models': rows[:2] if page == 1 else rows[2:] if page == 2 else []}}

    entries, session = await fetch('qwen', answer)
    check('all pages', len(entries) == 3 and len(session.calls) == 2, session.calls)
    check('fields', entries[0].released == datetime.date(2026, 12, 4) and entries[0].context == 131072, entries[0])
    entries, _ = await fetch('qwen', lambda *a: {'output': {'total': 4, 'models': [
        {'model': 'kling-v4', 'provider': 'kling'}, {'model': 'happywan-2', 'provider': 'happywan'},
        {'model': 'qwen-turbo-ft-202612-acme', 'provider': 'qwen'}, {'model': 'kimi-k4'},
    ]}})
    check('hosted models keep their lab, fine-tuned ones are hidden', [(e.model_id, e.lab) for e in entries]
          == [('kling-v4', 'kling'), ('happywan-2', 'qwen'), ('kimi-k4', 'moonshot')], entries)
    with pytest.raises(SourceError, match='incompleta'):
        await fetch('qwen', lambda url, params, headers: {'output': {'total': 9, 'models': []}})


# --- Clouds and resellers -----------------------------------------------------

async def test_bedrock_ids(keys):
    ids = ['anthropic.claude-opus-5-6', 'anthropic.claude-3-sonnet-20240229-v1:0:28k', 'openai.gpt-oss-120b-1:0',
           'deepseek.v3.2', 'amazon.nova-2-lite-v1:0', 'amazon.titan-embed-text-v2:0', 'anthropic.claude-opus-4-1']
    entries, _ = await fetch('bedrock', lambda *a: {'modelSummaries': [
        {'modelId': i, 'outputModalities': ['TEXT'], 'modelLifecycle': {'startOfLifeTime': '2026-12-21T00:00:00Z'}} for i in ids
    ]})
    check('normalized', [e.model_id for e in entries] == [
        'anthropic/claude-opus-5-6', 'anthropic/claude-3-sonnet-20240229', 'openai/gpt-oss-120b', 'deepseek/deepseek-v3.2',
        'amazon/nova-2-lite', 'amazon/titan-embed-text-v2', 'anthropic/claude-opus-4-1',
    ], [e.model_id for e in entries])
    check('announces only Amazon models', [SOURCES['bedrock'].announces(e) for e in entries] == [False] * 4 + [True] * 2 + [False])


async def test_vertex(monkeypatch):
    monkeypatch.setattr(ms, '_google_token', lambda: 'tok')
    monkeypatch.setattr(ms, 'MODEL_WATCH_VERTEX_PROJECT', 'my-project')
    entries, session = await fetch('vertex', lambda *a: {'publisherModels': [
        {'name': 'publishers/google/models/gemini-helium'}, {'name': 'publishers/anthropic/models/claude-opus-5-6'},
        {'name': 'publishers/google/models/tabnet'}, {'name': 'garbage'},
    ]})
    check('ids', [(e.model_id, e.lab, e.kind) for e in entries] == [
        ('google/gemini-helium', 'google', 'text'), ('anthropic/claude-opus-5-6', 'anthropic', 'text'), ('google/tabnet', 'google', 'other'),
    ], entries)
    headers = session.calls[0][2]
    check('token and quota project', headers == {'Authorization': 'Bearer tok', 'x-goog-user-project': 'my-project'}, headers)


async def test_resellers_never_announce():
    for key in ('requesty', 'kilo', 'poe', 'novita', 'venice', 'chutes', 'nvidia', 'deepinfra'):
        entries, _ = await fetch(key, lambda *a: {'data': [{'id': 'some-host/gpt-9'}, {'object': 'no id'}]})
        check(key, len(entries) == 1 and not SOURCES[key].announces(entries[0]), entries)
        check('the lab is guessed from the name', entries[0].lab == 'openai' and entries[0].guessed, entries)


def aa_row(name, slug, lab='Anthropic', intelligence=62.4, **over):
    """A row in the shape of the free API's documentation (2026-12)."""
    return {
        'id': name, 'name': name, 'slug': slug, 'release_date': '2026-12-21', 'model_creator': {'id': 'x', 'name': lab, 'color': '#000'},
        'evaluations': {
            'artificial_analysis_intelligence_index': intelligence, 'artificial_analysis_coding_index': None,
            'artificial_analysis_legal_index': 36, 'artificial_analysis_economics_index': None,
        },
        'artificial_analysis_intelligence_index_cost': {'total_cost': 3495.62, 'cost_per_task': {'total_cost': 5.01}},
        'pricing': {'price_1m_input_tokens': 4, 'price_1m_output_tokens': 20},
        'performance_v3': {'mean_output_tokens_per_second': 62, 'mean_time_to_first_token_seconds': 3.45}, **over,
    }


async def test_artificial_analysis(keys):
    rows = [
        aa_row('Claude Opus 5.6 (Max, Default Fallback)', 'claude-opus-5-6'),
        aa_row('Claude Opus 5.6 (Medium)', 'claude-opus-5-6-medium', intelligence=58.9),
        aa_row('Kimi K3.2 Flash', 'kimi-k3-2-flash', 'Kimi', None, pricing={}, performance_v3=None,
               artificial_analysis_intelligence_index_cost=None),
        aa_row('Nemotron 3.5 Bolt E4B (Q4_K_M) (64K Context)', 'nemotron', 'NVIDIA', model_creator=None),
    ]

    def answer(url, params, headers):
        page = int(params['page'])
        return {
            'tier': 'free', 'intelligence_index_version': 5.1, 'data': rows[:2] if page == 1 else rows[2:],
            'pagination': {'page': page, 'page_size': 2, 'total_pages': 2, 'has_more': page == 1},
        }

    (opus, kimi, nemotron), session = await fetch('artificial_analysis', answer)
    check('the supported endpoint, every page', [c[0].rpartition('/api/')[2] for c in session.calls] == ['v2/language/models/free'] * 2)
    check('one model, like everywhere else', canonical(opus.model_id) == 'claudeopus56' and opus.lab == 'anthropic', opus)
    check('details', (opus.name, opus.price_in, opus.price_out, opus.released) == ('Claude Opus 5.6', 4, 20, datetime.date(2026, 12, 21)), opus)
    best = opus.scores[0]
    check('scores', (best.effort, best.intelligence, best.cost, best.speed, best.areas, best.version)
          == ('max', 62.4, 5.01, 62, {'legal': 36}, 5.1), best)
    check('each effort', [s.effort for s in opus.scores] == ['max', 'medium'])
    check('not measured yet', (kimi.lab, kimi.price_in, kimi.scores[0].intelligence, kimi.scores[0].cost) == ('moonshot', None, None, None), kimi)
    check('no lab, two notes', (nemotron.lab, nemotron.name) == ('', 'Nemotron 3.5 Bolt E4B'), nemotron)
    check('announces any lab', SOURCES['artificial_analysis'].announces(kimi))
    with pytest.raises(SourceError):
        await fetch('artificial_analysis', lambda *_: {'data': rows})
