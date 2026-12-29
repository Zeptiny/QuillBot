"""Where the bot learns which AI models exist: one adapter per model-list API.

Each :class:`Source` reads a provider's own list endpoint and returns
:class:`Entry` rows in one shape. ``cogs/model_watch.py`` compares them with
what it saw before and posts the new ones.

- ``labs`` says whose models a source may announce. A lab's own API announces
  that lab's models, a catalog (OpenRouter, Vercel) announces any lab's, and a
  reseller announces none: it hosts old models all the time, so it only adds to
  the "available on" line of a model some other source announced. A model that
  only such sources list is unconfirmed, which servers can opt in to hear about.
- Artificial Analysis is a catalog that sells nothing: it announces any lab's
  models and brings their benchmark scores (:class:`Score`).
- :func:`canonical` gives the same model the same name everywhere
  (``anthropic/claude-opus-5.6:batch`` and ``claude-opus-5-6``). Two labs can
  use one name (OpenAI and AssemblyAI both have a ``tts-1``), so what
  identifies a model is its lab and that name together.

A fetch either returns the whole list or raises :class:`SourceError`: a partial
list would make the missing models look new on the next scan.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from config import (
    MODEL_WATCH_BEDROCK_REGION,
    MODEL_WATCH_KEYS,
    MODEL_WATCH_QWEN_URL,
    MODEL_WATCH_VERTEX_PROJECT,
)

UTC = datetime.timezone.utc
_MAX_PAGES = 50
_MAX_DESCRIPTION = 220
_MAX_INT = 2 ** 53  # far above any context size, and what SQLite can store


class SourceError(Exception):
    """A source could not be read. The message is shown to admins: never put a credential in it."""


def _clean(text: str) -> str:
    """One line without lone surrogates (half an emoji), which neither SQLite nor Discord takes."""
    return ' '.join(text.encode('utf-8', 'ignore').decode().split())


# Artificial Analysis' index for each area, by its field in the API without the "artificial_analysis_" and "_index".
AREAS: dict[str, str] = {
    'finance_and_accounting': 'Finanças e contabilidade', 'strategy_and_ops': 'Estratégia e operações',
    'legal': 'Jurídico', 'healthcare_and_medical': 'Saúde e medicina',
    'engineering': 'Engenharia', 'economics': 'Economia',
}


@dataclass(frozen=True)
class Score:
    """How one configuration of a model (its reasoning effort) did on Artificial Analysis; None = not measured."""

    id: str
    name: str  # the model's, without the configuration
    effort: str  # 'max', 'non-reasoning'… or '' when it has only one
    url: str
    intelligence: float | None  # the Intelligence Index
    cost: float | None  # US$ per task of that index
    speed: float | None  # output tokens per second
    areas: dict[str, float]  # see AREAS; only the measured ones
    version: float | None  # of the Intelligence Index


@dataclass(frozen=True)
class Entry:
    """One model as one source lists it."""

    model_id: str
    lab: str
    name: str = ''  # '' when the source has none
    kind: str = 'text'  # see KINDS
    guessed: bool = False  # the kind comes from the ID, not from the source
    url: str = ''
    context: int | None = None
    price_in: float | None = None  # US$ per 1M tokens
    price_out: float | None = None
    released: datetime.date | None = None  # the model's release date, shown in the alert
    listed: datetime.datetime | None = None  # when the source added it; only tells old rows from new ones
    description: str = ''
    also: tuple[str, ...] = ()  # other IDs it may have elsewhere, for a source that has names of its own
    scores: tuple[Score, ...] = ()

    def __post_init__(self):
        for field in ('model_id', 'lab', 'name', 'url', 'description'):
            object.__setattr__(self, field, _clean(getattr(self, field)))


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    fetch: Callable[[aiohttp.ClientSession], Awaitable[list[Entry]]]
    labs: frozenset[str] | None = frozenset()  # labs it may announce; None = any
    credential: str = ''  # env var it needs, '' when public
    ready: bool = True  # public, or its credential is set
    serves: bool = True  # the model can be used there; False = it is only listed
    every: datetime.timedelta = datetime.timedelta()  # least time between reads, for an API with a small quota

    def announces(self, entry: Entry) -> bool:
        return self.labs is None or entry.lab in self.labs


# ---------------------------------------------------------------------------
# Labs
# ---------------------------------------------------------------------------

LABS: dict[str, str] = {
    'openai': 'OpenAI',
    'anthropic': 'Anthropic',
    'google': 'Google',
    'meta': 'Meta',
    'x-ai': 'xAI',
    'mistral': 'Mistral',
    'deepseek': 'DeepSeek',
    'qwen': 'Alibaba (Qwen)',
    'z-ai': 'Z.ai',
    'moonshot': 'Moonshot AI',
    'minimax': 'MiniMax',
}
MAJOR_LABS: frozenset[str] = frozenset(LABS)

# The names each lab goes by across the sources.
_LAB_ALIASES = {
    'xai': 'x-ai', 'spacexai': 'x-ai', 'mistralai': 'mistral', 'deepseek-ai': 'deepseek',
    'alibaba': 'qwen', 'zai': 'z-ai', 'zai-org': 'z-ai', 'zhipu-ai': 'z-ai',
    'moonshotai': 'moonshot', 'moonshot-ai': 'moonshot', 'meta-llama': 'meta',
    'minimaxai': 'minimax', 'mini-max': 'minimax',
    'bfl': 'black-forest-labs', 'bytedance-seed': 'bytedance', 'particle-ai': 'particle',
    'typesafe-ai': 'typesafe', 'voyage': 'mongodb',
    # Artificial Analysis' names for them.
    'kimi': 'moonshot', 'z.ai': 'z-ai', 'thinking-machines': 'thinkingmachines', 'ibm': 'ibm-granite',
    'liquid-ai': 'liquid', 'reka-ai': 'rekaai',
    # Alibaba's other model families, as Model Studio names their providers.
    'wan': 'qwen', 'happyhorse': 'qwen', 'happywan': 'qwen', 'qwen-domain-model': 'qwen',
}
_LAB_BY_NAME = [(re.compile(p), lab) for p, lab in (
    (r'gpt|chatgpt|o[1-9](-|$)|codex|sora|whisper|dall-e|text-embedding-(3|ada)|omni-moderation|tts-1', 'openai'),
    (r'claude', 'anthropic'),
    (r'gemini|gemma|veo|imagen|lyria|nano-banana', 'google'),
    (r'llama|muse-', 'meta'),
    (r'grok', 'x-ai'),
    (r'mistral|mixtral|ministral|magistral|codestral|devstral|pixtral|voxtral', 'mistral'),
    (r'deepseek', 'deepseek'),
    (r'qwen|qwq|qvq', 'qwen'),
    (r'glm|cogview|cogvideo', 'z-ai'),
    (r'kimi|moonshot', 'moonshot'),
    (r'minimax', 'minimax'),
)]


def lab_label(lab: str) -> str:
    return LABS.get(lab) or lab.replace('-', ' ').title() or 'Outros'


def _lab_from_org(org: str) -> str:
    org = org.strip().lower().lstrip('~')
    return _LAB_ALIASES.get(org, org)


def _lab_from_name(name: str, default: str) -> str:
    """Whose model *name* is, for lists that also carry other labs' models (Qwen's has GLM and Kimi)."""
    name = _ORG_PREFIX_RE.sub('', name.lower())
    return next((lab for pattern, lab in _LAB_BY_NAME if pattern.match(name)), default)


# ---------------------------------------------------------------------------
# Identity: the same model has the same name in every source
# ---------------------------------------------------------------------------

_ORG_PREFIX_RE = re.compile(r'^(?:z-?ai(?:-org)?|openai|anthropic|google|mistralai|moonshotai)-(?=[a-z])')
_DATE_SUFFIX_RE = re.compile(r'-20\d{2}-?[01]\d-?[0-3]\d$')
_VARIANT_SUFFIX_RE = re.compile(
    r'-(?:batch|tee|hf|base|v1|001|gguf|awq|gptq|onnx|mlx|nvfp4|bf16|fp\d+|int\d+)$'
)
_ALIAS_RE = re.compile(r'(?:^|-)latest$')


def canonical(model_id: str) -> str:
    """The name *model_id* has in every source, or ``''`` for a moving alias (``…-latest``).

    Drops the organization, routing variants (``:free``, ``-batch``, ``@us-east-1``), a first
    version (``-001``, ``-v1``), a snapshot date and the precision of the published weights:
    none of those is a new model.
    """
    if model_id.startswith('~'):
        return ''
    name = re.split(r'[:@]', model_id.rsplit('/', 1)[-1].lower().strip())[0]
    name = _ORG_PREFIX_RE.sub('', name)
    previous = None
    while previous != name:
        previous = name
        name = _VARIANT_SUFFIX_RE.sub('', _DATE_SUFFIX_RE.sub('', name))
    if _ALIAS_RE.search(name):
        return ''
    # The same version is written in several ways: muse-wonder-1.0 and muse-wonder,
    # mistral-large-4-0 and mistral-large-4, muse-video-2.0 and muse-video-2.
    name = re.sub(r'-1\.0$', '', name)
    name = re.sub(r'(?<=\d)(?:-0$|\.0(?![\d.]))', '', name)
    name = re.sub(r'^gemini-(?=nano-banana)', '', name)  # sold under both names
    return re.sub(r'[^a-z0-9]', '', name)


_COMMUNITY_RE = re.compile(r'uncensored|unrestricted|abliterated|heretic', re.IGNORECASE)
_SPEED_SUFFIX_RE = re.compile(r'-(?:ultra)?fast$')


def is_variation(model_id: str, known: set[str]) -> bool:
    """Whether *model_id* is a speed tier of a model in *known* (canonical names) or a community remix."""
    name = re.sub(r'-tee$', '', model_id.partition(':')[0].lower())
    base = _SPEED_SUFFIX_RE.sub('', name)
    return bool(_COMMUNITY_RE.search(name)) or (base != name and canonical(base) in known)


# ---------------------------------------------------------------------------
# Kinds
# ---------------------------------------------------------------------------

KINDS: dict[str, str] = {
    'text': 'Texto', 'realtime': 'Tempo real', 'image': 'Imagem', 'video': 'Vídeo',
    'audio': 'Áudio', 'embedding': 'Embedding', 'other': 'Outro',
}
# Tried in order: "transcribe-realtime" is transcription, "native-audio" is a live conversation.
_KIND_BY_NAME = [(re.compile(p), kind) for p, kind in (
    (r'embed', 'embedding'),
    (r'moderation|rerank|guard|robotics|(^|-)ocr(-|$)|decision', 'other'),
    (r'native-audio', 'realtime'),
    (r'(^|-)(tts|stt|asr|music)(-|$)|transcri|whisper|speech|lyria', 'audio'),
    (r'realtime|(^|-)live(-|$)', 'realtime'),
    (r'(^|-)(video|sora|veo|[it]2v)', 'video'),
    (r'(^|-)(image|imagen|t2i|i2i)|banana|dall-e|cogview', 'image'),
    (r'audio|(^|-)voice(-|$)', 'audio'),
)]


def kind_from_name(name: str, default: str = 'text') -> str:
    name = name.lower()
    return next((kind for pattern, kind in _KIND_BY_NAME if pattern.search(name)), default)


def _kind_from_outputs(outputs: list[str], name: str) -> str:
    """The kind of a model that says what it outputs."""
    out = {str(o).lower() for o in outputs}
    if 'text' in out:
        # An image model that also writes text says "text" too; its name tells them apart.
        named = kind_from_name(name)
        return named if named in ('image', 'video', 'audio', 'realtime') else 'text'
    for kind, words in (
        ('image', {'image'}), ('video', {'video'}), ('audio', {'audio', 'speech', 'transcription'}),
        ('embedding', {'embedding', 'embeddings'}),
    ):
        if out & words:
            return kind
    return 'other'


# ---------------------------------------------------------------------------
# Small parsers
# ---------------------------------------------------------------------------

def _per_million(per_token: Any) -> float | None:
    """US$ per 1M tokens from a per-token price; None when absent, negative (a router) or not a number."""
    try:
        value = float(per_token) * 1_000_000
    except (TypeError, ValueError):
        return None
    return round(value, 6) if math.isfinite(value) and value >= 0 else None


def _prices(price_in: Any, price_out: Any) -> tuple[float | None, float | None]:
    """Both prices, or neither when both are zero: media models priced per image or second say 0."""
    a, b = _per_million(price_in), _per_million(price_out)
    return (None, None) if not a and not b else (a, b)


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 < value < _MAX_INT else None


def _from_timestamp(value: Any) -> datetime.datetime | None:
    try:
        return datetime.datetime.fromtimestamp(float(value), UTC) if value else None
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _from_iso(value: Any) -> datetime.datetime | None:
    try:
        parsed = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00')) if value else None
    except ValueError:
        return None
    if parsed is None or parsed.year < 2015:  # some APIs send an epoch value for "unknown"
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _date(value: datetime.datetime | None) -> datetime.date | None:
    return value.date() if value else None


def _short(text: Any) -> str:
    text = _clean(str(text or ''))
    return text if len(text) <= _MAX_DESCRIPTION else text[:_MAX_DESCRIPTION - 1].rstrip() + '…'


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

async def _get(
    session: aiohttp.ClientSession, url: str, *, headers: dict | None = None, params: dict | None = None,
) -> Any:
    """GET *url* and parse its JSON, or raise :class:`SourceError`.

    Redirects are refused so a key never follows one to another host, and big
    bodies are parsed in a thread to keep the event loop (voice calls) free.
    """
    try:
        async with session.get(url, headers=headers, params=params, allow_redirects=False) as resp:
            if headers and resp.status in (400, 401, 403):  # AI Studio and xAI answer a bad key with a 400
                raise SourceError(f'confira a credencial (HTTP {resp.status})')
            if resp.status != 200:
                raise SourceError(f'HTTP {resp.status}')
            body = await resp.read()
    except asyncio.TimeoutError:
        raise SourceError('tempo esgotado') from None
    except aiohttp.ClientError as e:
        raise SourceError(f'falha de conexão ({type(e).__name__})') from None
    try:
        return await asyncio.to_thread(json.loads, body)
    except ValueError:
        raise SourceError('resposta inválida') from None


def _rows(data: Any, *path: str) -> list[dict]:
    for key in path:
        data = data.get(key) if isinstance(data, dict) else None
    if not isinstance(data, list):
        raise SourceError('formato inesperado')
    return [r for r in data if isinstance(r, dict)]


def _bearer(key: str) -> dict[str, str]:
    return {'Authorization': f'Bearer {MODEL_WATCH_KEYS[key]}'}


# ---------------------------------------------------------------------------
# Catalogs: any lab's models, no key
# ---------------------------------------------------------------------------

def _without_speed_tiers(entries: list[Entry]) -> list[Entry]:
    """Drop ``gpt-6-sol-fast`` when ``gpt-6-sol`` is listed: the same model at another speed and price.

    xAI is the exception: its ``grok-…-fast`` are models of their own.
    """
    keys = {canonical(e.model_id) for e in entries}
    return [
        e for e in entries
        if e.kind != 'text' or e.lab == 'x-ai'
        or (base := _SPEED_SUFFIX_RE.sub('', name := e.model_id.partition(':')[0])) == name
        or canonical(base) not in keys
    ]


async def _openrouter(session: aiohttp.ClientSession) -> list[Entry]:
    # Without output_modalities the list has text models only.
    data = await _get(session, 'https://openrouter.ai/api/v1/models', params={'output_modalities': 'all'})
    entries = []
    for m in _rows(data, 'data'):
        model_id = str(m.get('id') or '')
        org = model_id.partition('/')[0]
        if not model_id or org == 'openrouter':  # its own routers, not models
            continue
        pricing = m.get('pricing') or {}
        price_in, price_out = _prices(pricing.get('prompt'), pricing.get('completion'))
        slug_date = re.search(r'-(20\d{6})$', str(m.get('canonical_slug') or ''))
        name = str(m.get('name') or '')
        entries.append(Entry(
            model_id, _lab_from_org(org),
            re.sub(r'\s*\((?:free|batch|tee)\)$', '', name.partition(': ')[2] or name, flags=re.IGNORECASE),
            _kind_from_outputs((m.get('architecture') or {}).get('output_modalities') or [], model_id),
            url=f'https://openrouter.ai/{model_id}',
            context=_int(m.get('context_length')), price_in=price_in, price_out=price_out,
            released=_date(_from_iso(slug_date[1])) if slug_date else None,
            listed=_from_timestamp(m.get('created')),
            description=_short(m.get('description')),
        ))
    return _without_speed_tiers(entries)


_VERCEL_KINDS = {
    'language': 'text', 'realtime': 'realtime', 'image': 'image', 'video': 'video',
    'transcription': 'audio', 'speech': 'audio', 'embedding': 'embedding',
}


async def _vercel(session: aiohttp.ClientSession) -> list[Entry]:
    entries = []
    for m in _rows(await _get(session, 'https://ai-gateway.vercel.sh/v1/models'), 'data'):
        model_id = str(m.get('id') or '')
        org = model_id.partition('/')[0]
        if not model_id or org == 'vercel':
            continue
        pricing = m.get('pricing') or {}
        price_in, price_out = _prices(pricing.get('input'), pricing.get('output'))
        kind = _VERCEL_KINDS.get(str(m.get('type')), 'other')
        entries.append(Entry(
            model_id, _lab_from_org(org), str(m.get('name') or ''),
            _kind_from_outputs(['text'], model_id) if kind == 'text' else kind,
            context=_int(m.get('context_window')), price_in=price_in, price_out=price_out,
            released=_date(_from_timestamp(m.get('released'))),  # `created` is the same for every model
            description=_short(m.get('description')),
        ))
    return _without_speed_tiers(entries)


# Labs that publish weights. Google, Microsoft and NVIDIA are left out: they
# upload research models every few days, and the catalogs already list the rest.
_HF_ORGS = ('Qwen', 'deepseek-ai', 'mistralai', 'zai-org', 'moonshotai', 'MiniMaxAI', 'meta-llama', 'openai')
_HF_KINDS = {
    'text-generation': 'text', 'image-text-to-text': 'text', 'video-text-to-text': 'text',
    'audio-text-to-text': 'text', 'any-to-any': 'text',
    'text-to-image': 'image', 'image-to-image': 'image', 'image-text-to-image': 'image',
    'text-to-video': 'video', 'image-to-video': 'video', 'image-text-to-video': 'video',
    'automatic-speech-recognition': 'audio', 'text-to-speech': 'audio', 'text-to-audio': 'audio',
    'audio-to-audio': 'audio', 'feature-extraction': 'embedding', 'sentence-similarity': 'embedding',
}


async def _huggingface(session: aiohttp.ClientSession) -> list[Entry]:
    async def org_models(org: str) -> list[Entry]:
        data = await _get(session, 'https://huggingface.co/api/models', params={
            'author': org, 'sort': 'createdAt', 'direction': '-1', 'limit': '100',
        })
        entries = []
        for m in _rows(data):
            model_id, tag = str(m.get('id') or ''), m.get('pipeline_tag')
            kind = _HF_KINDS.get(str(tag))
            # A repo just created has no tag yet: it stays new until it says what it is.
            # The other tags are classifiers, rerankers and the like.
            if not model_id or not kind:
                continue
            name = model_id.rpartition('/')[2]
            entries.append(Entry(
                model_id, _lab_from_org(org), name,
                _kind_from_outputs(['text'], name) if kind == 'text' else kind,
                url=f'https://huggingface.co/{model_id}', listed=_from_iso(m.get('createdAt')),
            ))
        return entries

    return [e for part in await asyncio.gather(*(org_models(o) for o in _HF_ORGS)) for e in part]


_AA_CONFIG_RE = re.compile(r'(?:\s*\([^()]*\))+$')


def _number(value: Any) -> float | None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
    return float(value) if ok else None


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


async def _artificial_analysis(session: aiohttp.ClientSession) -> list[Entry]:
    """Language models and their scores, from the free API (the retired ``/api/v2/data/*`` had other fields).

    It has one row per reasoning effort, "Claude Opus 5.6 (High)", which are one model here. It gives
    no API ID, so the ID comes from the name, and ``also`` has the others the model may go by.
    """
    headers = {'x-api-key': MODEL_WATCH_KEYS['artificial_analysis']}
    families: dict[tuple[str, str], list[tuple[dict, Score]]] = {}
    for page in range(1, _MAX_PAGES + 1):
        data = await _get(
            session, 'https://artificialanalysis.ai/api/v2/language/models/free', headers=headers, params={'page': str(page)},
        )
        for m in _rows(data, 'data'):
            full, slug = _clean(str(m.get('name') or '')), str(m.get('slug') or '')
            name = _AA_CONFIG_RE.sub('', full)
            if not name or not slug or not m.get('id'):
                continue
            # "(Max, Default Fallback)" → "max"
            effort = full[len(name):].strip(' ()').partition(',')[0].lower()
            evals, performance = _dict(m.get('evaluations')), _dict(m.get('performance_v3'))
            cost = _dict(_dict(m.get('artificial_analysis_intelligence_index_cost')).get('cost_per_task'))
            areas = {area: _number(evals.get(f'artificial_analysis_{area}_index')) for area in AREAS}
            lab = _lab_from_org(str(_dict(m.get('model_creator')).get('name') or '').replace(' ', '-'))
            families.setdefault((lab, name), []).append((m, Score(
                str(m['id']), name, effort, f'https://artificialanalysis.ai/models/{slug}',
                _number(evals.get('artificial_analysis_intelligence_index')), _number(cost.get('total_cost')) or None,
                _number(performance.get('mean_output_tokens_per_second')) or None,
                {area: value for area, value in areas.items() if value is not None},
                _number(data.get('intelligence_index_version')),
            )))
        pagination = data.get('pagination')
        if not isinstance(pagination, dict) or not isinstance(pagination.get('has_more'), bool):
            raise SourceError('formato inesperado')
        if not pagination['has_more']:
            break
    else:
        raise SourceError('páginas demais')

    entries = []
    for (lab, name), rows in families.items():
        first = min((m for m, _ in rows), key=lambda m: len(str(m['slug'])))
        pricing = _dict(first.get('pricing'))
        price_in, price_out = (_number(pricing.get(f'price_1m_{side}_tokens')) for side in ('input', 'output'))
        model_id = name.replace(' ', '-')
        entries.append(Entry(
            f'{lab}/{model_id}', lab, name, _kind_from_outputs(['text'], model_id), guessed=True,
            url=f'https://artificialanalysis.ai/models/{first["slug"]}',
            price_in=price_in if price_in or price_out else None, price_out=price_out if price_in or price_out else None,
            released=_date(_from_iso(first.get('release_date'))),
            also=(str(first['slug']), f'{model_id}-it', f'{model_id}-instruct'),
            scores=tuple(score for _, score in rows),
        ))
    return entries


# ---------------------------------------------------------------------------
# The labs' own APIs (each needs its key)
# ---------------------------------------------------------------------------

def _is_private(row: dict) -> bool:
    """A fine-tuned model of the key's own account: it must never be announced."""
    model_id, owner = str(row.get('id') or ''), str(row.get('owned_by') or '')
    return (
        model_id.startswith('ft:') or '-ft-' in model_id  # OpenAI's and Mistral's form, Alibaba's form
        or owner.startswith(('org-', 'user-'))
        or 'fine-tuned' in (row.get('type'), row.get('TYPE'))
    )


_MONTH_DAY_RE = re.compile(r'-(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$')


def _without_aliases(rows: list[dict]) -> list[dict]:
    """One row per model, for lists that repeat a model under each of its ``aliases``.

    A month-day snapshot goes by its undated alias when it has one (``grok-4-0709`` → ``grok-4``),
    which is what the catalogs call it.
    """
    kept, aliased = [], set()
    rows = [r for r in rows if canonical(str(r['id']))]  # "…-latest" rows would hide the model they point to
    for row in sorted(rows, key=lambda r: -len(str(r['id']))):  # the most specific ID first
        model_id = str(row['id'])
        if model_id in aliased:
            continue
        aliases = {str(a) for a in row.get('aliases') or [] if isinstance(a, str)}
        aliased |= aliases
        undated = _MONTH_DAY_RE.sub('', model_id)
        kept.append({**row, 'id': undated} if undated in aliases else row)
    return kept


def _openai_style_entry(row: dict, lab: str, dated: bool) -> Entry:
    """An entry from the ``/models`` shape OpenAI set, with the extra fields some labs add to it."""
    model_id = str(row['id'])
    outputs = row.get('output_modalities')
    declared = isinstance(outputs, list) and bool(outputs)
    return Entry(
        model_id, _lab_from_name(model_id, lab), str(row.get('name') or ''),
        _kind_from_outputs(outputs, model_id) if declared else kind_from_name(model_id), guessed=not declared,
        context=_int(row.get('context_window')) or _int(row.get('context_length')) or _int(row.get('max_context_length')),
        released=_date(_from_iso(row.get('released_at'))),
        listed=_from_timestamp(row.get('created')) if dated else None,
    )


def _lab_api(
    url: str, key: str, lab: str, *, dated: bool = False,
) -> Callable[[aiohttp.ClientSession], Awaitable[list[Entry]]]:
    """A lab whose list endpoint follows OpenAI's shape; *dated* if its ``created`` is a real date."""

    async def fetch(session: aiohttp.ClientSession) -> list[Entry]:
        rows, params = [], {}
        for _ in range(_MAX_PAGES):
            data = await _get(session, url, headers=_bearer(key), params=params)
            rows += [r for r in _rows(data, 'data') if r.get('id') and not _is_private(r)]
            if not data.get('has_more') or not data.get('last_id'):
                return [_openai_style_entry(r, lab, dated) for r in _without_aliases(rows)]
            params = {'after': data['last_id']}
        raise SourceError('páginas demais')

    return fetch


async def _anthropic(session: aiohttp.ClientSession) -> list[Entry]:
    headers = {'x-api-key': MODEL_WATCH_KEYS['anthropic'], 'anthropic-version': '2023-06-01'}
    entries, params = [], {'limit': '1000'}
    for _ in range(_MAX_PAGES):
        data = await _get(session, 'https://api.anthropic.com/v1/models', headers=headers, params=params)
        for m in _rows(data, 'data'):
            if m.get('id'):
                entries.append(Entry(
                    str(m['id']), 'anthropic', str(m.get('display_name') or ''),
                    context=_int(m.get('max_input_tokens')), released=_date(_from_iso(m.get('created_at'))),
                ))
        if not data.get('has_more') or not data.get('last_id'):
            return entries
        params = {'limit': '1000', 'after_id': data['last_id']}
    raise SourceError('páginas demais')


async def _gemini(session: aiohttp.ClientSession) -> list[Entry]:
    # The key goes in a header: in the URL it would reach logs.
    headers = {'x-goog-api-key': MODEL_WATCH_KEYS['gemini']}
    entries, params = [], {'pageSize': '1000'}
    for _ in range(_MAX_PAGES):
        data = await _get(session, 'https://generativelanguage.googleapis.com/v1beta/models', headers=headers, params=params)
        for m in _rows(data, 'models'):
            model_id = str(m.get('name') or '').removeprefix('models/')
            if model_id:
                entries.append(Entry(
                    model_id, 'google', str(m.get('displayName') or ''), kind_from_name(model_id), guessed=True,
                    context=_int(m.get('inputTokenLimit')), description=_short(m.get('description')),
                ))
        if not data.get('nextPageToken'):
            return entries
        params = {'pageSize': '1000', 'pageToken': data['nextPageToken']}
    raise SourceError('páginas demais')


async def _qwen(session: aiohttp.ClientSession) -> list[Entry]:
    """Alibaba Cloud Model Studio, which has its own paginated shape."""
    entries: list[Entry] = []
    seen = 0
    for page in range(1, _MAX_PAGES + 1):
        data = await _get(session, MODEL_WATCH_QWEN_URL, headers=_bearer('qwen'), params={
            'page_no': str(page), 'page_size': '100', 'language': 'en-US',
        })
        rows = _rows(data, 'output', 'models')
        for m in rows:
            model_id = str(m.get('model') or '')
            if not model_id or _is_private({'id': model_id}):
                continue
            outputs = (m.get('inference_metadata') or {}).get('response_modality') or []
            provider = m.get('provider')  # it also hosts Kling, Vidu, Xiaomi…
            entries.append(Entry(
                model_id, _lab_from_org(str(provider)) if provider else _lab_from_name(model_id, 'qwen'),
                str(m.get('name') or ''),
                _kind_from_outputs(outputs, model_id) if outputs else kind_from_name(model_id), guessed=not outputs,
                context=_int((m.get('model_info') or {}).get('context_window')),
                released=_date(_from_iso(m.get('published_time'))),
            ))
        seen += len(rows)
        total = data['output'].get('total')
        if not isinstance(total, int):
            raise SourceError('formato inesperado')
        if seen >= total:
            return entries
        if not rows:
            raise SourceError('lista incompleta')
    raise SourceError('páginas demais')


# ---------------------------------------------------------------------------
# Clouds: announce their own models, list everyone else's
# ---------------------------------------------------------------------------

# "-v1:0" and "-1:0" are a first version; a later one ("-v2:0") stays in the name.
_BEDROCK_ID_RE = re.compile(r'^([a-z0-9]+)\.(.+?)(?:-v?1(?=:))?(?::\d+.*)?$')


async def _bedrock(session: aiohttp.ClientSession) -> list[Entry]:
    url = f'https://bedrock.{MODEL_WATCH_BEDROCK_REGION}.amazonaws.com/foundation-models'
    entries = []
    for m in _rows(await _get(session, url, headers=_bearer('bedrock')), 'modelSummaries'):
        match = _BEDROCK_ID_RE.match(str(m.get('modelId') or ''))
        if not match:
            continue
        # "anthropic.claude-opus-5-6-v1:0" → "anthropic/claude-opus-5-6"; "deepseek.v3.2" → "deepseek/deepseek-v3.2"
        org, name = match.groups()
        if re.match(r'v?\d', name):
            name = f'{org}-{name}'
        entries.append(Entry(
            f'{org}/{name}', _lab_from_org(org), str(m.get('modelName') or ''),
            _kind_from_outputs(m.get('outputModalities') or [], name),
            listed=_from_iso((m.get('modelLifecycle') or {}).get('startOfLifeTime')),
        ))
    return entries


_google_credentials: Any = None


def _google_token() -> str:
    """An OAuth token from the application default credentials; blocking, run in a thread."""
    global _google_credentials
    import google.auth
    import google.auth.exceptions
    import google.auth.transport.requests

    try:
        if _google_credentials is None:
            _google_credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
        if not _google_credentials.valid:
            _google_credentials.refresh(google.auth.transport.requests.Request())
    except (google.auth.exceptions.GoogleAuthError, OSError, ValueError) as e:
        raise SourceError(f'credencial do Google inválida ({type(e).__name__})') from None
    return _google_credentials.token


async def _vertex(session: aiohttp.ClientSession) -> list[Entry]:
    """Model Garden, listed the way ``gcloud ai model-garden models list`` does. It takes no API key."""
    headers = {
        'Authorization': f'Bearer {await asyncio.to_thread(_google_token)}',
        'x-goog-user-project': MODEL_WATCH_VERTEX_PROJECT,
    }
    base = {'pageSize': '100', 'listAllVersions': 'true', 'filter': 'is_hf_wildcard(false)'}
    entries, params = [], base
    for _ in range(_MAX_PAGES):
        data = await _get(
            session, 'https://us-central1-aiplatform.googleapis.com/v1beta1/publishers/*/models',
            headers=headers, params=params,
        )
        for m in _rows(data, 'publisherModels'):
            match = re.fullmatch(r'publishers/([^/]+)/models/([^/]+)', str(m.get('name') or ''))
            if match:
                org, name = match.groups()
                # Model Garden also has Google's older vision and tabular models, and doesn't say which is which.
                default = 'text' if _lab_from_name(name, '') else 'other'
                entries.append(Entry(f'{org}/{name}', _lab_from_org(org), kind=kind_from_name(name, default), guessed=True))
        if not data.get('nextPageToken'):
            return entries
        params = {**base, 'pageToken': data['nextPageToken']}
    raise SourceError('páginas demais')


# ---------------------------------------------------------------------------
# Resellers: never announce, only "also available on" (or unconfirmed models)
# ---------------------------------------------------------------------------

def _reseller(url: str, **params: str) -> Callable[[aiohttp.ClientSession], Awaitable[list[Entry]]]:
    async def fetch(session: aiohttp.ClientSession) -> list[Entry]:
        ids = [str(m['id']) for m in _rows(await _get(session, url, params=params), 'data') if m.get('id')]
        # The organization can be the lab, a host or whoever remixed the model, so the lab is a guess too.
        return [
            Entry(i, _lab_from_name(i.rsplit('/', 1)[-1], ''), kind=kind_from_name(i), guessed=True) for i in ids
        ]

    return fetch


# ---------------------------------------------------------------------------
# The list
# ---------------------------------------------------------------------------

def _keyed(key: str, label: str, fetch: Callable, labs: set[str]) -> Source:
    return Source(
        key, label, fetch, frozenset(labs), f'MODEL_WATCH_{key.upper()}_KEY', bool(MODEL_WATCH_KEYS.get(key)),
    )


# Order matters: an alert takes each detail (name, price, context…) from the
# first source here that has it, and lists where the model is in this order.
SOURCES: dict[str, Source] = {s.key: s for s in (
    Source('openrouter', 'OpenRouter', _openrouter, None),
    Source('vercel', 'Vercel AI Gateway', _vercel, None),
    _keyed('openai', 'OpenAI API', _lab_api('https://api.openai.com/v1/models', 'openai', 'openai', dated=True), {'openai'}),
    _keyed('anthropic', 'Anthropic API', _anthropic, {'anthropic'}),
    _keyed('gemini', 'Google AI Studio', _gemini, {'google'}),
    _keyed('xai', 'xAI API', _lab_api('https://api.x.ai/v1/models', 'xai', 'x-ai', dated=True), {'x-ai'}),
    _keyed('mistral', 'Mistral API', _lab_api('https://api.mistral.ai/v1/models', 'mistral', 'mistral'), {'mistral'}),
    _keyed('deepseek', 'DeepSeek API', _lab_api('https://api.deepseek.com/models', 'deepseek', 'deepseek'), {'deepseek'}),
    _keyed('qwen', 'Alibaba Model Studio', _qwen, {'qwen'}),
    _keyed('zai', 'Z.ai API', _lab_api('https://api.z.ai/api/paas/v4/models', 'zai', 'z-ai'), {'z-ai'}),
    _keyed('moonshot', 'Moonshot API', _lab_api('https://api.moonshot.ai/v1/models', 'moonshot', 'moonshot'), {'moonshot'}),
    Source('huggingface', 'Hugging Face', _huggingface, None),
    Source(
        'vertex', 'Vertex AI', _vertex, frozenset({'google'}),
        'MODEL_WATCH_VERTEX_PROJECT', bool(MODEL_WATCH_VERTEX_PROJECT),
    ),
    _keyed('bedrock', 'Amazon Bedrock', _bedrock, {'amazon'}),
    # After every other source that announces: its names are its own, so it adopts theirs. Its free
    # tier is 100 requests a day, and each read takes one per page (2 in 2026-12).
    replace(
        _keyed('artificial_analysis', 'Artificial Analysis', _artificial_analysis, set()),
        labs=None, serves=False, every=datetime.timedelta(hours=1),
    ),
    Source('requesty', 'Requesty', _reseller('https://router.requesty.ai/v1/models')),
    Source('kilo', 'Kilo', _reseller('https://api.kilo.ai/api/gateway/models')),
    Source('poe', 'Poe', _reseller('https://api.poe.com/v1/models')),
    Source('novita', 'Novita', _reseller('https://api.novita.ai/v3/openai/models')),
    Source('venice', 'Venice', _reseller('https://api.venice.ai/api/v1/models', type='all')),
    Source('chutes', 'Chutes', _reseller('https://llm.chutes.ai/v1/models')),
    Source('nvidia', 'NVIDIA NIM', _reseller('https://integrate.api.nvidia.com/v1/models')),
    Source('deepinfra', 'DeepInfra', _reseller('https://api.deepinfra.com/v1/openai/models')),
)}
