"""Model alerts: what counts as new, who is told, and alerts that survive failures."""

import datetime
from types import SimpleNamespace as NS

import discord
import pytest

from cogs import model_watch as mw
from core.model_sources import SOURCES, Entry, SourceError
from core.settings import SettingsStore

from helpers import check

T0 = datetime.datetime(2026, 12, 21, 12, 0, tzinfo=datetime.timezone.utc)
MIN = datetime.timedelta(minutes=10)
DAY = datetime.timedelta(days=1)


def entry(model_id, lab='anthropic', **over):
    return Entry(model_id, lab, **{'name': model_id.rsplit('/', 1)[-1], **over})


OLD = [entry('anthropic/claude-opus-5.5'), entry('openai/gpt-6.3', 'openai')]
OPUS = entry(
    'anthropic/claude-opus-5.6', name='Claude Opus 5.6', url='https://openrouter.ai/anthropic/claude-opus-5.6',
    context=1_000_000, price_in=4.0, price_out=20.0, released=datetime.date(2026, 12, 21), description='For [work](x).',
)


@pytest.fixture
def store(tmp_path):
    s = mw.ModelStore(str(tmp_path / 'models.db'))
    s.ensure()
    return s


def pending_ids(store, now):
    return sorted(m['key'] for m in store.pending(now))


# --- What is new --------------------------------------------------------------

def test_first_read_is_silent_then_only_the_new_model_alerts(store):
    store.record({'openrouter': OLD}, T0)
    check('nothing on the first read', store.pending(T0) == [])
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    models = store.pending(T0 + MIN)
    check('one alert', [m['key'] for m in models] == ['claudeopus56'], models)
    check('with its details', models[0]['context'] == 1_000_000 and models[0]['released'] == '2026-12-21', models[0])
    store.finish(['claudeopus56'])
    store.record({'openrouter': OLD}, T0 + 2 * MIN)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + 3 * MIN)
    check('a model that blinks out and back is not new', store.pending(T0 + 3 * MIN) == [])


def test_a_new_source_records_what_it_has_without_alerting(store):
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': OLD, 'openai': [entry('gpt-6-internal', 'openai')]}, T0 + MIN)
    check('key added later: silent', store.pending(T0 + MIN) == [])
    store.record({'openrouter': [*OLD, OPUS], 'anthropic': [entry('claude-opus-5-6')]}, T0 + 2 * MIN)
    check('but a known source still announces what both list', pending_ids(store, T0 + 2 * MIN) == ['claudeopus56'])


def test_a_long_gap_or_a_flood_resyncs_silently(store):
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + 8 * DAY)
    check('after a week away', store.pending(T0 + 8 * DAY) == [])
    many = [entry(f'acme/model-{i}', 'acme') for i in range(40)]
    store.record({'openrouter': [*OLD, OPUS, *many]}, T0 + 8 * DAY + MIN)
    check('a catalog that changed all its IDs', store.pending(T0 + 8 * DAY + MIN) == [])
    few = [entry(f'acme/next-{i}', 'acme') for i in range(5)]
    store.record({'openrouter': [*OLD, OPUS, *many, *few]}, T0 + 8 * DAY + 2 * MIN)
    check('a busy day still alerts', len(store.pending(T0 + 8 * DAY + 2 * MIN)) == 5)


def test_errors_keep_the_last_good_read(store):
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': 'HTTP 500'}, T0 + MIN)
    check('shown', store.status(5)[0]['openrouter']['error'] == 'HTTP 500')
    store.record({'openrouter': [*OLD, OPUS]}, T0 + 2 * MIN)
    check('the next good read still finds the model', pending_ids(store, T0 + 2 * MIN) == ['claudeopus56'])
    check('error cleared', store.status(5)[0]['openrouter']['error'] == '')
    store.record({'vercel': 'HTTP 500'}, T0)
    store.record({'vercel': OLD}, T0 + MIN)
    check('a source whose first read failed starts silent', pending_ids(store, T0 + 2 * MIN) == ['claudeopus56'])


def test_old_models_a_source_only_now_lists_do_not_alert(store):
    store.record({'openrouter': OLD, 'vercel': OLD, 'huggingface': OLD}, T0)
    store.record({
        'vercel': [*OLD, entry('mistral/old-one', 'mistral', released=datetime.date(2024, 7, 1))],
        'huggingface': [*OLD, entry('Qwen/Qwen2-7B', 'qwen', listed=T0 - 400 * DAY)],
        # OpenRouter says when it added the model: old weights, but new there.
        'openrouter': [*OLD, entry('acme/late', 'acme', released=datetime.date(2026, 1, 1), listed=T0)],
    }, T0 + MIN)
    check('only the one just added', pending_ids(store, T0 + MIN) == ['late'], pending_ids(store, T0 + MIN))


def test_only_some_sources_announce(store):
    store.record({s: OLD for s in ('openrouter', 'poe', 'bedrock', 'qwen')}, T0)
    store.record({
        'poe': [*OLD, entry('gpt-7', '')],
        'bedrock': [*OLD, entry('mistral/mistral-9', 'mistral'), entry('amazon/nova-9', 'amazon')],
        'qwen': [*OLD, entry('glm-9', 'z-ai')],
        'openrouter': OLD,
    }, T0 + MIN)
    check("a reseller, or a cloud hosting another lab's model, doesn't", pending_ids(store, T0 + MIN) == ['nova9'])
    store.record({'openrouter': [*OLD, entry('z-ai/glm-9', 'z-ai')]}, T0 + 2 * MIN)
    glm = next(m for m in store.pending(T0 + 2 * MIN) if m['key'] == 'glm9')
    check('a catalog listing it later does', [r['source'] for r in glm['listings']] == ['openrouter', 'qwen'], glm)


def test_later_sources_fill_what_was_missing(store):
    store.record({'openai': OLD, 'openrouter': OLD}, T0)
    store.record({'openai': [*OLD, Entry('gpt-7', 'openai')], 'openrouter': OLD}, T0 + MIN)
    check('the API gives no name', store.pending(T0 + MIN)[0]['name'] == '')
    touched = store.record(
        {'openrouter': [*OLD, entry('openai/gpt-7', 'openai', name='GPT-7', price_in=1.0, price_out=2.0)]}, T0 + 2 * MIN,
    )
    model = store.pending(T0 + 2 * MIN)[0]
    check('filled', touched == {'gpt7'} and model['name'] == 'GPT-7' and model['price_out'] == 2.0, model)


def test_unposted_alerts_are_given_up_after_a_day(store):
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    check('kept', len(store.pending(T0 + 0.9 * DAY)) == 1)
    check('dropped', store.pending(T0 + 2 * DAY) == [] and store.pending(T0 + MIN) == [])


# --- Filters and messages -----------------------------------------------------

@pytest.mark.parametrize('mode, expected', [
    ('major', {'text', 'realtime'}),
    ('major_media', {'text', 'realtime', 'image'}),
    ('all', {'text', 'realtime', 'image', 'other', 'small lab'}),
    ('off', set()),
])
def test_filters(mode, expected):
    models = {k: {'lab': 'openai', 'kind': k} for k in ('text', 'realtime', 'image', 'other')}
    models['small lab'] = {'lab': 'acme', 'kind': 'text'}
    check(mode, {k for k, m in models.items() if mw.wants(mode, m)} == expected)


def model(key='claudeopus56', **over):
    return {
        'key': key, 'lab': 'anthropic', 'kind': 'text', 'name': 'Claude Opus 5.6', 'description': 'For work.', 'context': 1_000_000,
        'price_in': 4.0, 'price_out': 20.0, 'released': '2026-12-21', 'first_seen': T0.isoformat(), 'listings': [
            {'source': 'openrouter', 'model_id': 'anthropic/claude-opus-5.6', 'url': 'https://openrouter.ai/anthropic/claude-opus-5.6'},
            {'source': 'anthropic', 'model_id': 'claude-opus-5-6', 'url': ''},
            {'source': 'poe', 'model_id': 'claude-opus-5.6', 'url': ''},
        ], **over,
    }


def test_alert_text():
    embed = mw.build_embed([model()])
    check('title', embed.title == '🆕 Anthropic: Claude Opus 5.6', embed.title)
    check('body', embed.description.split('\n') == [
        '`claude-opus-5-6` · `anthropic/claude-opus-5.6`',
        'Texto · 1M de contexto · US$ 4 entrada / US$ 20 saída por 1M tokens',
        'Lançado em 21/12/2026',
        'Disponível em: Anthropic API, [OpenRouter](https://openrouter.ai/anthropic/claude-opus-5.6)',
        'Também em: Poe',
        '> For work.',
    ], embed.description)
    bare = mw.build_embed([model(name='', description='', context=None, price_in=None, price_out=None, released=None)])
    check('a bare ID is enough', bare.title.endswith('claude-opus-5.6') and 'Lançado' not in bare.description, bare.description)


def test_text_from_an_api_cannot_break_the_message():
    evil = model(name='**x** [click](https://evil.example)\n@everyone', description='[free](https://evil.example)', listings=[
        {'source': 'openrouter', 'model_id': 'a/`b`', 'url': 'https://openrouter.ai/a) [x](https://evil.example'},
    ])
    embed = mw.build_embed([evil])
    text = embed.title + embed.description
    check('their links are escaped', '\\[click](' in embed.title and '\\[free](' in embed.description, text)
    check('unsafe url dropped, backticks removed', 'Disponível em: OpenRouter' in text and '`a/b`' in text, text)
    check('one line title', '\n' not in embed.title)


def test_big_alerts_stay_inside_discord_limits():
    many = [model(f'm{i}', name='N' * 300, description='d' * 900) for i in range(20)] + [model('x', lab='openai')]
    batches = mw.by_message(many)
    check('split by lab and size', [len(b) for b in batches] == [8, 8, 4, 1], [len(b) for b in batches])
    for batch in batches:
        embed = mw.build_embed(batch)
        check('fits', len(embed) <= 6000 and all(len(f.value) <= 1024 and f.value for f in embed.fields), len(embed))


@pytest.mark.parametrize('value, text', [(4.0, 'US$ 4'), (0.1, 'US$ 0,10'), (2.5, 'US$ 2,50'), (0.042, 'US$ 0,042'), (100.0, 'US$ 100')])
def test_prices(value, text):
    check(text, mw._usd(value) == text, mw._usd(value))


# --- Posting ------------------------------------------------------------------

class Channel:
    def __init__(self, cid, fail=None):
        self.id, self.fail, self.sent, self.edited = cid, fail, [], []
        self.mention = f'<#{cid}>'

    async def send(self, *, embed, allowed_mentions):
        if self.fail:
            raise self.fail
        check('pings nobody', allowed_mentions.everyone is False and allowed_mentions.roles is False)
        self.sent.append(embed)
        return NS(id=1000 + len(self.sent))

    def get_partial_message(self, message_id):
        async def edit(*, embed):
            if self.fail:
                raise self.fail
            self.edited.append((message_id, embed))
        return NS(edit=edit)

    def permissions_for(self, member):
        return NS(view_channel=True, send_messages=True, embed_links=self.id != 66, send_messages_in_threads=True)


def http_error(kind, status):
    return kind(NS(status=status, reason='x'), 'x')


def guild(gid, *channels, unavailable=False):
    return NS(id=gid, unavailable=unavailable, me=NS(), get_channel_or_thread=lambda c: next((x for x in channels if x.id == c), None))


def make_cog(tmp_path, store, guilds, **modes):
    settings = SettingsStore(str(tmp_path / 's.db'))
    settings.load()
    cog = mw.ModelWatch.__new__(mw.ModelWatch)
    cog.bot = NS(get_guild=lambda gid: next((g for g in guilds if g.id == gid), None))
    cog.settings, cog.store, cog._errors, cog.session = settings, store, {}, None
    cog.sources = [SOURCES['openrouter'], SOURCES['openai']]
    return cog


def subscribe(cog, gid, cid, mode=None):
    cog.settings.write(gid, 0, 'model_alerts_channel', str(cid))
    if mode:
        cog.settings.write(gid, 0, 'model_alerts', mode)


async def test_alerts_go_to_each_server_by_its_own_filter(tmp_path, store):
    a, b, c = Channel(55), Channel(56), Channel(57)
    cog = make_cog(tmp_path, store, [guild(1, a), guild(2, b), guild(3, c)])
    check('nobody subscribed: nothing to poll for', cog.subscribers() == [])
    subscribe(cog, 1, 55)
    subscribe(cog, 2, 56, 'all')
    subscribe(cog, 3, 57, 'off')
    check('the channel alone is enough', cog.subscribers() == [(1, 55, 'major'), (2, 56, 'all')], cog.subscribers())
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS, entry('acme/tiny', 'acme')]}, T0 + MIN)
    check('sent', await cog.post_pending(T0 + MIN) == 3)
    check('default filter', [e.title for e in a.sent] == ['🆕 Anthropic: Claude Opus 5.6'], a.sent)
    check('all, one message per lab', len(b.sent) == 2 and c.sent == [])
    check('not again', await cog.post_pending(T0 + 2 * MIN) == 0 and len(a.sent) == 1)


async def test_a_failed_post_is_retried_only_where_it_failed(tmp_path, store):
    good, down = Channel(55), Channel(56, http_error(discord.HTTPException, 503))
    cog = make_cog(tmp_path, store, [guild(1, good), guild(2, down)])
    subscribe(cog, 1, 55)
    subscribe(cog, 2, 56)
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    await cog.post_pending(T0 + MIN)
    down.fail = None
    await cog.post_pending(T0 + 2 * MIN)
    check('the other server got it once', len(good.sent) == 1 and len(down.sent) == 1, (good.sent, down.sent))
    check('settled', store.pending(T0 + 2 * MIN) == [])


async def test_a_server_that_cannot_be_posted_to_does_not_hold_the_others(tmp_path, store):
    good, forbidden, category = Channel(55), Channel(56, http_error(discord.Forbidden, 403)), NS(id=57)
    cog = make_cog(tmp_path, store, [guild(1, forbidden), guild(2, category), guild(4, good)])
    for gid, cid in ((1, 56), (2, 57), (3, 58), (4, 55)):  # no permission, a category, a server the bot left, fine
        subscribe(cog, gid, cid)
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    check('the good one is posted', await cog.post_pending(T0 + MIN) == 1 and len(good.sent) == 1)
    check('and nothing is left to retry', store.pending(T0 + MIN) == [])


async def test_a_server_still_loading_is_waited_for(tmp_path, store):
    channel, guilds = Channel(55), [guild(1, unavailable=True)]
    cog = make_cog(tmp_path, store, guilds)
    subscribe(cog, 1, 55)
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    await cog.post_pending(T0 + MIN)
    guilds[0] = guild(1, channel)
    await cog.post_pending(T0 + 2 * MIN)
    check('posted once it loads', len(channel.sent) == 1)


async def test_scan_posts_then_completes_the_alert(tmp_path, store, monkeypatch):
    channel = Channel(55)
    cog = make_cog(tmp_path, store, [guild(1, channel)])
    subscribe(cog, 1, 55)
    lists = {'openrouter': OLD, 'openai': OLD}

    def source(key):
        async def fetch(session):
            if isinstance(lists[key], Exception):
                raise lists[key]
            return lists[key]
        real = SOURCES[key]
        return mw.Source(key, real.label, fetch, real.labs, real.credential, True)

    cog.sources = [source('openrouter'), source('openai')]
    await cog.scan(T0)
    check('first scan is silent', channel.sent == [])
    gpt = entry('openai/gpt-7', 'openai', name='GPT-7')
    lists['openrouter'], lists['openai'] = [*OLD, gpt], KeyError('bug in one adapter')
    await cog.scan(T0 + MIN)
    check('one broken source does not stop the scan', len(channel.sent) == 1 and 'OpenAI API' not in channel.sent[0].description)
    check('its error is recorded', store.status(1)[0]['openai']['error'] == 'erro inesperado')
    lists['openai'] = [*OLD, Entry('gpt-7', 'openai')]
    await cog.scan(T0 + 2 * MIN)
    check('no second message', len(channel.sent) == 1)
    check('the alert now lists both', channel.edited[0][0] == 1001 and 'OpenAI API, OpenRouter' in channel.edited[0][1].description, channel.edited)
    lists['openai'] = []
    await cog.scan(T0 + 3 * MIN)
    check('an empty list is a failure, not "no models"', store.status(1)[0]['openai']['error'] == 'lista vazia')
    lists['openai'] = SourceError('HTTP 500')
    await cog.scan(T0 + 4 * MIN)
    check('reported', store.status(1)[0]['openai']['error'] == 'HTTP 500')


async def test_a_deleted_alert_is_left_alone(tmp_path, store):
    channel = Channel(55)
    cog = make_cog(tmp_path, store, [guild(1, channel)])
    subscribe(cog, 1, 55)
    store.record({'openrouter': OLD, 'anthropic': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    await cog.post_pending(T0 + MIN)
    channel.fail = http_error(discord.NotFound, 404)
    touched = store.record({'anthropic': [*OLD, entry('claude-opus-5-6')]}, T0 + 2 * MIN)
    await cog._update_posts(touched, T0 + 2 * MIN)
    check('no edit, no new message', channel.edited == [] and len(channel.sent) == 1)
    channel.fail = None
    await cog._update_posts(touched, T0 + 30 * DAY)
    check('old alerts are not edited', channel.edited == [])


# --- /modelos -----------------------------------------------------------------

async def test_status_command(tmp_path, store, monkeypatch):
    server = guild(1, Channel(55), Channel(66))
    cog = make_cog(tmp_path, store, [server])
    check('off, and how to turn on', '/config servidor' in cog._destination(server))
    subscribe(cog, 1, 99)
    check('missing channel', '⚠️ Não encontro' in cog._destination(server))
    subscribe(cog, 1, 66)
    check('missing permission', 'Inserir Links' in cog._destination(server))
    subscribe(cog, 1, 55)
    check('ready', cog._destination(server) == 'Avisos em <#55>, filtro `major`.', cog._destination(server))

    cog.sources = [
        mw.Source('openrouter', 'OpenRouter', None, None), mw.Source('poe', 'Poe', None), mw.Source('vercel', 'Vercel', None, None),
        mw.Source('openai', 'OpenAI API', None, credential='MODEL_WATCH_OPENAI_KEY', ready=False),
    ]
    store.record({'openrouter': OLD, 'poe': 'HTTP 500'}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    sent = []

    async def respond(content=None, **kw):
        sent.append((content, kw))

    def interaction(manage):
        return NS(guild=server, user=NS(guild_permissions=NS(administrator=False, manage_guild=manage)), response=NS(send_message=respond))

    await cog.modelos.callback(cog, interaction(False))
    check('members are refused', 'Gerenciar Servidor' in sent[0][0] and sent[0][1] == {'ephemeral': True})
    await cog.modelos.callback(cog, interaction(True))
    embed = sent[1][1]['embed']
    for line in ('🟢 OpenRouter: 3 modelos', '🔴 Poe: HTTP 500', '⏳ Vercel', '🔑 OpenAI API: falta `MODEL_WATCH_OPENAI_KEY`'):
        check(line, line in embed.description, embed.description)
    check('latest finds, not the first scan', embed.fields[0].value == '• Claude Opus 5.6 (Anthropic), 21/12 09:10', embed.fields[0].value)
