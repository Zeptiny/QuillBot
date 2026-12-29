"""Model alerts: what counts as new, who is told, and alerts that survive failures."""

import datetime
from types import SimpleNamespace as NS

import aiohttp
import discord
import pytest

from cogs import model_watch as mw
from core.model_sources import SOURCES, Entry, Score, SourceError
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
    check('one alert', [m['key'] for m in models] == ['anthropic/claudeopus56'], models)
    check('with its details', models[0]['context'] == 1_000_000 and models[0]['released'] == '2026-12-21', models[0])
    store.finish(['anthropic/claudeopus56'])
    store.record({'openrouter': OLD}, T0 + 2 * MIN)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + 3 * MIN)
    check('a model that blinks out and back is not new', store.pending(T0 + 3 * MIN) == [])


def test_a_new_source_records_what_it_has_without_alerting(store):
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': OLD, 'openai': [entry('gpt-6-internal', 'openai')]}, T0 + MIN)
    check('key added later: silent', store.pending(T0 + MIN) == [])
    store.record({'openrouter': [*OLD, OPUS], 'anthropic': [entry('claude-opus-5-6')]}, T0 + 2 * MIN)
    check('but a known source still announces what both list', pending_ids(store, T0 + 2 * MIN) == ['anthropic/claudeopus56'])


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
    check('the next good read still finds the model', pending_ids(store, T0 + 2 * MIN) == ['anthropic/claudeopus56'])
    check('error cleared', store.status(5)[0]['openrouter']['error'] == '')
    store.record({'vercel': 'HTTP 500'}, T0)
    store.record({'vercel': OLD}, T0 + MIN)
    check('a source whose first read failed starts silent', pending_ids(store, T0 + 2 * MIN) == ['anthropic/claudeopus56'])


def test_old_models_a_source_only_now_lists_do_not_alert(store):
    store.record({'openrouter': OLD, 'vercel': OLD, 'huggingface': OLD}, T0)
    store.record({
        'vercel': [*OLD, entry('mistral/old-one', 'mistral', released=datetime.date(2024, 7, 1))],
        'huggingface': [*OLD, entry('Qwen/Qwen2-7B', 'qwen', listed=T0 - 400 * DAY)],
        # OpenRouter says when it added the model: old weights, but new there.
        'openrouter': [*OLD, entry('acme/late', 'acme', released=datetime.date(2026, 1, 1), listed=T0)],
    }, T0 + MIN)
    check('only the one just added', pending_ids(store, T0 + MIN) == ['acme/late'], pending_ids(store, T0 + MIN))


def test_only_some_sources_announce(store):
    store.record({s: OLD for s in ('openrouter', 'poe', 'bedrock', 'qwen')}, T0)
    store.record({
        'poe': [*OLD, entry('gpt-7', '')],
        'bedrock': [*OLD, entry('mistral/mistral-9', 'mistral'), entry('amazon/nova-9', 'amazon')],
        'qwen': [*OLD, entry('glm-9', 'z-ai')],
        'openrouter': OLD,
    }, T0 + MIN)
    check("a reseller, or a cloud hosting another lab's model, doesn't", pending_ids(store, T0 + MIN) == ['amazon/nova9'])
    store.record({'openrouter': [*OLD, entry('z-ai/glm-9', 'z-ai')]}, T0 + 2 * MIN)
    glm = next(m for m in store.pending(T0 + 2 * MIN) if m['key'] == 'z-ai/glm9')
    check('a catalog listing it later does', [r['source'] for r in glm['listings']] == ['openrouter', 'qwen'], glm)


def test_later_sources_fill_what_was_missing(store):
    store.record({'openai': OLD, 'openrouter': OLD}, T0)
    store.record({'openai': [*OLD, Entry('gpt-7', 'openai')], 'openrouter': OLD}, T0 + MIN)
    check('the API gives no name', store.pending(T0 + MIN)[0]['name'] == '')
    store.record(
        {'openrouter': [*OLD, entry('openai/gpt-7', 'openai', name='GPT-7', price_in=1.0, price_out=2.0)]}, T0 + 2 * MIN,
    )
    model = store.pending(T0 + 2 * MIN)[0]
    check('filled', model['name'] == 'GPT-7' and model['price_out'] == 2.0, model)


def test_unposted_alerts_are_given_up_after_a_day(store):
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    check('kept', len(store.pending(T0 + 0.9 * DAY)) == 1)
    check('dropped', store.pending(T0 + 2 * DAY) == [] and store.pending(T0 + MIN) == [])


def test_same_name_from_another_lab_is_another_model(store):
    theirs = entry('deepgram/nova-3', 'deepgram', kind='audio')
    store.record({'openrouter': [*OLD, theirs], 'poe': [entry('nova-3', '')]}, T0)
    store.record({'openrouter': [*OLD, theirs, entry('amazon/nova-3', 'amazon')]}, T0 + MIN)
    models = store.pending(T0 + MIN)
    check('announced under its own lab', [(m['key'], m['kind']) for m in models] == [('amazon/nova3', 'text')], models)
    check('a listing without a lab counts for both', [x['source'] for x in models[0]['listings']] == ['openrouter', 'poe'])


def test_a_launch_a_silent_read_recorded_is_announced_by_the_next_source(store):
    # The Anthropic key is added on launch day, before OpenRouter lists the model.
    opus = entry('claude-opus-5-6', released=T0.date())
    older = entry('claude-opus-5-1', released=datetime.date(2026, 3, 1))
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': OLD, 'anthropic': [opus, older]}, T0 + MIN)
    check('silent', store.pending(T0 + MIN) == [])
    late = entry('anthropic/claude-opus-5.1', released=datetime.date(2026, 3, 1), listed=T0 + 2 * MIN)
    store.record({'openrouter': [*OLD, OPUS, late]}, T0 + 2 * MIN)
    check('the launch only, not the older model', pending_ids(store, T0 + 2 * MIN) == ['anthropic/claudeopus56'])


def test_a_wrong_guess_about_the_kind_is_corrected_and_announced(store):
    store.record({'openrouter': OLD, 'openai': OLD}, T0)
    store.record({'openrouter': OLD, 'openai': [*OLD, Entry('gpt-audio-9', 'openai', kind='audio', guessed=True)]}, T0 + MIN)
    store.finish(['openai/gptaudio9'])  # nobody on the default filter wanted an audio model
    store.record({'openrouter': [*OLD, entry('openai/gpt-audio-9', 'openai')]}, T0 + 2 * MIN)
    models = store.pending(T0 + 2 * MIN)
    check('back to pending as what it is', [m['kind'] for m in models] == ['text'], models)
    store.finish(['openai/gptaudio9'])
    store.record({'openai': [*OLD, Entry('gpt-audio-9', 'openai', kind='audio', guessed=True)], 'openrouter': OLD}, T0 + 3 * MIN)
    check('a guess never overrides', store.pending(T0 + 3 * MIN) == [])


def test_broken_rows_from_an_api_can_be_stored(store):
    store.record({'openrouter': OLD}, T0)
    bad = entry('anthropic/claude-x', name='half an emoji \ud83d', description='\ud83d', url='https://openrouter.ai/\ud83d')
    store.record({'openrouter': [*OLD, bad]}, T0 + MIN)
    check('cleaned', store.pending(T0 + MIN)[0]['name'] == 'half an emoji', store.pending(T0 + MIN))


# --- Models only resellers list -------------------------------------------------

HOUR = datetime.timedelta(hours=1)


def resold(model_id, lab='openai', **over):
    return Entry(model_id, lab, guessed=True, **over)


def resellers_scan(store, new, now=T0 + MIN, **others):
    """A first scan, then one where Poe lists *new* as well."""
    store.record({'openrouter': OLD, 'poe': [resold('gpt-6.3')], 'venice': [resold('gpt-6.3'), resold('gpt-5-old')]}, T0)
    store.record({'openrouter': OLD, 'poe': [resold('gpt-6.3'), *new], **others}, now)


def test_a_reseller_only_model_is_unconfirmed_after_an_hour(store):
    resellers_scan(store, [resold('gpt-9')])
    check('held back at first', store.pending(T0 + MIN) == [])
    models = store.pending(T0 + MIN + HOUR)
    check('then pending', [(m['key'], m['lab'], m['confirmed']) for m in models] == [('/gpt9', 'openai', False)], models)
    check('and given up on after a day, like the others', store.pending(T0 + 2 * DAY) == [])


def test_what_is_not_worth_an_unconfirmed_alert(store):
    resellers_scan(store, [
        resold('openai/gpt-6.3-fast'), resold('gpt-6.3:batch'),  # OpenRouter lists gpt-6.3
        resold('gpt-5-old'),  # another reseller already had it
        resold('someone/Qwen9-9B-Uncensored-TEE', 'qwen'), resold('gpt-7-unrestricted'),
    ])
    check('nothing', store.pending(T0 + 2 * HOUR) == [], pending_ids(store, T0 + 2 * HOUR))
    store.record({'novita': [resold('gpt-10')]}, T0 + MIN)
    check("nor what a reseller's first read finds", store.pending(T0 + 2 * HOUR) == [])
    store.record({'poe': [resold('gpt-6.3'), resold('gpt-9'), resold('gpt-9-fast')]}, T0 + MIN)
    check('a new model and its speed tier are one', pending_ids(store, T0 + 2 * HOUR) == ['/gpt9'], pending_ids(store, T0 + 2 * HOUR))


def test_a_model_confirmed_within_the_hour_is_only_a_normal_alert(store):
    resellers_scan(store, [resold('gpt-9')])
    store.record({'openrouter': [*OLD, entry('openai/gpt-9', 'openai')]}, T0 + 2 * MIN)
    check('one alert', pending_ids(store, T0 + 2 * HOUR) == ['openai/gpt9'], pending_ids(store, T0 + 2 * HOUR))
    models = store.pending(T0 + 2 * HOUR)
    check('with the reseller on it', [x['source'] for x in models[0]['listings']] == ['openrouter', 'poe'], models)


def test_a_cloud_listing_another_labs_model_first_is_unconfirmed(store):
    store.record({'openrouter': OLD, 'vertex': OLD}, T0)
    store.record({'openrouter': OLD, 'vertex': [*OLD, entry('anthropic/claude-9')]}, T0 + MIN)
    check('unconfirmed', pending_ids(store, T0 + 2 * HOUR) == ['/claude9'], pending_ids(store, T0 + 2 * HOUR))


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


def model(key='anthropic/claudeopus56', **over):
    return {
        'key': key, 'lab': 'anthropic', 'kind': 'text', 'name': 'Claude Opus 5.6', 'description': 'For work.', 'context': 1_000_000,
        'price_in': 4.0, 'price_out': 20.0, 'released': '2026-12-21', 'first_seen': T0.isoformat(), 'confirmed': True, 'listings': [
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


def test_unconfirmed_alert_text():
    maybe = model('/gpt9', lab='openai', name='', description='', context=None, price_in=None, price_out=None, released=None,
                  confirmed=False, listings=[{'source': 'poe', 'model_id': 'gpt-9', 'url': ''}, {'source': 'venice', 'model_id': 'gpt-9', 'url': ''}])
    embed = mw.build_embed([maybe])
    check('says so', embed.title == '❔ Não confirmado OpenAI: gpt-9' and 'Nenhum catálogo' in embed.footer.text, embed.title)
    check('body', embed.description == '`gpt-9`\nTexto\nVisto em: Poe, Venice', embed.description)
    check('once confirmed', '✅ Confirmado depois' in mw.build_embed([{**maybe, 'confirmed': True}]).description)
    batches = mw.by_message([maybe, model(lab='openai')])
    check('never in the same message as confirmed ones', [len(b) for b in batches] == [1, 1], batches)


def test_text_from_an_api_cannot_break_the_message():
    evil = model(name='**x** [click](https://evil.example) @everyone', description='[free](https://evil.example)', listings=[
        {'source': 'openrouter', 'model_id': 'a/`b`', 'url': 'https://openrouter.ai/a) [x](https://evil.example'},
    ])
    embed = mw.build_embed([evil])
    text = embed.title + embed.description
    check('their links are escaped', '\\[click](' in embed.title and '\\[free](' in embed.description, text)
    check('unsafe url dropped, backticks removed', 'Disponível em: OpenRouter' in text and '`a/b`' in text, text)
    blank = mw.build_embed([model(name=Entry('x', '', ' \n ').name)])
    check('a blank name falls back to the ID', blank.title.endswith('claude-opus-5.6'), blank.title)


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

def http_error(kind, status, code=0):
    return kind(NS(status=status, reason='x'), {'code': code, 'message': 'x'})


class Channel:
    def __init__(self, cid, fail=None):
        self.id, self.fail, self.sent, self.edited, self.pinned = cid, fail, [], [], []
        self.files, self.replies, self.pin_fail = [], [], None
        self.mention = f'<#{cid}>'

    async def send(self, *, embed, allowed_mentions, file=None, reference=None):
        if self.fail:
            raise self.fail
        check('pings nobody', allowed_mentions.everyone is False and allowed_mentions.roles is False)
        self.sent.append(embed)
        self.files.append(file and file.fp.read())
        self.replies.append(reference)
        return NS(id=1000 + len(self.sent))

    def get_partial_message(self, message_id):
        async def edit(*, embed, attachments=()):
            if self.fail:
                raise self.fail
            self.edited.append((message_id, embed))

        async def pin():
            if self.fail or self.pin_fail:
                raise self.fail or self.pin_fail
            self.pinned.append(message_id)
        return NS(edit=edit, pin=pin, to_reference=lambda fail_if_not_exists: message_id)

    def permissions_for(self, member):
        return NS(view_channel=True, send_messages=True, embed_links=self.id != 66, send_messages_in_threads=True, attach_files=self.id != 57)


class Forum(discord.ForumChannel):
    """A forum that passes isinstance checks without a gateway; each post is a :class:`Channel`."""

    def __init__(self, cid, *tags, require_tag=False, moderator=False, **perms):
        self.id, self.moderator, self.posts, self.fail = cid, moderator, [], None
        self.perms = {'pin_messages': True, 'attach_files': True, 'send_messages_in_threads': True, **perms}
        self._available_tags = {}
        for i, name in enumerate(tags, start=1):
            tag = discord.ForumTag(name=name.removeprefix('mod:'), moderated=name.startswith('mod:'))
            tag.id = i
            self._available_tags[i] = tag
        self._flags = discord.ChannelFlags(require_tag=require_tag).value

    def permissions_for(self, member):
        return discord.Permissions(view_channel=True, send_messages=True, embed_links=True, manage_threads=self.moderator, **self.perms)

    async def create_thread(self, *, name, embed, applied_tags, auto_archive_duration, allowed_mentions):
        if self.fail:
            raise self.fail
        if self.flags.require_tag and not applied_tags:
            raise http_error(discord.HTTPException, 400, 40067)
        check('pings nobody', allowed_mentions.everyone is False and allowed_mentions.roles is False)
        check('stays open while it can be edited', auto_archive_duration == 10080)
        check('a title Discord takes', 0 < len(name) <= 100, name)
        thread = Channel(self.id * 100 + len(self.posts) + 1)
        self.posts.append(NS(name=name, embed=embed, tags=[t.name for t in applied_tags], thread=thread))
        return NS(thread=thread, message=NS(id=thread.id))


def guild(gid, *channels, archived=()):
    async def fetch_channel(cid):
        for x in archived:
            if x.id == cid:
                return x
        raise http_error(discord.NotFound, 404)

    return NS(id=gid, me=NS(), fetch_channel=fetch_channel, get_channel_or_thread=lambda c: next((x for x in channels if x.id == c), None))


def make_cog(tmp_path, store, guilds, **modes):
    settings = SettingsStore(str(tmp_path / 's.db'))
    settings.load()
    cog = mw.ModelWatch.__new__(mw.ModelWatch)
    cog.bot = NS(
        get_guild=lambda gid: next((g for g in guilds if g.id == gid), None),
        get_partial_messageable=lambda cid, guild_id: messageable(guilds, cid),
    )
    cog.settings, cog.store, cog._errors, cog._post_errors, cog.session = settings, store, {}, {}, None
    cog._score_errors, cog._pin_errors, cog._read_at = {}, set(), {}
    cog.sources = [SOURCES['openrouter'], SOURCES['openai']]
    return cog


def messageable(guilds, cid):
    """The channel or forum post *cid*; one that is gone fails with a 404 when used, as in discord.py."""
    channels = [g.get_channel_or_thread(c) for g in guilds for c in (55, 56, 57)]
    posts = [p.thread for c in channels if isinstance(c, Forum) for p in c.posts]
    found = next((c for c in [*channels, *posts] if c is not None and c.id == cid), None)
    return found or Channel(cid, http_error(discord.NotFound, 404))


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


def found_one(store, *more):
    store.record({'openrouter': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS, *more]}, T0 + MIN)


@pytest.mark.parametrize('error', [
    http_error(discord.HTTPException, 503), http_error(discord.Forbidden, 403),
    aiohttp.ClientConnectionError('reset'), TimeoutError(), OSError('no route'),
])
async def test_a_failed_post_is_retried_only_where_it_failed(tmp_path, store, error):
    down, good = Channel(55, error), Channel(56)
    cog = make_cog(tmp_path, store, [guild(1, down), guild(2, good)])
    subscribe(cog, 1, 55)
    subscribe(cog, 2, 56)
    found_one(store)
    check('the next server still gets it', await cog.post_pending(T0 + MIN) == 1 and len(good.sent) == 1)
    down.fail = None
    await cog.post_pending(T0 + 2 * MIN)
    check('retried only where it failed', len(good.sent) == 1 and len(down.sent) == 1, (good.sent, down.sent))
    check('settled', store.pending(T0 + 2 * MIN) == [])


async def test_a_channel_that_is_missing_can_be_fixed_within_a_day(tmp_path, store):
    good, category = Channel(55), NS(id=57)
    cog = make_cog(tmp_path, store, [guild(1, good, category)])
    subscribe(cog, 1, 57)  # a category: nowhere to post
    subscribe(cog, 9, 58)  # a server the bot left
    found_one(store)
    check('nothing sent', await cog.post_pending(T0 + MIN) == 0 and len(store.pending(T0 + MIN)) == 1)
    subscribe(cog, 1, 55)
    check('sent once the channel is right', await cog.post_pending(T0 + 2 * MIN) == 1)
    check('a server the bot left holds nothing back', store.pending(T0 + 2 * MIN) == [])


async def test_an_archived_thread_still_gets_alerts(tmp_path, store):
    thread = Channel(55)
    cog = make_cog(tmp_path, store, [guild(1, archived=[thread])])
    subscribe(cog, 1, 55)
    found_one(store)
    check('fetched', await cog.post_pending(T0 + MIN) == 1 and len(thread.sent) == 1)


async def test_an_alert_discord_refuses_does_not_hold_the_next_ones(tmp_path, store):
    channel = Channel(55)
    cog = make_cog(tmp_path, store, [guild(1, channel)])
    subscribe(cog, 1, 55)
    found_one(store, entry('openai/gpt-7', 'openai'))
    send = channel.send

    async def picky(*, embed, allowed_mentions):
        if 'Anthropic' in embed.title:
            raise http_error(discord.HTTPException, 400)
        return await send(embed=embed, allowed_mentions=allowed_mentions)

    channel.send = picky
    await cog.post_pending(T0 + MIN)
    check('the other lab is posted', [e.title for e in channel.sent] == ['🆕 OpenAI: gpt-7'], channel.sent)
    check('the invalid one is not tried forever', store.pending(T0 + MIN) == [])


async def test_one_bad_setting_does_not_stop_the_other_servers(tmp_path, store):
    cog = make_cog(tmp_path, store, [])
    subscribe(cog, 1, '²')
    subscribe(cog, 2, '')
    subscribe(cog, 3, 55)
    check('skipped', cog.subscribers() == [(3, 55, 'major')], cog.subscribers())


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


async def test_edits_are_retried_until_done_or_impossible(tmp_path, store):
    channel = Channel(55)
    cog = make_cog(tmp_path, store, [guild(1, channel)])
    subscribe(cog, 1, 55)
    store.record({'openrouter': OLD, 'anthropic': OLD, 'poe': [entry('x', '')]}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    await cog.post_pending(T0 + MIN)
    store.record({'anthropic': [*OLD, entry('claude-opus-5-6')]}, T0 + 2 * MIN)
    channel.fail = http_error(discord.HTTPException, 503)
    await cog.update_posts(T0 + 2 * MIN)
    channel.fail = None
    await cog.update_posts(T0 + 3 * MIN)
    check('done on the next scan', len(channel.edited) == 1 and 'Anthropic API' in channel.edited[0][1].description, channel.edited)
    await cog.update_posts(T0 + 4 * MIN)
    check('and only once', len(channel.edited) == 1)

    store.record({'poe': [entry('x', ''), entry('claude-opus-5.6', '')]}, T0 + 5 * MIN)
    channel.fail = http_error(discord.NotFound, 404)
    await cog.update_posts(T0 + 5 * MIN)
    check('a deleted alert is let go', store.outdated_posts(T0 + 5 * MIN) == [] and len(channel.sent) == 1)
    channel.fail = None
    store.record({'kilo': [entry('claude-opus-5.6', '')]}, T0 + 30 * DAY)
    check('old alerts are not edited', store.outdated_posts(T0 + 30 * DAY) == [])


async def test_unconfirmed_alerts_are_opt_in_and_marked_when_confirmed(tmp_path, store):
    quiet, curious = Channel(55), Channel(56)
    cog = make_cog(tmp_path, store, [guild(1, quiet), guild(2, curious)])
    subscribe(cog, 1, 55)
    subscribe(cog, 2, 56)
    cog.settings.write(2, 0, 'model_alerts_unconfirmed', 'true')
    resellers_scan(store, [resold('gpt-9'), resold('gpt-image-9', kind='image')])
    await cog.post_pending(T0 + 2 * HOUR)
    check('only who asked, and by their filter', quiet.sent == [] and [e.title for e in curious.sent] == ['❔ Não confirmado OpenAI: gpt-9'],
          [e.title for e in curious.sent])
    store.record({'openrouter': [*OLD, entry('openai/gpt-9', 'openai', name='GPT-9')]}, T0 + 3 * HOUR)
    await cog.post_pending(T0 + 3 * HOUR)
    await cog.update_posts(T0 + 3 * HOUR)
    check('everyone gets the normal alert', [c.sent[-1].title for c in (quiet, curious)] == ['🆕 OpenAI: GPT-9'] * 2)
    check('and the first message is marked', [m for m, _ in curious.edited] == [1001] and '✅' in curious.edited[0][1].description, curious.edited)


# --- Forums -------------------------------------------------------------------

async def test_in_a_forum_each_alert_is_a_post_that_is_kept_up_to_date(tmp_path, store):
    forum = Forum(55, 'Anthropic', 'texto', 'OpenAI', '🔥')
    cog = make_cog(tmp_path, store, [guild(1, forum)])
    subscribe(cog, 1, 55)
    store.record({'openrouter': OLD, 'anthropic': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS, entry('openai/gpt-7', 'openai')]}, T0 + MIN)
    check('one post per lab', await cog.post_pending(T0 + MIN) == 2)
    check('titles', [p.name for p in forum.posts] == ['Anthropic: Claude Opus 5.6', 'OpenAI: gpt-7'], forum.posts)
    check('the tags that fit', [p.tags for p in forum.posts] == [['Anthropic', 'texto'], ['OpenAI', 'texto']], forum.posts)
    check('the alert itself', 'US$ 4 entrada' in forum.posts[0].embed.description)
    check('not again', await cog.post_pending(T0 + 2 * MIN) == 0 and len(forum.posts) == 2)

    store.record({'anthropic': [*OLD, entry('claude-opus-5-6')]}, T0 + 2 * MIN)
    await cog.update_posts(T0 + 2 * MIN)
    opus, gpt = (p.thread for p in forum.posts)
    check('edited in its own post', [m for m, _ in opus.edited] == [opus.id] and gpt.edited == [], opus.edited)
    check('with the new source', 'Anthropic API' in opus.edited[0][1].description)


async def test_a_deleted_forum_post_is_let_go(tmp_path, store):
    forum = Forum(55)
    cog = make_cog(tmp_path, store, [guild(1, forum)])
    subscribe(cog, 1, 55)
    store.record({'openrouter': OLD, 'anthropic': OLD}, T0)
    store.record({'openrouter': [*OLD, OPUS]}, T0 + MIN)
    await cog.post_pending(T0 + MIN)
    forum.posts.clear()
    store.record({'anthropic': [*OLD, entry('claude-opus-5-6')]}, T0 + 2 * MIN)
    check('there is something to edit', len(store.outdated_posts(T0 + 2 * MIN)) == 1)
    await cog.update_posts(T0 + 2 * MIN)
    check('not looked for on every scan', store.outdated_posts(T0 + 2 * MIN) == [] and forum.posts == [])


async def test_a_post_without_the_tag_the_forum_requires_waits_for_it(tmp_path, store):
    forum = Forum(55, 'OpenAI', require_tag=True)
    cog = make_cog(tmp_path, store, [guild(1, forum)])
    subscribe(cog, 1, 55)
    found_one(store, entry('openai/gpt-7', 'openai'))
    await cog.post_pending(T0 + MIN)
    check('the others are posted', [p.name for p in forum.posts] == ['OpenAI: gpt-7'], forum.posts)
    check('and it is not lost', 'anthropic/claudeopus56' in pending_ids(store, T0 + MIN), pending_ids(store, T0 + MIN))
    forum._available_tags = Forum(55, 'Texto')._available_tags
    await cog.post_pending(T0 + 2 * MIN)
    check('posted once there is a tag', [p.name for p in forum.posts[1:]] == ['Anthropic: Claude Opus 5.6'], forum.posts)
    check('settled', store.pending(T0 + 2 * MIN) == [])


@pytest.mark.parametrize('error, kept', [
    (http_error(discord.HTTPException, 400, 160006), True),  # too many active threads
    (http_error(discord.Forbidden, 403), True),
    (http_error(discord.HTTPException, 400, 50035), False),  # invalid
])
async def test_what_a_forum_refuses(tmp_path, store, error, kept):
    forum = Forum(55)
    forum.fail = error
    cog = make_cog(tmp_path, store, [guild(1, forum)])
    subscribe(cog, 1, 55)
    found_one(store)
    await cog.post_pending(T0 + MIN)
    check('retried only if it can work later', bool(store.pending(T0 + MIN)) == kept)


def test_post_titles():
    check('plain text, not markdown', mw.post_title([model(name='gpt_7*x')]) == 'Anthropic: gpt_7*x', mw.post_title([model(name='gpt_7*x')]))
    check('several', mw.post_title([model(name='Opus'), model(name='Sonnet')]) == 'Anthropic: Opus, Sonnet')
    many = mw.post_title([model(name=f'Claude Model {i}') for i in range(8)])
    check('says how many are left', len(many) <= 100 and many.endswith('Claude Model 4 e mais 3'), many)
    for models in ([model(name='N' * 300)], [model(name='N' * 300), model(name='x')], [model(name='N' * 80), model(name='M' * 80)]):
        title = mw.post_title(models)
        check('always fits', len(title) <= 100 and title.endswith('e mais 1') == (len(models) > 1), title)
    maybe = mw.post_title([model('/gpt9', lab='openai', name='gpt-9')])
    check('unconfirmed is marked', maybe == '❔ OpenAI: gpt-9', maybe)


def test_post_tags():
    def tags(forum, *models):
        return [t.name for t in mw.post_tags(forum, list(models), NS())]

    check('symbols and case do not matter', tags(Forum(55, '🧠 anthropic', 'TEXTO'), model()) == ['🧠 anthropic', 'TEXTO'])
    for name in ('Alibaba', 'Qwen', 'Alibaba (Qwen)'):
        check(name, tags(Forum(55, name), model(lab='qwen')) == [name])
    check('accents', tags(Forum(55, 'audio'), model(kind='audio')) == ['audio'])
    check('an emoji alone names nothing', tags(Forum(55, '🔥'), model(lab='qwen')) == [])
    check('unconfirmed', tags(Forum(55, 'Não confirmado'), model('/x')) == ['Não confirmado'])
    check('confirmed', tags(Forum(55, 'Não confirmado'), model()) == [])
    check('moderated tags only for who can use them',
          (tags(Forum(55, 'mod:Texto'), model()), tags(Forum(55, 'mod:Texto', moderator=True), model())) == ([], ['Texto']))
    kinds = ('Texto', 'Tempo real', 'Imagem', 'Vídeo', 'Áudio', 'Embedding')
    batch = [model(kind=k) for k in ('text', 'realtime', 'image', 'video', 'audio', 'embedding')]
    check('at most 5', len(tags(Forum(55, 'Anthropic', *kinds), *batch)) == 5)


async def test_status_of_a_forum(tmp_path, store):
    async def destination(forum, mode='major'):
        server = guild(1, forum)
        cog = make_cog(tmp_path, store, [server])
        subscribe(cog, 1, 55, mode)
        return await cog._destination(server)

    check('ready', await destination(Forum(55)) == 'Um post por aviso em <#55>, filtro `major`.', await destination(Forum(55)))
    warning = await destination(Forum(55, 'Anthropic', require_tag=True))
    check('a required tag some alerts lack', 'exige uma tag' in warning and '`Texto`, `Tempo real`)' in warning, warning)
    check('kinds cover it', 'Um post' in await destination(Forum(55, 'Texto', 'Tempo real', require_tag=True)))
    labs = [mw.lab_label(lab) for lab in mw.MAJOR_LABS]
    check('so do the labs', 'Um post' in await destination(Forum(55, *labs, require_tag=True)))
    check('but not with any lab', 'exige uma tag' in await destination(Forum(55, *labs, 'Outros', require_tag=True), 'all'))


# --- Artificial Analysis and pins -----------------------------------------------

def score(name, effort='', intelligence=60.0, **over):
    return Score(**{
        'id': f'{name} {effort}', 'name': name, 'effort': effort, 'url': 'https://artificialanalysis.ai/models/x',
        'intelligence': intelligence, 'cost': 1.62, 'speed': 118.0, 'areas': {'legal': 40.0}, 'version': 5.1, **over,
    })


def scored(name, lab, *scores, **over):
    """A model as Artificial Analysis lists it."""
    model_id = name.replace(' ', '-')
    return Entry(
        f'{lab}/{model_id}', lab, name, guessed=True, url='https://artificialanalysis.ai/models/x',
        also=(model_id.lower(), f'{model_id}-it'), scores=scores, **over,
    )


GPT = scored('GPT-6.3', 'openai', score('GPT-6.3', intelligence=61.0))
OPUS_NEW = scored('Claude Opus 5.6', 'anthropic', score('Claude Opus 5.6', intelligence=None))
OPUS_HIGH = scored('Claude Opus 5.6', 'anthropic', score('Claude Opus 5.6', 'high', 62.4))
OPUS_ALL = scored(
    'Claude Opus 5.6', 'anthropic', score('Claude Opus 5.6', 'high', 62.4), score('Claude Opus 5.6', 'max', 65.0),
)


def test_artificial_analysis_can_announce_a_model_first(store):
    store.record({'openrouter': OLD, 'artificial_analysis': [GPT]}, T0)
    store.record({'artificial_analysis': [GPT, OPUS_NEW]}, T0 + MIN)
    models = store.pending(T0 + MIN)
    check('new', [m['key'] for m in models] == ['anthropic/claudeopus56'], models)
    text = mw.describe(models[0], 2000)
    check('listed there, available nowhere', 'Listado em: [Artificial Analysis](' in text and 'Disponível' not in text, text)
    check('its name is no API ID', '`' not in text, text)
    store.finish([models[0]['key']])
    store.record({'openrouter': [*OLD, OPUS]}, T0 + 2 * MIN)
    check('one alert', store.pending(T0 + 2 * MIN) == [])
    text = mw.describe(store.status(1)[1][0], 2000)
    check('then available', 'Disponível em: [OpenRouter]' in text and 'Artificial' not in text and '`anthropic/' in text, text)


def test_artificial_analysis_names_are_matched_to_known_models(store):
    gemma, inkling = entry('google/gemma-4-31b-it', 'google'), entry('thinkingmachines/inkling', 'thinkingmachines')
    store.record({'openrouter': [*OLD, gemma, inkling], 'artificial_analysis': [GPT]}, T0)
    store.record({'artificial_analysis': [
        GPT, scored('Gemma 4 31B', 'google', score('Gemma 4 31B')), scored('Inkling', 'tml', score('Inkling')),
    ]}, T0 + MIN)
    check('neither is new', store.pending(T0 + MIN) == [])
    check('scores go to the known model', store.scores().keys() == {'openai/gpt63', 'google/gemma431bit', 'thinkingmachines/inkling'},
          store.scores())


async def test_scores_follow_the_alert_in_its_forum_post(tmp_path, store):
    forum = Forum(55)
    cog = make_cog(tmp_path, store, [guild(1, forum)])
    subscribe(cog, 1, 55)
    store.record({'openrouter': OLD, 'artificial_analysis': [GPT]}, T0)
    store.record({'openrouter': [*OLD, OPUS], 'artificial_analysis': [GPT, OPUS_NEW]}, T0 + MIN)
    await cog.post_pending(T0 + MIN)
    await cog.post_scores(T0 + MIN)
    await cog.pin_posts()
    post = forum.posts[0].thread
    check('listed without scores: nothing to say', post.sent == [])
    check('the alert is pinned', post.pinned == [post.id])

    store.record({'artificial_analysis': [GPT, OPUS_HIGH]}, T0 + DAY)
    await cog.post_scores(T0 + DAY)
    await cog.post_scores(T0 + DAY + MIN)
    await cog.pin_posts()
    check('posted once, in the same post', len(post.sent) == 1 and len(forum.posts) == 1)
    embed = post.sent[0]
    for part in ('Index **62**, 1º de 2 modelos', 'US$ 1,62 por tarefa', '118 tokens/s'):
        check(part, part in embed.description, embed.description)
    check('credits the source', 'artificialanalysis.ai' in embed.footer.text and 'v5.1' in embed.footer.text, embed.footer.text)
    check('with the chart', post.files[0].startswith(b'\x89PNG') and embed.image.url == 'attachment://scores.png')
    check('pinned too, and nothing twice', post.pinned == [post.id, 1001], post.pinned)

    store.record({'artificial_analysis': [GPT, OPUS_ALL]}, T0 + 2 * DAY)
    await cog.post_scores(T0 + 2 * DAY)
    check('another effort is an edit', len(post.sent) == 1 and [m for m, _ in post.edited] == [1001], post.edited)
    check('which lists both', 'max 65 · high 62' in post.edited[0][1].description, post.edited[0][1].description)
    store.record({'artificial_analysis': [GPT, OPUS_HIGH]}, T0 + 9 * DAY)
    await cog.post_scores(T0 + 9 * DAY)
    check('only for a week', len(post.edited) == 1)


async def test_scores_go_only_where_the_model_was_announced(tmp_path, store):
    a, b, c = Channel(55), Channel(56), Channel(57)
    cog = make_cog(tmp_path, store, [guild(1, a), guild(2, b), guild(3, c)])
    subscribe(cog, 1, 55)
    subscribe(cog, 3, 57)
    found_one(store)
    await cog.post_pending(T0 + MIN)
    subscribe(cog, 2, 56)
    subscribe(cog, 3, 57, 'off')
    store.record({'artificial_analysis': [GPT, OPUS_HIGH]}, T0 + DAY)
    a.fail = http_error(discord.Forbidden, 403, 50013)
    await cog.post_scores(T0 + DAY)
    a.fail = None
    await cog.post_scores(T0 + DAY + MIN)
    check('after a refusal, as a reply to the alert', len(a.sent) == 2 and a.replies == [None, 1001], a.replies)
    check('not to who joined later or left', b.sent == [] and len(c.sent) == 1)
    check('nothing is pinned outside forums', store.pins() == [])


async def test_scores_are_not_waited_for_or_retried_forever(tmp_path, store):
    channel = Channel(55)
    cog = make_cog(tmp_path, store, [guild(1, channel)])
    subscribe(cog, 1, 55)
    found_one(store)
    await cog.post_pending(T0 + MIN)
    store.record({'artificial_analysis': [GPT, OPUS_HIGH]}, T0 + DAY)
    check('late', store.score_posts(store.scores(), T0 + 40 * DAY) == [])
    channel.fail = http_error(discord.NotFound, 404)
    await cog.post_scores(T0 + DAY)
    check('gone', store.score_posts(store.scores(), T0 + DAY + MIN) == [])


async def test_pins_wait_for_the_permission(tmp_path, store):
    forum = Forum(55)
    cog = make_cog(tmp_path, store, [guild(1, forum)])
    subscribe(cog, 1, 55)
    found_one(store, entry('openai/gpt-7', 'openai'))
    await cog.post_pending(T0 + MIN)
    first, second = (p.thread for p in forum.posts)
    first.pin_fail = http_error(discord.Forbidden, 403, 50013)
    await cog.pin_posts()
    check('one refusal is enough to know', second.pinned == [] and len(store.pins()) == 2)
    first.pin_fail = None
    await cog.pin_posts()
    check('both, later', (first.pinned, second.pinned) == ([first.id], [second.id]) and store.pins() == [])

    store.mark_posted(1, 5599, 5599, ['openai/gpt63'], T0 + MIN)
    await cog.pin_posts()
    check('a deleted post is let go', store.pins() == [])


def test_alerts_from_before_the_pins_are_pinned(store):
    store.mark_posted(1, 5501, 5501, ['anthropic/a', 'anthropic/b'], T0)
    store.mark_posted(2, 77, 1001, ['anthropic/a'], T0)
    con = store._connect()
    con.executescript('DROP TABLE pins; DROP TABLE scores; DROP TABLE score_posts;')
    con.close()
    store.ensure()
    check('those in a forum', store.pins() == [(1, 5501, 5501)], store.pins())
    store.mark_pinned(5501, 5501)
    store.ensure()
    check('only at the upgrade', store.pins() == [])


async def test_a_source_with_a_quota_is_read_less_often(tmp_path, store):
    cog = make_cog(tmp_path, store, [])
    reads = []

    async def fetch(session):
        reads.append(1)
        raise SourceError('HTTP 429')
    cog.sources = [mw.Source('artificial_analysis', 'AA', fetch, None, every=datetime.timedelta(hours=1))]
    for i in range(12):  # every 10 minutes, 0 to 110
        await cog.scan(T0 + i * MIN)
    check('once an hour, failures included', len(reads) == 2, reads)
    check('its error stays visible', store.status(1)[0]['artificial_analysis']['error'] == 'HTTP 429')


async def test_status_warns_about_scores_and_pins(tmp_path, store):
    async def destination(forum, *sources):
        server = guild(1, forum)
        cog = make_cog(tmp_path, store, [server])
        cog.sources = list(sources)
        subscribe(cog, 1, 55)
        return await cog._destination(server)

    aa = mw.Source('artificial_analysis', 'AA', None, None)
    check('all set', '⚠️' not in await destination(Forum(55), aa))
    check('pins', 'Fixar Mensagens' in await destination(Forum(55, pin_messages=False)))
    text = await destination(Forum(55, attach_files=False, send_messages_in_threads=False), aa)
    check('scores', 'Sem Anexar Arquivos e Enviar Mensagens em Tópicos' in text, text)
    check('only if they are on', '⚠️' not in await destination(Forum(55, attach_files=False)))


# --- /modelos -----------------------------------------------------------------

async def test_status_command(tmp_path, store, monkeypatch):
    server = guild(1, Channel(55), Channel(66))
    cog = make_cog(tmp_path, store, [server])
    check('off, and how to turn on', '/config servidor' in await cog._destination(server))
    subscribe(cog, 1, 99)
    check('missing channel', '⚠️ Não encontro' in await cog._destination(server))
    subscribe(cog, 1, 66)
    check('missing permission', 'Inserir Links' in await cog._destination(server))
    subscribe(cog, 1, 55)
    check('ready', await cog._destination(server) == 'Avisos em <#55>, filtro `major`.', await cog._destination(server))
    cog.settings.write(1, 0, 'model_alerts_unconfirmed', 'true')
    check('says it includes unconfirmed ones', 'modelos não confirmados' in await cog._destination(server))
    cog.settings.write(1, 0, 'model_alerts_unconfirmed', None)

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
    store.record({'poe': [resold('x')]}, T0 + MIN)
    store.record({'poe': [resold('x'), resold('gpt-9')]}, T0 + 2 * MIN)
    check('unconfirmed ones only for who asked', len(store.status(5)[1]) == 1 and len(store.status(5, True)[1]) == 2)
    check('latest finds, not the first scan', embed.fields[0].value == '• Claude Opus 5.6 (Anthropic), 21/12 09:10', embed.fields[0].value)
