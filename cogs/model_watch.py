"""Model alerts: a message in a channel when a new AI model shows up in the providers' APIs.

Every ``MODEL_WATCH_INTERVAL_MINUTES`` the bot reads each source's model list
(``core/model_sources.py``), compares it with what it saw before and posts
what is new, one message per lab. No LLM call and no announcement page is
involved: a model is new when an API starts listing it.

- The first read of a source only records it, and so does the first one after
  a week without it: otherwise every model it has would be "new". A launch
  caught in such a read is still announced once another source lists it.
- A model listed by several sources is one alert. Sources that list it later
  are added by editing that message, for a few days.
- A model that only resellers list is unconfirmed: servers that turn on
  ``model_alerts_unconfirmed`` are told, once it stays that way for an hour.
  If a catalog or its lab lists it later, it gets a normal alert.
- Nothing is read until a server sets ``model_alerts_channel`` with
  ``/config servidor``; ``model_alerts`` says which models it wants.
- When that channel is a forum, each alert is a post of its own, with the
  forum's tags that name its lab or kind. What the bot posts there is pinned.
- When Artificial Analysis publishes the scores of a model that was announced,
  they are posted with a chart (``core/model_scores.py``) under its alert.
- What is left to post or edit is in the database, so a restart, an outage or
  a missing permission delays an alert instead of losing it.

``/modelos`` shows admins the state of each source and the latest finds.
"""

from __future__ import annotations

import asyncio
import datetime
import io
import json
import logging
import os
import re
import sqlite3
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import discord
from discord import app_commands
from discord.ext import commands

from config import (
    BR_TZ,
    MODEL_WATCH_DB_PATH,
    MODEL_WATCH_ENABLED,
    MODEL_WATCH_INTERVAL_MINUTES,
    MODEL_WATCH_SOURCES,
)
from core.model_scores import best, money, rank, render_chart, rivals
from core.model_sources import (
    KINDS,
    MAJOR_LABS,
    SOURCES,
    Entry,
    Score,
    Source,
    SourceError,
    canonical,
    is_variation,
    lab_label,
)

logger = logging.getLogger(__name__)

UTC = datetime.timezone.utc
_TICK_SECONDS = 60
_REQUEST_SECONDS = 30
_SOURCE_SECONDS = 120  # a whole source, every page included
_NO_PING = discord.AllowedMentions.none()

# A source unread for this long is recorded again without alerts, like the first time.
_RESYNC_AFTER = datetime.timedelta(days=7)
# So is one where this much is suddenly new: it changed its IDs, or opened a whole catalog to the key.
_FLOOD_MODELS, _FLOOD_SHARE = 20, 0.25
# A row dated before this is an old model the source only now listed, not a launch.
_MAX_AGE = datetime.timedelta(days=45)
_JUST_OUT = datetime.timedelta(days=3)  # how recent a launch a silent read recorded can still be announced
# Resellers often list a launch minutes before the catalogs: time for those to confirm it.
_UNCONFIRMED_WAIT = datetime.timedelta(hours=1)
_PENDING_FOR = datetime.timedelta(hours=24)  # how long an alert that can't be posted is retried
_EDIT_FOR = datetime.timedelta(days=7)  # how long new sources are added to a posted alert, and scores to theirs
_SCORES_FOR = datetime.timedelta(days=30)  # how long after an alert its models' scores are waited for

# Discord allows 6000 characters per embed: 8 models of up to 700 leave room for the title.
_MODELS_PER_MESSAGE = 8
_FIELD_NAME, _FIELD_VALUE = 100, 600
_POST_TITLE = 100  # Discord's limit for a forum post's title
_POST_TAGS = 5  # and for its tags
_POST_ARCHIVE_MINUTES = 10080  # an archived post can't be edited: the longest there is, same as _EDIT_FOR
# Discord refuses these with a 400 too, but the server can fix them: a tag is required, too many active threads.
_FIXABLE_CODES = frozenset({40067, 160006})
_MISSING_PERMISSIONS = 50013

_MAJOR_KINDS = {
    'major': frozenset({'text', 'realtime'}),
    'major_media': frozenset(KINDS) - {'other'},
}
# What sending can raise: discord.py lets connection errors (OSError covers timeouts) through.
_SEND_ERRORS = (discord.HTTPException, aiohttp.ClientError, OSError)
_SAFE_URL_RE = re.compile(r'https://[\w./:@~%-]+')
_CHART_FILE = 'scores.png'


def _now() -> datetime.datetime:
    return datetime.datetime.now(UTC)


def _iso(when: datetime.datetime) -> str:
    """UTC with a fixed width, so stored times compare as text."""
    return when.astimezone(UTC).isoformat(timespec='seconds')


def _can_manage(member: Any) -> bool:
    perms = getattr(member, 'guild_permissions', None)
    return bool(perms and (perms.administrator or perms.manage_guild))


def wants(mode: str, model: dict) -> bool:
    """Whether a server whose ``model_alerts`` is *mode* is told about *model*."""
    if mode == 'all':
        return True
    return model['lab'] in MAJOR_LABS and model['kind'] in _MAJOR_KINDS.get(mode, ())


def _name(key: str) -> str:
    """A model's key without its lab: ``/canonical name``, itself the key of an unconfirmed model."""
    return key[key.index('/'):]


def is_unconfirmed(model: dict) -> bool:
    """Whether *model* was found only in sources that can't announce it."""
    return model['key'].startswith('/')


def _is_old(entry: Entry, now: datetime.datetime) -> bool:
    if entry.listed is not None:
        return now - entry.listed > _MAX_AGE
    return entry.released is not None and now.date() - entry.released > _MAX_AGE


def _is_launch(model: dict, entry: Entry, now: datetime.datetime) -> bool:
    """Whether everything known about the date of *model* says it came out in the last days."""
    dates = [d for d in (_day(model['released']), entry.released) if d]
    if not dates and entry.listed is not None:
        dates = [entry.listed.date()]
    return bool(dates) and now.date() - min(dates) <= _JUST_OUT


def _day(iso: str | None) -> datetime.date | None:
    return datetime.date.fromisoformat(iso) if iso else None


@dataclass
class ScorePost:
    """A message with scores to be sent, or edited because there are more of them."""

    guild_id: int
    channel_id: int
    alert_id: int  # the message that announced the models
    message_id: int | None  # None = not sent yet
    shown: dict[str, str] = field(default_factory=dict)  # each model → what of its scores this version shows

    @property
    def in_forum(self) -> bool:
        return _opens_post(self.channel_id, self.alert_id)


def _opens_post(channel_id: int, message_id: int) -> bool:
    """Whether a message opened a forum post: Discord gives both the same ID."""
    return channel_id == message_id


def _fingerprint(scores: list[Score]) -> str:
    """Changes when there is something new to show about a model, not with every decimal."""
    return ' '.join(sorted(
        f'{s.id}:{s.intelligence:.0f}:{s.cost is not None:d}{s.speed is not None:d}{len(s.areas)}'
        for s in scores if s.intelligence is not None
    ))


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class ModelStore:
    """SQLite: what each source lists, the models found and where they were posted."""

    def __init__(self, path: str):
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        return con

    def ensure(self) -> None:
        os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        con = self._connect()
        try:
            had_pins = con.execute("SELECT 1 FROM sqlite_master WHERE name='pins'").fetchone()
            con.executescript("""
                CREATE TABLE IF NOT EXISTS sources (
                    source TEXT PRIMARY KEY,
                    last_ok TEXT,
                    error TEXT NOT NULL DEFAULT '',
                    models INTEGER NOT NULL DEFAULT 0
                );
                -- key: "lab/canonical name", or "/canonical name" in a source that can't
                -- announce the model and so only says where it is available. In `models`
                -- and `posts`, "/canonical name" is a model only such sources list.
                CREATE TABLE IF NOT EXISTS listings (
                    source TEXT NOT NULL,
                    key TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (source, key)
                );
                CREATE INDEX IF NOT EXISTS idx_listings_key ON listings(key);
                -- status: known (recorded without an alert), pending (to be posted), done
                CREATE TABLE IF NOT EXISTS models (
                    key TEXT PRIMARY KEY,
                    lab TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    guessed INTEGER NOT NULL,
                    name TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    context INTEGER,
                    price_in REAL,
                    price_out REAL,
                    released TEXT,
                    first_seen TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pending_since TEXT
                );
                CREATE TABLE IF NOT EXISTS posts (
                    guild_id INTEGER NOT NULL,
                    key TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    posted_at TEXT NOT NULL,
                    outdated INTEGER NOT NULL DEFAULT 0,  -- more sources list the model: edit the message
                    PRIMARY KEY (guild_id, key)
                );
                -- The last read of Artificial Analysis, one row per configuration of a model.
                CREATE TABLE IF NOT EXISTS scores (
                    id TEXT PRIMARY KEY,
                    key TEXT NOT NULL,
                    name TEXT NOT NULL,
                    effort TEXT NOT NULL,
                    url TEXT NOT NULL,
                    intelligence REAL,
                    cost REAL,
                    speed REAL,
                    areas TEXT NOT NULL,
                    version REAL
                );
                -- message_id: 0 when the scores can't be posted. shown: see _fingerprint
                CREATE TABLE IF NOT EXISTS score_posts (
                    guild_id INTEGER NOT NULL,
                    key TEXT NOT NULL,
                    message_id INTEGER NOT NULL,
                    posted_at TEXT NOT NULL,
                    shown TEXT NOT NULL,
                    PRIMARY KEY (guild_id, key)
                );
                -- Messages in forum posts still to be pinned.
                CREATE TABLE IF NOT EXISTS pins (
                    guild_id INTEGER NOT NULL,
                    channel_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    PRIMARY KEY (channel_id, message_id)
                );
            """)
            if not had_pins:  # alerts from before the bot pinned them
                con.execute(
                    'INSERT INTO pins SELECT DISTINCT guild_id, channel_id, message_id FROM posts '
                    'WHERE channel_id = message_id'
                )
            con.commit()
        finally:
            con.close()

    # --- Scans ---

    def record(self, results: dict[str, list[Entry] | str], now: datetime.datetime) -> None:
        """Store one scan: each source's rows, or the error it failed with.

        New models become ``pending`` and the recent alerts about models that
        more sources list now become ``outdated``.
        """
        found: dict[str, list[tuple[Entry, bool]]] = {}  # new model → (entry, whether it can alert)
        unconfirmed: dict[str, list[tuple[Entry, bool]]] = {}  # the same, from sources that can't announce it
        touched: set[str] = set()
        con = self._connect()
        try:
            models = {
                r['key']: dict(r) for r in
                con.execute('SELECT key, kind, guessed, released, first_seen, status FROM models')
            }
            seen = {_name(r['key']) for r in con.execute('SELECT DISTINCT key FROM listings')}
            for source in (s for s in SOURCES.values() if s.key in results):
                result = results[source.key]
                if isinstance(result, str):
                    con.execute(
                        'INSERT INTO sources (source, error) VALUES (?,?) '
                        'ON CONFLICT(source) DO UPDATE SET error=excluded.error',
                        (source.key, result),
                    )
                    continue
                listed: dict[str, Entry] = {}
                scores: list[tuple[str, Score]] = []
                known = {_name(k): k for k in (*models, *found) if not k.startswith('/')}
                for entry in sorted(result, key=lambda e: len(e.model_id)):  # the shortest ID stands for its variants
                    if not (name := canonical(entry.model_id)):
                        continue
                    key = f'{entry.lab if source.announces(entry) else ""}/{name}'
                    if entry.also and key not in models and key not in found:
                        # A source with names of its own: the model may be known by another, or its lab may.
                        names = (f'/{canonical(i)}' for i in (entry.model_id, *entry.also))
                        key = next((known[n] for n in names if n in known), key)
                    listed.setdefault(key, entry)
                    scores += [(key, score) for score in entry.scores]
                if scores:
                    self._replace_scores(con, scores)
                before = {r['key'] for r in con.execute('SELECT key FROM listings WHERE source=?', (source.key,))}
                new = [key for key in listed if key not in before]
                silent = self._is_resync(con, source, before, new, now)
                con.executemany(
                    'INSERT INTO listings (source, key, model_id, url) VALUES (?,?,?,?)',
                    [(source.key, key, listed[key].model_id, listed[key].url) for key in new],
                )
                con.execute(
                    "INSERT INTO sources (source, last_ok, error, models) VALUES (?,?,'',?) "
                    "ON CONFLICT(source) DO UPDATE SET last_ok=excluded.last_ok, error='', models=excluded.models",
                    (source.key, _iso(now), len(listed)),
                )
                touched.update(new)
                for key in new:
                    entry = listed[key]
                    if not source.announces(entry):
                        if key not in seen and not silent and not _is_old(entry, now):
                            unconfirmed.setdefault(key, []).append((entry, True))
                        continue
                    can_alert = not silent and not _is_old(entry, now)
                    if key in models:
                        self._complete(con, models[key], entry, can_alert, now)
                    else:
                        found.setdefault(key, []).append((entry, can_alert))
            for key, entries in found.items():
                self._add(con, key, entries, now)
                # Confirmed before anyone was told it wasn't.
                con.execute("UPDATE models SET status='known' WHERE key=? AND status='pending'", (_name(key),))
            announced = {_name(key) for key in found}
            names = {name[1:] for name in seen | announced | unconfirmed.keys()}
            for key, entries in unconfirmed.items():
                if key not in announced and not is_variation(entries[0][0].model_id, names):
                    self._add(con, key, entries, now)
            # Compared without the lab, which some listings don't have; an edit that changes nothing does no harm.
            con.executemany(
                "UPDATE posts SET outdated=1 WHERE posted_at >= ? AND substr(key, instr(key, '/')) = ?",
                [(_iso(now - _EDIT_FOR), _name(key)) for key in touched],
            )
            con.commit()
        finally:
            con.close()

    @staticmethod
    def _is_resync(
        con: sqlite3.Connection, source: Source, before: set[str], new: list[str], now: datetime.datetime,
    ) -> bool:
        """Whether this read of *source* only records what it lists (see the module docstring)."""
        row = con.execute('SELECT last_ok FROM sources WHERE source=?', (source.key,)).fetchone()
        if row is None or row['last_ok'] is None or row['last_ok'] < _iso(now - _RESYNC_AFTER):
            return True
        if len(new) > _FLOOD_MODELS and len(new) > _FLOOD_SHARE * len(before):
            logger.warning('[models] %s lists %d new models at once; recorded without alerts', source.key, len(new))
            return True
        return False

    @staticmethod
    def _replace_scores(con: sqlite3.Connection, scores: list[tuple[str, Score]]) -> None:
        con.execute('DELETE FROM scores')
        con.executemany('INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?,?,?,?)', [
            (s.id, key, s.name, s.effort, s.url, s.intelligence, s.cost, s.speed, json.dumps(s.areas), s.version)
            for key, s in scores
        ])

    def _add(
        self, con: sqlite3.Connection, key: str, entries: list[tuple[Entry, bool]], now: datetime.datetime,
    ) -> None:
        """Store a new model from the sources that announced it, the first one deciding its kind."""
        first = next((e for e, _ in entries if not e.guessed), entries[0][0])
        pending = any(can_alert for _, can_alert in entries)
        con.execute(
            'INSERT INTO models (key, lab, kind, guessed, first_seen, status, pending_since) VALUES (?,?,?,?,?,?,?)',
            (
                key, first.lab, first.kind, first.guessed, _iso(now),
                'pending' if pending else 'known', _iso(now) if pending else None,
            ),
        )
        for entry, _ in entries:
            self._fill(con, key, entry)

    def _complete(
        self, con: sqlite3.Connection, model: dict, entry: Entry, can_alert: bool, now: datetime.datetime,
    ) -> None:
        """Bring a known model up to date with *entry*, and announce it if it should have been.

        That is a launch a silent read had only recorded, or a model whose kind had been guessed
        wrong. Servers that already got the alert don't get it again (see ``posts``).
        """
        kind = entry.kind if model['guessed'] and not entry.guessed else model['kind']
        missed = (
            _is_launch(model, entry, now) if model['status'] == 'known'
            else kind != model['kind'] and model['first_seen'] >= _iso(now - _EDIT_FOR)
        )
        if can_alert and missed:
            con.execute(
                "UPDATE models SET status='pending', pending_since=? WHERE key=?", (_iso(now), model['key']),
            )
            model['status'] = 'pending'
        if not entry.guessed:
            con.execute('UPDATE models SET kind=?, guessed=0 WHERE key=?', (kind, model['key']))
            model.update(kind=kind, guessed=0)
        self._fill(con, model['key'], entry)

    @staticmethod
    def _fill(con: sqlite3.Connection, key: str, entry: Entry) -> None:
        """Add the details *entry* has and earlier sources didn't."""
        con.execute(
            "UPDATE models SET name=CASE name WHEN '' THEN ? ELSE name END, "
            "description=CASE description WHEN '' THEN ? ELSE description END, "
            'context=COALESCE(context, ?), released=COALESCE(released, ?) WHERE key=?',
            (entry.name, entry.description, entry.context, entry.released.isoformat() if entry.released else None, key),
        )
        con.execute(
            'UPDATE models SET price_in=?, price_out=? WHERE key=? AND price_in IS NULL AND price_out IS NULL',
            (entry.price_in, entry.price_out, key),
        )

    # --- Alerts ---

    @staticmethod
    def _load(con: sqlite3.Connection, where: str, args: Iterable[Any]) -> list[dict]:
        models = [dict(r) for r in con.execute(f'SELECT * FROM models {where}', tuple(args))]
        order = list(SOURCES)
        for model in models:
            rows = con.execute(
                'SELECT source, model_id, url FROM listings WHERE key IN (?, ?)',
                (model['key'], _name(model['key'])),
            )
            model['listings'] = sorted(
                (dict(r) for r in rows if r['source'] in SOURCES), key=lambda r: order.index(r['source']),
            )
            model['confirmed'] = not is_unconfirmed(model) or con.execute(
                "SELECT 1 FROM models WHERE key != ?1 AND substr(key, instr(key, '/')) = ?1", (model['key'],),
            ).fetchone() is not None
        return models

    def pending(self, now: datetime.datetime) -> list[dict]:
        """Models still to be posted; those that couldn't be for too long are given up on."""
        con = self._connect()
        try:
            con.execute(
                "UPDATE models SET status='done' WHERE status='pending' AND pending_since < ?",
                (_iso(now - _PENDING_FOR),),
            )
            con.commit()
            return self._load(
                con, "WHERE status='pending' AND (key NOT LIKE '/%' OR first_seen <= ?) ORDER BY lab, key",
                (_iso(now - _UNCONFIRMED_WAIT),),
            )
        finally:
            con.close()

    def finish(self, keys: Iterable[str]) -> None:
        con = self._connect()
        try:
            con.executemany("UPDATE models SET status='done' WHERE key=?", [(k,) for k in keys])
            con.commit()
        finally:
            con.close()

    def posted_keys(self, guild_id: int) -> set[str]:
        con = self._connect()
        try:
            return {r['key'] for r in con.execute('SELECT key FROM posts WHERE guild_id=?', (guild_id,))}
        finally:
            con.close()

    def mark_posted(
        self, guild_id: int, channel_id: int, message_id: int, keys: Iterable[str], now: datetime.datetime,
    ) -> None:
        con = self._connect()
        try:
            con.executemany(
                'INSERT OR REPLACE INTO posts (guild_id, key, channel_id, message_id, posted_at) VALUES (?,?,?,?,?)',
                [(guild_id, key, channel_id, message_id, _iso(now)) for key in keys],
            )
            if _opens_post(channel_id, message_id):
                self._to_pin(con, guild_id, channel_id, message_id)
            con.commit()
        finally:
            con.close()

    def outdated_posts(self, now: datetime.datetime) -> list[tuple[int, int, int, list[dict]]]:
        """(guild, channel, message, its models) for each alert that more sources have to be added to."""
        con = self._connect()
        try:
            messages = con.execute(
                'SELECT DISTINCT guild_id, channel_id, message_id FROM posts WHERE outdated=1 AND posted_at >= ?',
                (_iso(now - _EDIT_FOR),),
            ).fetchall()
            return [
                (*m, self._load(
                    con, 'WHERE key IN (SELECT key FROM posts WHERE guild_id=? AND message_id=?) ORDER BY lab, key',
                    (m['guild_id'], m['message_id']),
                )) for m in messages
            ]
        finally:
            con.close()

    def mark_updated(self, guild_id: int, message_id: int) -> None:
        con = self._connect()
        try:
            con.execute('UPDATE posts SET outdated=0 WHERE guild_id=? AND message_id=?', (guild_id, message_id))
            con.commit()
        finally:
            con.close()

    # --- Scores ---

    def scores(self) -> dict[str, list[Score]]:
        """Every model's configurations in the last read of Artificial Analysis."""
        con = self._connect()
        try:
            found: dict[str, list[Score]] = {}
            for row in con.execute('SELECT * FROM scores'):
                fields = dict(row)
                found.setdefault(fields.pop('key'), []).append(Score(**{**fields, 'areas': json.loads(fields['areas'])}))
            return found
        finally:
            con.close()

    def score_posts(self, scores: dict[str, list[Score]], now: datetime.datetime) -> list[ScorePost]:
        """The messages with scores to send, one per alert, and the recent ones to edit."""
        con = self._connect()
        try:
            rows = con.execute(
                'SELECT p.guild_id, p.key, p.channel_id, p.message_id AS alert_id, s.message_id, s.posted_at, s.shown '
                'FROM posts p LEFT JOIN score_posts s USING (guild_id, key) WHERE p.posted_at >= ? '
                'ORDER BY p.posted_at, p.message_id, p.key',
                (_iso(now - _SCORES_FOR),),
            ).fetchall()
        finally:
            con.close()
        posts: dict[tuple, ScorePost] = {}
        changed = set()
        for r in rows:
            shown = _fingerprint(scores.get(r['key'], []))
            if not shown or r['message_id'] == 0:
                continue
            place = (r['guild_id'], r['channel_id'], r['alert_id'], r['message_id'])
            posts.setdefault(place, ScorePost(*place)).shown[r['key']] = shown
            if r['message_id'] is None or (shown != r['shown'] and r['posted_at'] >= _iso(now - _EDIT_FOR)):
                changed.add(place)
        return [post for place, post in posts.items() if place in changed]

    def mark_scored(self, post: ScorePost, message_id: int, now: datetime.datetime) -> None:
        """*post* is up to date in the message *message_id* (0 = it can't be posted)."""
        con = self._connect()
        try:
            con.executemany(
                'INSERT INTO score_posts (guild_id, key, message_id, posted_at, shown) VALUES (?,?,?,?,?) '
                'ON CONFLICT (guild_id, key) DO UPDATE SET shown=excluded.shown',
                [(post.guild_id, key, message_id, _iso(now), shown) for key, shown in post.shown.items()],
            )
            if message_id and post.message_id is None and post.in_forum:
                self._to_pin(con, post.guild_id, post.channel_id, message_id)
            con.commit()
        finally:
            con.close()

    # --- Pins ---

    @staticmethod
    def _to_pin(con: sqlite3.Connection, guild_id: int, channel_id: int, message_id: int) -> None:
        con.execute('INSERT OR IGNORE INTO pins VALUES (?,?,?)', (guild_id, channel_id, message_id))

    def pins(self) -> list[tuple[int, int, int]]:
        """(guild, channel, message) of each message still to be pinned, oldest first."""
        con = self._connect()
        try:
            return [tuple(r) for r in con.execute('SELECT * FROM pins ORDER BY message_id')]
        finally:
            con.close()

    def mark_pinned(self, channel_id: int, message_id: int) -> None:
        con = self._connect()
        try:
            con.execute('DELETE FROM pins WHERE channel_id=? AND message_id=?', (channel_id, message_id))
            con.commit()
        finally:
            con.close()

    # --- Status ---

    def status(self, latest: int, unconfirmed: bool = False) -> tuple[dict[str, dict], list[dict]]:
        """Each source's last read and the *latest* models found after the first scan."""
        con = self._connect()
        try:
            sources = {r['source']: dict(r) for r in con.execute('SELECT * FROM sources')}
            hidden = '' if unconfirmed else "AND key NOT LIKE '/%'"
            return sources, self._load(
                con, f"WHERE status != 'known' {hidden} ORDER BY first_seen DESC, key LIMIT ?", (latest,),
            )
        finally:
            con.close()


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

def _tokens(n: int) -> str:
    if n >= 1_000_000:
        return f'{n / 1_000_000:.1f}'.removesuffix('.0').replace('.', ',') + 'M'
    return f'{n // 1000}K' if n >= 1000 else str(n)


def _usd(value: float) -> str:
    text = f'{value:.2f}' if round(value, 2) == value else f'{value:.4f}'.rstrip('0')
    return 'US$ ' + text.removesuffix('.00').replace('.', ',')


def _plain_name(model: dict) -> str:
    """The model's name, or its ID when no source gives one."""
    return model['name'] or (
        model['listings'][0]['model_id'] if model.get('listings') else model['key']
    ).rsplit('/', 1)[-1]


def display_name(model: dict) -> str:
    """:func:`_plain_name`, safe to put in a message."""
    return discord.utils.escape_markdown(_plain_name(model))[:_FIELD_NAME]


def _source_link(listing: dict) -> str:
    label = SOURCES[listing['source']].label
    return f'[{label}]({listing["url"]})' if _SAFE_URL_RE.fullmatch(listing['url']) else label


def describe(model: dict, limit: int) -> str:
    """The body of a model's alert; lines that don't fit in *limit* are left out whole."""
    # The lab's own API first, then the catalogs; resellers go in a line of their own.
    main = sorted(
        (r for r in model['listings'] if SOURCES[r['source']].labs != frozenset() and SOURCES[r['source']].serves),
        key=lambda r: model['lab'] not in (SOURCES[r['source']].labs or ()),
    )
    resellers = [SOURCES[r['source']].label for r in model['listings'] if SOURCES[r['source']].labs == frozenset()]
    only_listed = [r for r in model['listings'] if not SOURCES[r['source']].serves]
    ids = list(dict.fromkeys(  # the IDs of a source that doesn't serve the model work nowhere
        r['model_id'].replace('`', '') for r in main or model['listings'] if r not in only_listed
    ))[:3]

    facts = [KINDS.get(model['kind'], KINDS['other'])]
    if model['context']:
        facts.append(f'{_tokens(model["context"])} de contexto')
    prices = [f'{_usd(v)} {word}' for v, word in ((model['price_in'], 'entrada'), (model['price_out'], 'saída')) if v]
    if prices:
        facts.append(' / '.join(prices) + ' por 1M tokens')

    lines = [' · '.join(f'`{i}`' for i in ids), ' · '.join(facts)]
    if model['released']:
        lines.append(f'Lançado em {datetime.date.fromisoformat(model["released"]):%d/%m/%Y}')
    if is_unconfirmed(model):
        lines.append('Visto em: ' + ', '.join([*(_source_link(r) for r in main), *resellers]))
        if model['confirmed']:
            lines.append('✅ Confirmado depois: já está em um catálogo ou na API do laboratório.')
    else:
        if main:
            lines.append('Disponível em: ' + ', '.join(_source_link(r) for r in main))
        elif only_listed:
            lines.append(f'Listado em: {", ".join(map(_source_link, only_listed))}, ainda sem API de laboratório ou catálogo')
        if resellers:
            lines.append('Também em: ' + ', '.join(resellers))
    if model['description']:
        lines.append('> ' + discord.utils.escape_markdown(model['description']))

    text = ''
    for line in lines:
        if line and len(text) + len(line) + 1 <= limit:
            text += ('\n' if text else '') + line
    return text


def build_embed(models: list[dict]) -> discord.Embed:
    """One lab's new models, all confirmed or all not (see :func:`by_message`), as one embed."""
    lab, unconfirmed = lab_label(models[0]['lab']), is_unconfirmed(models[0])
    prefix = '❔ Não confirmado' if unconfirmed else '🆕'
    embed = discord.Embed(
        color=discord.Color.greyple() if unconfirmed else discord.Color.blurple(),
        timestamp=datetime.datetime.fromisoformat(models[0]['first_seen']),
    )
    embed.set_footer(text=(
        'Nenhum catálogo ou laboratório lista: pode ser outro nome, uma versão da comunidade ou um modelo antigo'
        if unconfirmed else 'Encontrado nas APIs de modelos'
    ))
    if len(models) == 1:
        embed.title = f'{prefix} {lab}: {display_name(models[0])}'
        embed.description = describe(models[0], 2000)
        return embed
    embed.title = f'{prefix} {lab}: {len(models)} modelos novos'
    for model in models:
        embed.add_field(name=display_name(model), value=describe(model, _FIELD_VALUE), inline=False)
    return embed


def post_title(models: list[dict]) -> str:
    """The title of the forum post for one message's models: as many names as fit, then how many are left."""
    # Titles don't render markdown, so the names go unescaped.
    title = f'{"❔ " if is_unconfirmed(models[0]) else ""}{lab_label(models[0]["lab"])}: {_plain_name(models[0])}'
    for i, model in enumerate(models[1:], start=1):
        longer = f'{title}, {_plain_name(model)}'
        left = len(models) - i - 1
        if len(longer) + (len(f' e mais {left}') if left else 0) > _POST_TITLE:
            more = f' e mais {len(models) - i}'
            return title[:_POST_TITLE - len(more)] + more
        title = longer
    return title[:_POST_TITLE]


def build_score_embed(scores: dict[str, list[Score]], keys: list[str]) -> discord.Embed:
    """The scores of the models *keys*, best first; the chart goes in ``scores.png``."""
    lines = []
    for key in keys:
        top = best(scores[key])
        place, total = rank(scores, key)
        facts = [f'Intelligence Index **{top.intelligence:.0f}**, {place}º de {total} modelos']
        if top.cost is not None:
            facts.append(f'US$ {money(top.cost)} por tarefa')
        if top.speed is not None:
            facts.append(f'{top.speed:.0f} tokens/s')
        name = discord.utils.escape_markdown(top.name)[:_FIELD_NAME]
        lines.append(f'**[{name}]({top.url})**' if _SAFE_URL_RE.fullmatch(top.url) else f'**{name}**')
        lines.append(' · '.join(facts))
        efforts = sorted((s for s in scores[key] if s.intelligence is not None), key=lambda s: -s.intelligence)
        if len(efforts) > 1:
            lines.append('Por esforço de raciocínio: ' + ' · '.join(
                f'{discord.utils.escape_markdown(s.effort or "padrão")} {s.intelligence:.0f}' for s in efforts[:8]
            ))
    top = best(scores[keys[0]])
    title = top.name if len(keys) == 1 else f'{len(keys)} modelos'
    embed = discord.Embed(
        title=f'📊 Artificial Analysis: {discord.utils.escape_markdown(title)}'[:256],
        description='\n'.join(lines)[:4096], color=discord.Color.blurple(),
    )
    embed.set_image(url=f'attachment://{_CHART_FILE}')
    version = f' · Intelligence Index v{top.version:g}' if top.version else ''
    embed.set_footer(text=f'Fonte: Artificial Analysis (artificialanalysis.ai){version}')  # its terms ask for the credit
    return embed


def _fold(text: str) -> str:
    """*text* without case, accents, spaces or symbols, to compare tag names."""
    return ''.join(c for c in unicodedata.normalize('NFKD', text).casefold() if c.isalnum())


def post_tags(forum: discord.ForumChannel, models: list[dict], me: Any) -> list[discord.ForumTag]:
    """The forum's tags that name what *models* are: unconfirmed, their lab, their kinds.

    Only tags the server already has: creating them needs Manage Channels, and which ones
    it wants is its choice.
    """
    lab = models[0]['lab']
    label = lab_label(lab)
    names = ['Não confirmado'] if is_unconfirmed(models[0]) else []
    names += [label, lab, *re.split(r'[()]', label)]  # "Alibaba (Qwen)" is also Alibaba, and Qwen
    names += [KINDS.get(m['kind'], KINDS['other']) for m in models]
    all_tags = forum.permissions_for(me).manage_threads  # moderated tags need it
    usable = {_fold(t.name): t for t in forum.available_tags if all_tags or not t.moderated}
    usable.pop('', None)  # a tag that is only an emoji
    return list(dict.fromkeys(usable[n] for n in map(_fold, names) if n in usable))[:_POST_TAGS]


def _may_lack_tags(forum: discord.ForumChannel, mode: str, me: Any) -> bool:
    """Whether some alert of *mode* could have none of the forum's tags."""
    labs = ('?',) if mode == 'all' else MAJOR_LABS  # with `all` a lab can be one nobody made a tag for
    return any(
        not post_tags(forum, [{'key': 'lab/model', 'lab': lab, 'kind': kind}], me)
        for lab in labs for kind in _MAJOR_KINDS.get(mode, KINDS)
    )


def by_message(models: list[dict]) -> list[list[dict]]:
    """Split *models* into messages: one lab each, unconfirmed ones apart, at most ``_MODELS_PER_MESSAGE``."""
    groups: dict[tuple[str, bool], list[dict]] = {}
    for model in models:
        groups.setdefault((model['lab'], is_unconfirmed(model)), []).append(model)
    return [
        group[i:i + _MODELS_PER_MESSAGE]
        for group in groups.values() for i in range(0, len(group), _MODELS_PER_MESSAGE)
    ]


# ---------------------------------------------------------------------------
# Cog
# ---------------------------------------------------------------------------

def enabled_sources() -> list[Source]:
    """The sources ``MODEL_WATCH_SOURCES`` picks (all by default), with or without their key."""
    return [s for s in SOURCES.values() if not MODEL_WATCH_SOURCES or s.key in MODEL_WATCH_SOURCES]


class ModelWatch(commands.Cog):
    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self.settings = bot.services.settings
        self.store = ModelStore(MODEL_WATCH_DB_PATH)
        self.sources = enabled_sources()
        self.session: aiohttp.ClientSession | None = None
        self._errors: dict[str, str] = {}  # last error per source
        self._post_errors: dict[int, str] = {}  # last error per server
        self._score_errors: dict[int, str] = {}  # the same, for the scores
        self._pin_errors: set[int] = set()  # servers where the bot may not pin
        self._read_at: dict[str, datetime.datetime] = {}  # last try, for sources with a limit
        self._task: asyncio.Task | None = None

    async def cog_load(self) -> None:
        await asyncio.to_thread(self.store.ensure)
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=_REQUEST_SECONDS))
        self._task = asyncio.get_running_loop().create_task(self._loop())

    async def cog_unload(self) -> None:
        if self._task is not None:
            self._task.cancel()
        if self.session is not None:
            await self.session.close()

    def subscribers(self) -> list[tuple[int, int, str]]:
        """(guild, channel, mode) of every server with alerts on."""
        found = []
        for guild_id, channel_id in self.settings.guilds_with('model_alerts_channel').items():
            mode = self.settings.get(guild_id, None, 'model_alerts')
            if channel_id.isascii() and channel_id.isdigit() and mode != 'off':
                found.append((guild_id, int(channel_id), mode))
        return found

    # --- Scanning ---

    async def _loop(self) -> None:
        await self.bot.wait_until_ready()
        loop = asyncio.get_running_loop()
        next_scan = loop.time()
        while True:
            try:
                # Checked every minute so a server that just turned alerts on doesn't wait a whole interval.
                if loop.time() >= next_scan and self.subscribers():
                    next_scan = loop.time() + MODEL_WATCH_INTERVAL_MINUTES * 60
                    await self.scan(_now())
            except Exception:
                logger.exception('[models] scan failed')
            await asyncio.sleep(_TICK_SECONDS)

    async def scan(self, now: datetime.datetime) -> None:
        """Read every source, post what is new and complete the alerts already posted."""
        ready = [
            s for s in self.sources
            if s.ready and (s.key not in self._read_at or now - self._read_at[s.key] >= s.every)
        ]
        self._read_at.update({s.key: now for s in ready if s.every})
        results = dict(zip([s.key for s in ready], await asyncio.gather(*(self._read(s) for s in ready))))
        await asyncio.to_thread(self.store.record, results, now)
        await self.post_pending(now)
        await self.update_posts(now)
        await self.post_scores(now)
        await self.pin_posts()

    async def _read(self, source: Source) -> list[Entry] | str:
        """The source's models, or why it couldn't be read: one bad source never stops the others."""
        try:
            async with asyncio.timeout(_SOURCE_SECONDS):
                entries = await source.fetch(self.session)
            error = '' if entries else 'lista vazia'
        except SourceError as e:
            error = str(e)
        except TimeoutError:
            error = 'tempo esgotado'
        except Exception:
            error = 'erro inesperado'
            logger.exception('[models] %s: unexpected error', source.key)
        if error != self._errors.get(source.key, ''):  # once per change, not once per scan
            logger.log(logging.WARNING if error else logging.INFO, '[models] %s: %s', source.key, error or 'ok again')
        self._errors[source.key] = error
        return error or entries

    # --- Posting ---

    @staticmethod
    async def _channel(guild: Any, channel_id: int) -> Any:
        """The channel, thread or forum to post in, or None if there is none that takes messages."""
        channel = guild.get_channel_or_thread(channel_id)
        if channel is None:
            try:
                channel = await guild.fetch_channel(channel_id)  # archived threads aren't cached
            except (*_SEND_ERRORS, discord.InvalidData):
                return None
        # A category has nowhere to post.
        return channel if hasattr(channel, 'send') or isinstance(channel, discord.ForumChannel) else None

    @staticmethod
    async def _send(guild: Any, channel: Any, models: list[dict]) -> tuple[int, int]:
        """Post one message about *models*, in a post of its own in a forum; returns its channel and ID."""
        embed = build_embed(models)
        if not isinstance(channel, discord.ForumChannel):
            message = await channel.send(embed=embed, allowed_mentions=_NO_PING)
            return channel.id, message.id
        post = await channel.create_thread(
            name=post_title(models), embed=embed, applied_tags=post_tags(channel, models, guild.me),
            auto_archive_duration=_POST_ARCHIVE_MINUTES, allowed_mentions=_NO_PING,
        )
        return post.thread.id, post.message.id

    async def post_pending(self, now: datetime.datetime) -> int:
        """Post the pending models in every server that wants them; returns how many messages went out.

        Models stay pending while some server couldn't get them; the others don't get them twice.
        """
        pending = await asyncio.to_thread(self.store.pending, now)
        if not pending:
            return 0
        sent, retry = 0, False
        for guild_id, channel_id, mode in self.subscribers():
            guild = self.bot.get_guild(guild_id)
            if guild is None:  # the bot left it
                continue
            posted = await asyncio.to_thread(self.store.posted_keys, guild_id)
            unconfirmed = self.settings.get(guild_id, None, 'model_alerts_unconfirmed')
            wanted = [
                m for m in pending
                if m['key'] not in posted and wants(mode, m) and (unconfirmed or not is_unconfirmed(m))
            ]
            if not wanted:
                continue
            channel, problem = await self._channel(guild, channel_id), ''
            if channel is None:
                problem = f'channel {channel_id} not found'
            for models in by_message(wanted) if channel is not None else ():
                try:
                    posted_in, message_id = await self._send(guild, channel, models)
                except _SEND_ERRORS as e:
                    refused = getattr(e, 'status', None) == 400
                    if refused and getattr(e, 'code', None) not in _FIXABLE_CODES:  # invalid, and always will be
                        logger.error('[models] Discord refused the alert for %s: %s', [m['key'] for m in models], e)
                        continue
                    problem = f'{type(e).__name__}: {e}'
                    if refused:  # only this one: the next may have the tag it lacks
                        continue
                    break
                sent += 1
                await asyncio.to_thread(
                    self.store.mark_posted, guild_id, posted_in, message_id, [m['key'] for m in models], now,
                )
            retry = retry or bool(problem)
            if problem and problem != self._post_errors.get(guild_id):  # once per change, not once per try
                logger.warning('[models] guild %s: could not post, will retry: %s', guild_id, problem)
            self._post_errors[guild_id] = problem
        if not retry:
            await asyncio.to_thread(self.store.finish, [m['key'] for m in pending])
        return sent

    async def update_posts(self, now: datetime.datetime) -> None:
        """Edit the recent alerts about models that more sources list now."""
        for guild_id, channel_id, message_id, models in await asyncio.to_thread(self.store.outdated_posts, now):
            if self.bot.get_guild(guild_id) is None:
                continue
            # Not fetched first: a deleted forum post has to fail as gone, not as a channel to look for again.
            channel = self.bot.get_partial_messageable(channel_id, guild_id=guild_id)
            try:
                await channel.get_partial_message(message_id).edit(embed=build_embed(models))
            except _SEND_ERRORS as e:
                if getattr(e, 'status', None) not in (400, 403, 404):
                    continue  # next scan tries again
                logger.info('[models] alert %s can no longer be updated: %s', message_id, e)
            await asyncio.to_thread(self.store.mark_updated, guild_id, message_id)

    async def post_scores(self, now: datetime.datetime) -> None:
        """Post the scores of the models each server was told about, and add those that came later."""
        scores = await asyncio.to_thread(self.store.scores)
        subscribed = {guild_id for guild_id, _, _ in self.subscribers()}
        errors: dict[int, str] = {}
        for post in await asyncio.to_thread(self.store.score_posts, scores, now) if scores else ():
            if post.guild_id not in subscribed or post.guild_id in errors or self.bot.get_guild(post.guild_id) is None:
                continue
            keys = sorted(post.shown, key=lambda k: -best(scores[k]).intelligence)
            embed = build_score_embed(scores, keys)
            chart = await asyncio.to_thread(render_chart, [best(scores[k]) for k in keys], rivals(scores, keys))
            file = discord.File(io.BytesIO(chart), _CHART_FILE)
            channel = self.bot.get_partial_messageable(post.channel_id, guild_id=post.guild_id)
            try:
                if post.message_id is not None:
                    await channel.get_partial_message(post.message_id).edit(embed=embed, attachments=[file])
                    message_id = post.message_id
                elif post.in_forum:
                    message_id = (await channel.send(embed=embed, file=file, allowed_mentions=_NO_PING)).id
                else:
                    alert = channel.get_partial_message(post.alert_id).to_reference(fail_if_not_exists=False)
                    message_id = (
                        await channel.send(embed=embed, file=file, allowed_mentions=_NO_PING, reference=alert)
                    ).id
            except _SEND_ERRORS as e:
                if getattr(e, 'status', None) not in (400, 404):
                    errors[post.guild_id] = problem = f'{type(e).__name__}: {e}'
                    if problem != self._score_errors.get(post.guild_id):  # once per change, not once per try
                        logger.warning('[models] guild %s: could not post scores, will retry: %s', post.guild_id, problem)
                    continue
                logger.info('[models] guild %s: the scores of %s can no longer be posted: %s', post.guild_id, keys, e)
                message_id = post.message_id or 0
            await asyncio.to_thread(self.store.mark_scored, post, message_id, now)
        self._score_errors = errors

    async def pin_posts(self) -> None:
        """Pin what the bot posted in forums, once it may."""
        refused = set()
        for guild_id, channel_id, message_id in await asyncio.to_thread(self.store.pins):
            if guild_id in refused or self.bot.get_guild(guild_id) is None:
                continue
            channel = self.bot.get_partial_messageable(channel_id, guild_id=guild_id)
            try:
                await channel.get_partial_message(message_id).pin()
            except _SEND_ERRORS as e:
                if getattr(e, 'code', None) == _MISSING_PERMISSIONS:  # the same for the others: next scan tries again
                    refused.add(guild_id)
                    if guild_id not in self._pin_errors:
                        logger.warning('[models] guild %s: could not pin, will retry: %s', guild_id, e)
                    continue
                if getattr(e, 'status', None) not in (400, 404):
                    continue
                logger.info('[models] message %s can no longer be pinned: %s', message_id, e)
            await asyncio.to_thread(self.store.mark_pinned, channel_id, message_id)
        self._pin_errors = refused

    # --- /modelos ---

    @app_commands.command(name='modelos', description='Alertas de modelos de IA: fontes, canal e últimos modelos encontrados')
    @app_commands.guild_only()
    @app_commands.default_permissions(manage_guild=True)
    async def modelos(self, interaction: discord.Interaction):
        if interaction.guild is None or not _can_manage(interaction.user):
            await interaction.response.send_message('Requer a permissão Gerenciar Servidor.', ephemeral=True)
            return
        unconfirmed = self.settings.get(interaction.guild.id, None, 'model_alerts_unconfirmed')
        sources, latest = await asyncio.to_thread(self.store.status, 8, unconfirmed)
        await interaction.response.send_message(
            embed=await self.status_embed(interaction.guild, sources, latest), ephemeral=True,
        )

    async def status_embed(
        self, guild: discord.Guild, sources: dict[str, dict], latest: list[dict],
    ) -> discord.Embed:
        embed = discord.Embed(title='🛰️ Alertas de modelos', color=discord.Color.blurple())
        lines = []
        for source in self.sources:
            row = sources.get(source.key)
            if not source.ready:
                lines.append(f'🔑 {source.label}: falta `{source.credential}`')
            elif row is None:
                lines.append(f'⏳ {source.label}: ainda não consultada')
            elif row['error']:
                lines.append(f'🔴 {source.label}: {row["error"]}')
            else:
                read = int(datetime.datetime.fromisoformat(row['last_ok']).timestamp())
                lines.append(f'🟢 {source.label}: {row["models"]} modelos, <t:{read}:R>')
        embed.description = (
            f'{await self._destination(guild)}\n\n**Fontes** (a cada {MODEL_WATCH_INTERVAL_MINUTES} min)\n' + '\n'.join(lines)
        )
        if latest:
            embed.add_field(name='Últimos encontrados', value='\n'.join(
                f'• {display_name(m)} ({lab_label(m["lab"])}{"" if m["confirmed"] else ", não confirmado"}), '
                f'{datetime.datetime.fromisoformat(m["first_seen"]).astimezone(BR_TZ):%d/%m %H:%M}'
                for m in latest
            )[:1024], inline=False)
        return embed

    async def _destination(self, guild: discord.Guild) -> str:
        """Where this server's alerts go, or what keeps them from going out."""
        channel_id = self.settings.get(guild.id, None, 'model_alerts_channel')
        mode = self.settings.get(guild.id, None, 'model_alerts')
        if not channel_id:
            return 'Desligado: escolha um canal com `/config servidor` → **Canal de alertas de modelos**.'
        if mode == 'off':
            return 'Desligado: **Alertas de modelos** está em `off` no `/config servidor`.'
        channel = await self._channel(guild, int(channel_id))
        if channel is None:
            return f'⚠️ Não encontro o canal <#{channel_id}>, ou ele não aceita mensagens.'
        perms = channel.permissions_for(guild.me)
        can_send = perms.send_messages_in_threads if isinstance(channel, discord.Thread) else perms.send_messages
        forum = isinstance(channel, discord.ForumChannel)
        if not (perms.view_channel and can_send and perms.embed_links):
            send = 'Criar Posts (Enviar Mensagens)' if forum else 'Enviar Mensagens'
            return f'⚠️ Não consigo postar em {channel.mention}: preciso de Ver Canal, {send} e Inserir Links.'
        if forum and channel.flags.require_tag and _may_lack_tags(channel, mode, guild.me):
            return (
                f'⚠️ {channel.mention} exige uma tag em cada post, e alguns avisos ficariam sem nenhuma. Crie tags com os '
                f'tipos ({", ".join(f"`{KINDS[k]}`" for k in KINDS if k in _MAJOR_KINDS.get(mode, KINDS))}) '
                'ou desligue essa exigência no fórum.'
            )
        extra = ' e modelos não confirmados' if self.settings.get(guild.id, None, 'model_alerts_unconfirmed') else ''
        text = f'{"Um post por aviso" if forum else "Avisos"} em {channel.mention}, filtro `{mode}`{extra}.'
        # Neither stops the alerts.
        if any(s.key == 'artificial_analysis' and s.ready for s in self.sources):
            missing = [] if perms.attach_files else ['Anexar Arquivos']
            if forum and not perms.send_messages_in_threads:
                missing.append('Enviar Mensagens em Tópicos')
            if missing:
                text += f'\n⚠️ Sem {" e ".join(missing)} não consigo postar as pontuações do Artificial Analysis.'
        if forum and not perms.pin_messages:
            text += '\n⚠️ Sem Fixar Mensagens não consigo fixar os avisos nos posts.'
        return text


async def setup(bot: commands.Bot):
    if not MODEL_WATCH_ENABLED:
        logger.info('Model alerts disabled via MODEL_WATCH_ENABLED=false')
        return
    if unknown := MODEL_WATCH_SOURCES - SOURCES.keys():
        logger.warning('MODEL_WATCH_SOURCES has unknown sources: %s', ', '.join(sorted(unknown)))
    await bot.add_cog(ModelWatch(bot))
