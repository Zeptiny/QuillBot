"""Scheduler lifecycle: cron jobs reschedule, and a channel that is gone stops being retried."""

import asyncio
import logging
import os
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import aiohttp
import discord
import pytest

from cogs.scheduler import Scheduler, SchedulerStore, _now, _parse_iso


class FakeGuild:
    def __init__(self, channel=None):
        self.channel = object() if channel is None else channel

    def get_channel(self, channel_id):
        return self.channel


class FakeBot:
    def __init__(self, guild, fetch_results=()):
        self.guild = guild
        # What each fetch_channel call returns or raises, in order (a cache miss falls back to it).
        self.fetch_results = list(fetch_results)
        self.fetched = []

    def get_guild(self, guild_id):
        return self.guild

    async def fetch_channel(self, channel_id):
        self.fetched.append(channel_id)
        result = self.fetch_results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class UncachedGuild:
    """A guild whose cache doesn't have the job's channel, so the scheduler has to fetch it."""

    def get_channel(self, channel_id):
        return None


def http_error(kind, status, code):
    return kind(NS(status=status, reason='x'), {'code': code, 'message': 'x'})


async def run_synchronously(func, *args, **kwargs):
    return func(*args, **kwargs)


def make_scheduler(temp_dir, bot, job_type='cron'):
    store = SchedulerStore(os.path.join(temp_dir, 'scheduler.db'))
    store.ensure()
    job = store.create(
        guild_id=1,
        channel_id=2,
        job_type=job_type,
        cron_expr='* * * * *' if job_type == 'cron' else None,
        next_fire='2020-01-01T00:00:00-03:00',
        prompt='test',
        created_by=3,
        created_by_name='test',
    )
    scheduler = Scheduler(bot)
    scheduler.store = store
    prompted = []

    async def run_prompt(fired_job, guild, channel):
        prompted.append(fired_job['id'])

    scheduler._run_scheduled_prompt = run_prompt
    return scheduler, store, job, prompted


async def tick(scheduler):
    """One pass of the scheduler loop, waiting for the jobs it fired."""
    await scheduler._tick()
    await asyncio.gather(*list(scheduler._fire_tasks))


async def test_cron_job_fires_and_reschedules():
    with tempfile.TemporaryDirectory(prefix='quillbot_scheduler_test_') as temp_dir:
        scheduler, store, job, prompted = make_scheduler(temp_dir, FakeBot(FakeGuild()))
        with patch('cogs.scheduler.asyncio.to_thread', run_synchronously):
            await scheduler._fire(job)

        updated = store.get(1, job['id'])
        next_fire = _parse_iso(updated['next_fire'])
        assert updated['fire_count'] == 1, updated
        assert updated['last_fired_at'] is not None, updated
        assert next_fire is not None and next_fire > _now(), updated
        assert prompted == [job['id']], prompted


@pytest.mark.parametrize('error', [
    http_error(discord.NotFound, 404, 10003),  # Unknown Channel: deleted
    http_error(discord.Forbidden, 403, 50001),  # Missing Access: the bot can't see it anymore
], ids=['not_found', 'forbidden'])
@pytest.mark.parametrize('job_type', ['cron', 'once'])
async def test_channel_gone_pauses_the_job_after_one_try(caplog, error, job_type):
    with tempfile.TemporaryDirectory(prefix='quillbot_scheduler_test_') as temp_dir:
        bot = FakeBot(UncachedGuild(), fetch_results=[error])  # bot.fetched shows any second try
        scheduler, store, job, prompted = make_scheduler(temp_dir, bot, job_type)
        with caplog.at_level(logging.WARNING, logger='cogs.scheduler'), \
                patch('cogs.scheduler.asyncio.to_thread', run_synchronously):
            for _ in range(3):
                await tick(scheduler)

        assert bot.fetched == [2], bot.fetched
        assert prompted == [], prompted
        updated = store.get(1, job['id'])
        assert updated['status'] == 'paused', updated
        assert updated['fire_count'] == 0, updated
        # Still listed, so /schedule edit and /schedule resume can bring it back.
        assert [j['id'] for j in store.list_active(1)] == [job['id']]
        records = [r for r in caplog.records if r.name == 'cogs.scheduler']
        assert len(records) == 1, [r.getMessage() for r in records]
        assert records[0].levelno == logging.WARNING, records[0]
        assert records[0].exc_info is None, 'logged with a traceback'
        assert 'channel 2' in records[0].getMessage() and 'paused' in records[0].getMessage()


@pytest.mark.parametrize('error', [
    http_error(discord.HTTPException, 503, 0),
    http_error(discord.DiscordServerError, 500, 0),
    aiohttp.ClientConnectionError('connection reset'),
    asyncio.TimeoutError(),
], ids=['http_503', 'server_error', 'aiohttp', 'timeout'])
async def test_transient_fetch_error_retries_next_tick(caplog, error):
    with tempfile.TemporaryDirectory(prefix='quillbot_scheduler_test_') as temp_dir:
        bot = FakeBot(UncachedGuild(), fetch_results=[error, object()])
        scheduler, store, job, prompted = make_scheduler(temp_dir, bot)
        with caplog.at_level(logging.WARNING, logger='cogs.scheduler'), \
                patch('cogs.scheduler.asyncio.to_thread', run_synchronously):
            await tick(scheduler)
            after_failure = store.get(1, job['id'])
            await tick(scheduler)

        assert after_failure['status'] == 'active', after_failure
        assert after_failure['fire_count'] == 0, after_failure
        assert bot.fetched == [2, 2], bot.fetched
        assert prompted == [job['id']], prompted
        updated = store.get(1, job['id'])
        assert updated['status'] == 'active' and updated['fire_count'] == 1, updated
        records = [r for r in caplog.records if r.name == 'cogs.scheduler']
        assert len(records) == 1 and 'will retry' in records[0].getMessage(), [r.getMessage() for r in records]
        assert records[0].exc_info is None, 'logged with a traceback'
