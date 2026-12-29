# Model alerts

The bot watches the model lists of AI providers and posts in a channel or forum when a new model shows up, with its price, context and where it is available.

It reads the providers' **APIs**, not their news pages or changelogs: a model is new when an API starts listing it. No LLM call is involved.

With a free [Artificial Analysis](https://artificialanalysis.ai/) key, it also posts [each model's benchmark scores](#artificial-analysis-scores), with a chart, when they come out.

Code: `core/model_sources.py` (one adapter per API), `core/model_scores.py` (the chart) and `cogs/model_watch.py` (comparing, storing, posting).

## Turning it on

In Discord, with **Manage Server**:

1. `/config servidor` → **Canal de alertas de modelos** → the channel (`#canal`), or a forum for [one post per alert](#in-a-forum).
2. Optional: `/config servidor` → **Alertas de modelos** → which models to be told about.
3. Optional: `/config servidor` → **Modelos não confirmados** → `sim`, to also hear about models only resellers list ([below](#unconfirmed-models)).
4. `/modelos` to check that the bot can post there and that each source is being read.

Nothing is read until some server sets a channel. The first read happens within a minute and only records what already exists, so no alert comes out of it.

| `model_alerts` | What is posted |
|---|---|
| `major` (default) | Text and realtime models from the major labs |
| `major_media` | The same labs, plus image, video, audio and embedding models |
| `all` | Any model from any lab |
| `off` | Nothing |

The major labs are OpenAI, Anthropic, Google, Meta, xAI, Mistral, DeepSeek, Alibaba (Qwen), Z.ai, Moonshot AI and MiniMax (`LABS` in `core/model_sources.py`).

Replaying the 28 days up to 2026-12-24 through the sources that need no key gave 15 messages with `major`, 22 with `major_media` and 75 with `all`.

## What an alert looks like

> **🆕 Anthropic: Claude Opus 5.6**
> `claude-opus-5-6` · `anthropic/claude-opus-5.6`
> Texto · 1M de contexto · US$ 4 entrada / US$ 20 saída por 1M tokens
> Lançado em 21/12/2026
> Disponível em: Anthropic API, OpenRouter, Vercel AI Gateway
> Também em: Poe, Venice

- Models one lab releases together come in one message.
- The same model in several sources is **one** alert. When another source lists it later, the bot edits the message (for 7 days) instead of posting again.
- Nobody is pinged.

## Artificial Analysis scores

Artificial Analysis benchmarks models independently, usually some hours or days after a launch. To turn this on, create a free key in its [Data API](https://artificialanalysis.ai/data-api), set `MODEL_WATCH_ARTIFICIAL_ANALYSIS_KEY` and restart the bot.

When a model the bot announced in the last 30 days gets its Intelligence Index, the bot posts its scores: in the alert's own forum post, or as a reply to the alert in a normal channel.

> **📊 Artificial Analysis: Claude Opus 5.6**
> **Claude Opus 5.6**
> Intelligence Index **65**, 1º de 43 modelos · US$ 11,54 por tarefa · 123 tokens/s
> Por esforço de raciocínio: max 65 · xhigh 62 · high 61

- **The chart** has the index, the cost per task and the speed of the new model, in color, next to the best model of each major lab (and of its own lab), in gray. Below them, the index of each area: finance, strategy, legal, health, engineering and economics. What wasn't measured is left out.
- A model tested at several reasoning efforts counts once, by its best one.
- Models of the same alert whose scores come together share a message. When more efforts or numbers of a model come out, the bot edits it (for 7 days).
- Only servers that got the alert get the scores, so `model_alerts` filters them too.
- After turning it on, alerts of the last 30 days that already have scores get them at once.
- Only language models: its image, video and speech rankings are separate lists, which the bot doesn't read.

**As a source:** it can also announce a model of any lab, if it lists one before the APIs do. The alert then says `Listado em: Artificial Analysis`, and is edited when an API or a catalog has the model. It uses names of its own, which the bot matches to the ones it knows; one written too differently could come out as a second alert.

**Permissions:** Attach Files, and in a forum also Send Messages in Threads. `/modelos` says if one is missing.

**Limits:** the free key allows 100 requests a day and a read takes one per page of the list (2 today), so it is read once an hour instead of every `MODEL_WATCH_INTERVAL_MINUTES`.

**Font:** the chart uses DejaVu, which the Docker image has. Without Docker, install it (`apt install fonts-dejavu-core`) or the chart comes out without accents.

## In a forum

If the channel is a forum, each alert opens a post of its own, so people can discuss a launch in one place. Everything else works the same: filters, edits, unconfirmed models.

- **Title:** the lab and the models, e.g. `Anthropic: Claude Opus 5.6`. Unconfirmed ones start with `❔`. Later edits change the message, not the title or the tags.
- **Tags:** the bot applies the forum's tags whose name matches the alert (up to 5). It never creates tags. Case, accents and emoji in the name don't matter.

  | Tag for | Names |
  |---|---|
  | Lab | `OpenAI`, `Anthropic`, `Google`, `Meta`, `xAI`, `Mistral`, `DeepSeek`, `Qwen` or `Alibaba`, `Z.ai`, `Moonshot`, `MiniMax`, or any other lab's name with `all` |
  | Kind | `Texto`, `Tempo real`, `Imagem`, `Vídeo`, `Áudio`, `Embedding`, `Outro` |
  | Unconfirmed | `Não confirmado` |

- **Required tags:** if the forum requires a tag on every post, have one for each kind your filter includes (`Texto` and `Tempo real` with `major`). `/modelos` warns when some alert could end up without a tag. Such an alert waits up to 24 hours for one.
- **Pins:** the bot pins what it posts there (the alert and the scores), so they stay at hand when the conversation grows. It needs the **Pin Messages** permission; until it has it, the messages wait, and `/modelos` warns. Alerts posted before this existed are pinned too, except in posts that are already closed.
- **Talking to the bot:** it doesn't answer every message in these posts, as it does in the threads it opens for a conversation. Mention it, reply to one of its answers or call it by name, and it answers knowing the whole alert, price included.
- **Closed posts:** Discord doesn't let messages in an archived post be edited, so closing one within 7 days stops its updates.

Discord only lets [Community servers](https://support.discord.com/hc/en-us/articles/6208479917079) create forums. To go back to a normal channel, just change the setting; posts already made stay where they are.

## Unconfirmed models

Off by default (`model_alerts_unconfirmed`). A model that appears only in sources that can't announce it (a reseller, or a cloud hosting another lab's model) is posted as:

> **❔ Não confirmado OpenAI: gpt-9**
> `gpt-9`
> Texto
> Visto em: Poe, Venice

- It is posted after an hour, because resellers often list a launch minutes before the catalogs do. If a catalog or the lab lists it in that hour, only the normal alert goes out.
- If that happens later, the normal alert goes out too and the unconfirmed message is marked **✅ Confirmado depois**.
- The lab and the kind are guessed from the name, and `model_alerts` filters them as usual.
- Speed tiers of a known model (`…-fast`) and community versions (`uncensored`, `unrestricted`, `abliterated`, `heretic`) are left out.
- Expect false alarms: a known model under another name, or an old model a reseller only now added.

## Sources

Sources without a key work out of the box. The others start working when you set their variable and restart the bot.

| Source | Name in `MODEL_WATCH_SOURCES` | Variable | Can announce |
|---|---|---|---|
| OpenRouter | `openrouter` | none | any lab |
| Vercel AI Gateway | `vercel` | none | any lab |
| Hugging Face | `huggingface` | none | Qwen, DeepSeek, Mistral, Z.ai, Moonshot, MiniMax, Meta, OpenAI |
| OpenAI API | `openai` | `MODEL_WATCH_OPENAI_KEY` | OpenAI |
| Anthropic API | `anthropic` | `MODEL_WATCH_ANTHROPIC_KEY` | Anthropic |
| Google AI Studio (Gemini API) | `gemini` | `MODEL_WATCH_GEMINI_KEY` | Google |
| xAI API | `xai` | `MODEL_WATCH_XAI_KEY` | xAI |
| Mistral API | `mistral` | `MODEL_WATCH_MISTRAL_KEY` | Mistral |
| DeepSeek API | `deepseek` | `MODEL_WATCH_DEEPSEEK_KEY` | DeepSeek |
| Alibaba Model Studio | `qwen` | `MODEL_WATCH_QWEN_KEY` | Alibaba (Qwen) |
| Z.ai API | `zai` | `MODEL_WATCH_ZAI_KEY` | Z.ai |
| Moonshot API | `moonshot` | `MODEL_WATCH_MOONSHOT_KEY` | Moonshot AI |
| Vertex AI (Model Garden) | `vertex` | `MODEL_WATCH_VERTEX_PROJECT` + Google credentials | Google |
| Amazon Bedrock | `bedrock` | `MODEL_WATCH_BEDROCK_KEY` | Amazon |
| Artificial Analysis | `artificial_analysis` | `MODEL_WATCH_ARTIFICIAL_ANALYSIS_KEY` | any lab (language models) |
| Requesty, Kilo, Poe, Novita, Venice, Chutes, NVIDIA NIM, DeepInfra | `requesty`, `kilo`, `poe`, `novita`, `venice`, `chutes`, `nvidia`, `deepinfra` | none | nothing (only unconfirmed models) |

**Can announce** is whose models a source may start an alert about. Clouds and resellers add old models from other labs all the time, which would look like launches. Those only show up in the "Disponível em" and "Também em" lines of a model that its own lab's API or a catalog announced, or as an [unconfirmed model](#unconfirmed-models) in servers that ask for them.

### Keys

- The variables are separate from the bot's own `OPENAI_API_KEY`, which usually holds the key of whatever `OPENAI_BASE_URL` points at (OpenRouter by default).
- The bot only calls the list endpoints, which generate nothing. Where the provider allows it, use a key that can only read models.
- An API lists what **your** account can use. A model your account has no access to doesn't show up there.
- Fine-tuned models of your account, which some providers include in the same list, are never announced.
- **Alibaba Model Studio** keys belong to a region. The default endpoint is the international one; for another, set `MODEL_WATCH_QWEN_URL` to the full `…/api/v1/models` address.
- **Amazon Bedrock** takes a [Bedrock API key](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html), allowed to call `bedrock:ListFoundationModels`. The list is per region: `MODEL_WATCH_BEDROCK_REGION`, `us-east-1` by default.

### Vertex AI

This API refuses API keys and needs a Google Cloud service account. To follow only Google's own models, an AI Studio key is simpler. Vertex adds *when a model arrives on Vertex*.

1. In a project with the Vertex AI API enabled, create a service account with the **Vertex AI User** and **Service Usage Consumer** roles, and download its JSON key.
2. Put the file where the bot can read it. With Docker, `./data/` is already mounted, ignored by git and kept out of the image (`.dockerignore`).
3. Set:
   ```env
   MODEL_WATCH_VERTEX_PROJECT=my-project-id
   GOOGLE_APPLICATION_CREDENTIALS=/app/data/gcp-service-account.json
   ```

## Settings

| Variable | Default | Description |
|---|---|---|
| `MODEL_WATCH_ENABLED` | `true` | Load the feature and `/modelos` |
| `MODEL_WATCH_INTERVAL_MINUTES` | `10` | Minutes between reads (minimum 5) |
| `MODEL_WATCH_SOURCES` | empty | Comma-separated sources to read; empty = all of them |
| `MODEL_WATCH_DB_PATH` | `data/model_watch.db` | SQLite store |

## How it decides a model is new

1. Every source is read at the same time. One that fails keeps its last good list and shows its error in `/modelos`.
2. Each ID becomes a name shared by all sources: `:free`/`:batch` variants, a first version (`-001`, `-v1`), snapshot dates and weight precision are dropped, so `anthropic/claude-opus-5.6:batch` and `claude-opus-5-6-20261221` are both `claudeopus56`. Moving aliases (`…-latest`) are skipped. A model is identified by its lab and that name.
3. A model no source had before is new, unless:
   - it is the source's first read, or the first after 7 days without it (everything would be new);
   - more than 20 models and more than a quarter of the source's list are new at once (it changed its IDs);
   - the source dates it more than 45 days back (an old model it only now lists).

   A launch of the last 3 days that was only recorded this way is still announced when another source lists it.
4. New models stay pending until every server that wants them has the message, so a restart, an outage, an archived thread, a missing tag or a missing permission delays the alert instead of losing it. After 24 hours it gives up.

Worth knowing:

- A new dated snapshot of a known model (`gpt-4o-2024-11-20`) is **not** a new model. A preview and its final release are two.
- When a source doesn't say what a model does (text, image…), the bot guesses from its ID. If a catalog later says otherwise, the bot corrects it and alerts the servers whose filter had left it out.
- Hugging Face repos are recorded only once they have a type tag, so an alert can come a little after the repo is created. Classifiers and rerankers there are left out, even with `all`.

## When something looks wrong

`/modelos` shows each source as one of:

| Mark | Meaning |
|---|---|
| 🟢 | Read; how many models it lists and when |
| 🔴 | Last read failed, with the reason. `confira a credencial` means the key was refused |
| 🔑 | Its variable isn't set |
| ⏳ | Not read yet (no server has a channel set, or the bot just started) |

The same errors go to the bot's log with the `[models]` prefix, once per change.

## Adding a source

1. Write `async def _name(session) -> list[Entry]` in `core/model_sources.py`. Return the **whole** list or raise `SourceError`: with a partial one, the missing models would look new on the next read. An API in OpenAI's format needs no code: use `_lab_api(url, key, lab)`, or `_reseller(url)`. Set `guessed=True` on an entry whose kind you took from its ID.
2. Add it to `SOURCES`. `labs` is whose models it may announce: `None` for any, an empty set for none. For a source with a key, use `_keyed` and add its name to `MODEL_WATCH_KEYS` in `config.py`.
3. Add its response shape to `tests/test_model_sources.py`, and its row to the table above.
