import os
import asyncio
import inspect
import logging
import resource

import numpy as np

from telethon import TelegramClient, events
from telethon.sessions import StringSession
from telethon.errors import SessionPasswordNeededError, PhoneCodeInvalidError

from pytgcalls import PyTgCalls, filters
from pytgcalls.exceptions import NotInCallError
from pytgcalls.types import (
    Device,
    Direction,
    ExternalMedia,
    MediaStream,
    RecordStream,
    StreamFrames,
)
from pytgcalls.types.raw import AudioParameters

try:
    from ntgcalls import ConnectionNotFound as NtConnectionNotFound
except Exception:
    NtConnectionNotFound = None


# ==========================================
# CONFIGURATION (FIXED SOURCE + DEFAULTS)
# ==========================================

API_ID = int(os.getenv("API_ID", "33847972"))
API_HASH = os.getenv("API_HASH", "a3497ce74ac32988fc5e94b1bf04f3df")
BOT_TOKEN = os.getenv("BOT_TOKEN", "9150837871:AAGd5kTDA2godjVqVhzrMmbMlY8vsI1oq6Y")

OWNER_SESSION = os.getenv("OWNER_SESSION", "1BVtsOHgBuyd9n82q9blNZSfWIIhQsrloQJ1bBB-lkNzryn_jEkRmbGa1pFHg-B9Sqe5QmWd90DukPOJsd2_iWDBDJhEOmwL719l2uQOGjJua99WyTL-OxhZmY5wppddEh701WcznpK49Ty-FCOAuty7kSO-3PnIBgiUqetAGp9nckYxENcMuPcGm9jtC62WgHbBuLFW9QDb8mKuw-bhCbEvAAsTmRfI25OcVbHGRA5I_RNxTzGpdx92nij9ssIwb4PlOKRJ_wu8xzQkICuMwC3MW28HH0mkPKzKlZVTdIvJxctVBwuTgnanFvs3ul5cFiatWRCNMZSfEV7ebsvs3eX1DlPbOf-8=").strip()
SESSION_FILE = os.getenv("SESSION_FILE", "user_session.txt")

FIXED_SOURCE_CHAT_ID = int(os.getenv("SOURCE_CHAT_ID", "-1004340503623"))

DEFAULT_LOUD_DB = 60.0
MIN_LOUD_DB = 0.0
MAX_LOUD_DB = 60.0

DEFAULT_BOOST = 9
MIN_BOOST = 1
MAX_BOOST = 10

DEFAULT_ECHO_LEVEL = 5
MIN_ECHO_LEVEL = 1
MAX_ECHO_LEVEL = 5

DEFAULT_VOLUME = 1300
MIN_VOLUME = 0
MAX_VOLUME = 2500

SAMPLE_RATE = 48000
CHANNELS = 2
ECHO_DELAY_MS = 220

AUDIO_PARAMETERS = AudioParameters(
    bitrate=SAMPLE_RATE,
    channels=CHANNELS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

log = logging.getLogger("VC-RELAY")

if not API_ID or not API_HASH or not BOT_TOKEN:
    raise SystemExit(
        "Missing API_ID, API_HASH or BOT_TOKEN environment variable."
    )


# ==========================================
# CLIENTS & STATE
# ==========================================

bot = TelegramClient("login_bot_session", API_ID, API_HASH)
user_client: TelegramClient | None = None
calls: PyTgCalls | None = None

login_states: dict[int, dict] = {}

state = {
    "active": False,
    "source_joined": False,
    "source": FIXED_SOURCE_CHAT_ID,
    "target": None,
    "loud_db": DEFAULT_LOUD_DB,
    "boost": DEFAULT_BOOST,
    "echo": True,
    "echo_level": DEFAULT_ECHO_LEVEL,
    "volume": DEFAULT_VOLUME,
}

ECHO_SAMPLES = int(SAMPLE_RATE * ECHO_DELAY_MS / 1000)
echo_buffer = np.zeros((ECHO_SAMPLES, CHANNELS), dtype=np.float32)
echo_position = 0

audio_lock = asyncio.Lock()
user_lock = asyncio.Lock()
frame_counter = 0


# ==========================================
# COMPATIBILITY & CALL HELPERS
# ==========================================

def log_thread_limits():
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        log.info("Thread/Proc limit (RLIMIT_NPROC) -> soft=%s, hard=%s", soft, hard)
    except Exception:
        pass


async def maybe_await(result):
    if asyncio.iscoroutine(result) or asyncio.isfuture(result):
        return await result
    return result


async def safe_leave_call(u_calls: PyTgCalls | None, chat_id: int | None):
    if u_calls is None or chat_id is None:
        return
    try:
        await maybe_await(u_calls.leave_call(chat_id))
    except NotInCallError:
        pass
    except Exception as exc:
        if NtConnectionNotFound is not None and isinstance(exc, NtConnectionNotFound):
            return
        if "ConnectionNotFound" in type(exc).__name__ or "not found" in str(exc).lower():
            return
        log.exception("Failed to leave VC %s", chat_id)


def build_stream_frame_filter():
    try:
        sig = inspect.signature(filters.stream_frame)
        params = list(sig.parameters.keys())
        if len(params) >= 2:
            return filters.stream_frame(Direction.INCOMING, Device.MICROPHONE)
        return filters.stream_frame()
    except Exception:
        return filters.stream_frame()


def extract_pcm_bytes(item) -> bytes | None:
    if isinstance(item, (bytes, bytearray, memoryview)):
        raw = bytes(item)
        return raw if len(raw) > 0 else None
    for attr in ("frame", "data", "pcm", "buffer", "raw_data"):
        val = getattr(item, attr, None)
        if isinstance(val, (bytes, bytearray, memoryview)):
            raw = bytes(val)
            if len(raw) > 0:
                return raw
    return None


def extract_frames_list(update) -> list[bytes]:
    result: list[bytes] = []
    if update is None:
        return result

    if isinstance(update, (bytes, bytearray, memoryview)):
        raw = bytes(update)
        return [raw] if raw else []

    frames_attr = getattr(update, "frames", None)
    if frames_attr is not None:
        if isinstance(frames_attr, (list, tuple)):
            for item in frames_attr:
                pcm = extract_pcm_bytes(item)
                if pcm:
                    result.append(pcm)
        else:
            pcm = extract_pcm_bytes(frames_attr)
            if pcm:
                result.append(pcm)

    if not result:
        single = extract_pcm_bytes(update)
        if single:
            result.append(single)

    return result


async def push_audio_frame(u_calls: PyTgCalls, chat_id: int, pcm_bytes: bytes):
    try:
        res = u_calls.send_frame(chat_id, Device.MICROPHONE, pcm_bytes)
        return await maybe_await(res)
    except TypeError:
        pass

    try:
        res = u_calls.send_frame(chat_id, pcm_bytes)
        return await maybe_await(res)
    except TypeError:
        pass

    try:
        sf = StreamFrames(chat_id=chat_id, frames=[pcm_bytes])
        res = u_calls.send_frame(sf)
        return await maybe_await(res)
    except Exception:
        res = u_calls.send_frame(chat_id, Device.MICROPHONE, pcm_bytes)
        return await maybe_await(res)


async def start_recording_safe(u_calls: PyTgCalls, chat_id: int):
    try:
        res = await maybe_await(u_calls.record(chat_id, RecordStream(True, AUDIO_PARAMETERS)))
        log.info("RECORD OK for %s -> %r", chat_id, res)
    except TypeError:
        try:
            res = await maybe_await(u_calls.record(chat_id, RecordStream(True)))
            log.info("RECORD OK (default stream) for %s -> %r", chat_id, res)
        except Exception as e:
            log.warning("RECORD failed for %s: %s", chat_id, e)
    except Exception as e:
        log.warning("RECORD failed for %s: %s", chat_id, e)


async def join_vc_low_thread(
    u_client: TelegramClient,
    u_calls: PyTgCalls,
    chat_id: int,
    *,
    enable_record: bool = False,
    retries: int = 1,
    delay: float = 2.5,
):
    try:
        await u_client.get_entity(chat_id)
    except Exception:
        pass

    last_err = None
    total_attempts = retries + 1
    for attempt in range(1, total_attempts + 1):
        try:
            await maybe_await(
                u_calls.play(
                    chat_id,
                    MediaStream(ExternalMedia.AUDIO, AUDIO_PARAMETERS),
                )
            )
            if enable_record:
                await start_recording_safe(u_calls, chat_id)
            return
        except Exception as e:
            last_err = e
            log.warning(
                "VC join attempt %s/%s failed for %s: %s",
                attempt,
                total_attempts,
                chat_id,
                e,
            )
            await safe_leave_call(u_calls, chat_id)
            if attempt < total_attempts:
                await asyncio.sleep(delay)

    raise last_err


async def ensure_source_joined(u_client: TelegramClient, u_calls: PyTgCalls) -> tuple[bool, str]:
    src = state["source"]
    if not src:
        return False, "Source chat ID set nahi hai."

    if state["source_joined"]:
        return True, f"Source `{src}` already joined."

    try:
        await join_vc_low_thread(u_client, u_calls, src, enable_record=True, retries=1)
        state["source_joined"] = True
        log.info("Joined fixed source VC: %s", src)
        return True, f"Joined source VC `{src}`."
    except Exception as e:
        state["source_joined"] = False
        log.exception("Failed to join fixed source VC %s", src)
        return False, str(e)


# ==========================================
# SESSION STORAGE HELPERS
# ==========================================

def load_saved_session() -> str:
    if OWNER_SESSION:
        return OWNER_SESSION
    env_sess = os.getenv("SESSION_STRING", "").strip()
    if env_sess:
        return env_sess
    if os.path.exists(SESSION_FILE):
        with open(SESSION_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""


def save_session_string(sess: str) -> None:
    with open(SESSION_FILE, "w", encoding="utf-8") as f:
        f.write(sess.strip())


# ==========================================
# AUDIO PROCESSING (LOUD dB + BOOST + ECHO + VOLUME — NO LIMITER)
# ==========================================

def reset_audio():
    global echo_buffer, echo_position, frame_counter
    echo_buffer = np.zeros((ECHO_SAMPLES, CHANNELS), dtype=np.float32)
    echo_position = 0
    frame_counter = 0


def get_loud_multiplier(db_val: float) -> float:
    clamped = max(MIN_LOUD_DB, min(MAX_LOUD_DB, float(db_val)))
    return float(10.0 ** (clamped / 20.0))


def get_boost_multiplier(level: int) -> float:
    clamped = max(MIN_BOOST, min(MAX_BOOST, int(level)))
    return float(clamped)


def get_echo_params(level: int) -> tuple[float, float]:
    clamped = max(MIN_ECHO_LEVEL, min(MAX_ECHO_LEVEL, int(level)))
    ratio = (clamped - 1) / float(MAX_ECHO_LEVEL - 1)
    feedback = 0.04 + (ratio * 0.68)
    mix = 0.04 + (ratio * 0.66)
    return feedback, mix


def process_audio(raw_audio: bytes) -> bytes:
    global echo_buffer, echo_position

    samples = np.frombuffer(raw_audio, dtype=np.int16)
    usable = len(samples) - (len(samples) % CHANNELS)
    if usable == 0:
        return raw_audio

    audio = samples[:usable].astype(np.float32).reshape(-1, CHANNELS)
    num_samples = len(audio)

    loud_mult = get_loud_multiplier(state["loud_db"])
    boost_mult = get_boost_multiplier(state["boost"])
    vol_mult = state["volume"] / 100.0

    audio = audio * loud_mult * boost_mult * vol_mult

    if state["echo"]:
        feedback, mix = get_echo_params(state["echo_level"])
        offset = 0
        while offset < num_samples:
            count = min(num_samples - offset, ECHO_SAMPLES)
            positions = (echo_position + np.arange(count)) % ECHO_SAMPLES

            dry = audio[offset:offset + count]
            delayed = echo_buffer[positions].copy()

            echo_buffer[positions] = np.clip(
                dry + (delayed * feedback),
                -32768.0 * 32.0,
                32767.0 * 32.0,
            )
            audio[offset:offset + count] = dry + (delayed * mix)

            echo_position = (echo_position + count) % ECHO_SAMPLES
            offset += count

    # Limiter OFF: direct hard clip only
    clipped = np.clip(audio, -32768.0, 32767.0)
    return clipped.astype(np.int16).tobytes()


# ==========================================
# USERBOT VC & COMMAND HANDLERS
# ==========================================

async def relay_frames_from_update(u_calls: PyTgCalls, update):
    global frame_counter

    if not state["active"]:
        return

    update_chat_id = getattr(update, "chat_id", None)
    if update_chat_id is not None and update_chat_id != state["source"]:
        return

    target = state["target"]
    if target is None:
        return

    pcm_list = extract_frames_list(update)
    if not pcm_list:
        return

    async with audio_lock:
        try:
            for raw_pcm in pcm_list:
                processed = process_audio(raw_pcm)
                await push_audio_frame(u_calls, target, processed)

                frame_counter += 1
                if frame_counter % 25 == 1:
                    log.info(
                        "Relayed frame #%s | src=%s -> tgt=%s | loud=%sdB | boost=%s | echo=%s(%s) | vol=%s%%",
                        frame_counter,
                        state["source"],
                        target,
                        state["loud_db"],
                        state["boost"],
                        state["echo"],
                        state["echo_level"],
                        state["volume"],
                    )
        except Exception:
            log.exception("Audio relay processing failed")


async def attach_user_handlers(u_client: TelegramClient, u_calls: PyTgCalls):
    stream_filter = build_stream_frame_filter()

    @u_calls.on_update()
    async def debug_all_updates(_: PyTgCalls, update):
        upd_type = type(update).__name__
        chat_id = getattr(update, "chat_id", None)
        frames = getattr(update, "frames", None)
        if upd_type != "UpdatedGroupCallParticipant":
            log.info(
                "PYTGCALLS UPDATE -> type=%s | chat_id=%s | has_frames=%s | len_frames=%s",
                upd_type,
                chat_id,
                frames is not None,
                len(frames) if hasattr(frames, "__len__") else None,
            )

        if upd_type == "ChatUpdate":
            if chat_id == state["source"]:
                state["source_joined"] = False
                state["active"] = False
            elif chat_id == state["target"]:
                state["target"] = None
                state["active"] = False

        if frames is not None or upd_type == "StreamFrames":
            await relay_frames_from_update(u_calls, update)

    @u_calls.on_update(stream_filter)
    async def audio_handler(_: PyTgCalls, update):
        await relay_frames_from_update(u_calls, update)

    @u_client.on(
        events.NewMessage(
            outgoing=True,
            pattern=r"^\.forward\s+(-?\d+)$",
        )
    )
    async def forward_handler(event):
        source = state["source"]
        target = int(event.pattern_match.group(1))

        if target == source:
            await event.reply("❌ Target GC fixed Source GC (`-1004340503623`) se alag hona chahiye.")
            return

        msg = await event.reply(f"⏳ Connecting to target VC `{target}`...")

        try:
            ok_src, err_src = await ensure_source_joined(u_client, u_calls)
            if not ok_src:
                await msg.edit(f"❌ **Source VC join fail**\n\n`{err_src[:1200]}`")
                return

            prev_target = state["target"]
            if prev_target is not None and prev_target != target:
                await safe_leave_call(u_calls, prev_target)

            await join_vc_low_thread(u_client, u_calls, target, enable_record=False, retries=1)
            reset_audio()

            state["target"] = target
            state["active"] = True

            log.info("Relay active: fixed src=%s -> tgt=%s", source, target)

            await msg.edit(
                "🟢 **VC RELAY SET & ACTIVE**\n\n"
                f"📌 Fixed Source: `{source}` (Joined)\n"
                f"🎯 Target GC: `{target}` (Joined)\n"
                f"🔊 Loud: `+{state['loud_db']:.1f} dB`\n"
                f"🔥 Boost: `{state['boost']}/{MAX_BOOST}`\n"
                f"🔁 Echo: `{'ON' if state['echo'] else 'OFF'}` (`{state['echo_level']}/{MAX_ECHO_LEVEL}`)\n"
                f"📢 Volume: `{state['volume']}%`\n"
                "🚫 Limiter: `OFF`\n\n"
                "Target se hatne ke liye `.stopvc` use karein."
            )
        except Exception as error:
            state["active"] = False
            log.exception("Failed to join target VC %s", target)
            await safe_leave_call(u_calls, target)
            state["target"] = None
            await msg.edit(f"❌ **Target VC join fail**\n\n`{str(error)[:1200]}`")

    @u_client.on(
        events.NewMessage(
            outgoing=True,
            pattern=r"^\.stopvc$",
        )
    )
    async def stopvc_handler(event):
        target = state["target"]
        was_running = state["active"] or target is not None

        state["active"] = False
        state["target"] = None

        async with audio_lock:
            await safe_leave_call(u_calls, target)

        reset_audio()

        if not was_running:
            await event.reply(
                f"⚪ Koi active target VC nahi hai.\n"
                f"📌 Fixed Source: `{state['source']}` (Joined: `{'Yes' if state['source_joined'] else 'No'}`)"
            )
            return

        await event.reply(
            "🛑 **TARGET VC DISCONNECTED (`.stopvc`)**\n\n"
            f"Target `{target}` se hat gaya.\n"
            f"📌 Fixed Source `{state['source']}` mein abhi bhi joined hai."
        )

    @u_client.on(
        events.NewMessage(
            outgoing=True,
            pattern=r"^\.loud(?:\s+(-?\d+(?:\.\d+)?))?$",
        )
    )
    async def loud_handler(event):
        value = event.pattern_match.group(1)
        if not value:
            await event.reply(f"🔊 Current Loud: **`+{state['loud_db']:.1f} dB`**")
            return

        db_val = float(value)
        if not MIN_LOUD_DB <= db_val <= MAX_LOUD_DB:
            await event.reply(f"❌ Loud `{MIN_LOUD_DB:.0f}` se `{MAX_LOUD_DB:.0f} dB` ke beech rakhein.")
            return

        state["loud_db"] = db_val
        await event.reply(f"🔊 Loud updated: **`+{db_val:.1f} dB`**")

    @u_client.on(
        events.NewMessage(
            outgoing=True,
            pattern=r"^\.boost(?:\s+(\d+))?$",
        )
    )
    async def boost_handler(event):
        value = event.pattern_match.group(1)
        if not value:
            await event.reply(f"🔥 Current Boost: **`{state['boost']}/{MAX_BOOST}`**")
            return

        lvl = int(value)
        if not MIN_BOOST <= lvl <= MAX_BOOST:
            await event.reply(f"❌ Boost `{MIN_BOOST}` se `{MAX_BOOST}` ke beech rakhein.")
            return

        state["boost"] = lvl
        await event.reply(f"🔥 Boost updated: **`{lvl}/{MAX_BOOST}`**")

    @u_client.on(
        events.NewMessage(
            outgoing=True,
            pattern=r"^\.echo(?:\s+(on|off|[1-5]))?$",
        )
    )
    async def echo_handler(event):
        value = event.pattern_match.group(1)
        if not value:
            await event.reply(
                f"🔁 Echo: `{'ON' if state['echo'] else 'OFF'}` | Level: **`{state['echo_level']}/{MAX_ECHO_LEVEL}`**"
            )
            return

        if value == "on":
            state["echo"] = True
            await event.reply(f"🔁 Echo: `ON` | Level: **`{state['echo_level']}/{MAX_ECHO_LEVEL}`**")
        elif value == "off":
            state["echo"] = False
            await event.reply("🔁 Echo: `OFF`")
        else:
            lvl = int(value)
            state["echo"] = True
            state["echo_level"] = lvl
            await event.reply(f"🔁 Echo updated: **`{lvl}/{MAX_ECHO_LEVEL}`**")

    @u_client.on(
        events.NewMessage(
            outgoing=True,
            pattern=r"^\.volume(?:\s+(\d+))?$",
        )
    )
    async def volume_handler(event):
        value = event.pattern_match.group(1)
        if not value:
            await event.reply(f"📢 Current Volume: `{state['volume']}%`")
            return

        vol = int(value)
        if not MIN_VOLUME <= vol <= MAX_VOLUME:
            await event.reply(f"❌ Volume `{MIN_VOLUME}` se `{MAX_VOLUME}%` ke beech rakhein.")
            return

        state["volume"] = vol
        await event.reply(f"📢 Volume updated: `{vol}%`")

    @u_client.on(
        events.NewMessage(
            outgoing=True,
            pattern=r"^\.status$",
        )
    )
    async def status_handler(event):
        await event.reply(
            f"{'🟢' if state['active'] else '⚪'} **VC RELAY STATUS**\n\n"
            f"Relay Active: `{state['active']}`\n"
            f"Fixed Source: `{state['source']}` (Joined: `{state['source_joined']}`)\n"
            f"Target GC: `{state['target']}`\n"
            f"Loud: `+{state['loud_db']:.1f} dB`\n"
            f"Boost: `{state['boost']}/{MAX_BOOST}`\n"
            f"Echo: `{'ON' if state['echo'] else 'OFF'}` (`{state['echo_level']}/{MAX_ECHO_LEVEL}`)\n"
            f"Volume: `{state['volume']}%`\n"
            f"Frames Relayed: `{frame_counter}`\n"
            "Limiter: `OFF`"
        )

    @u_client.on(
        events.NewMessage(
            outgoing=True,
            pattern=r"^\.vchelp$",
        )
    )
    async def help_handler(event):
        await event.reply(
            "**VC AUDIO RELAY COMMANDS**\n\n"
            "`.forward TARGET_GC_ID` - Target VC mein join karke relay start karein\n"
            "`.stopvc` - Target VC se hat jayein (Source VC joined rahega)\n"
            f"`.loud 0-{MAX_LOUD_DB:.0f}` - Set loud dB (Default `+{DEFAULT_LOUD_DB:.0f} dB`)\n"
            f"`.boost {MIN_BOOST}-{MAX_BOOST}` - Set boost level (Default `{DEFAULT_BOOST}`)\n"
            f"`.echo {MIN_ECHO_LEVEL}-{MAX_ECHO_LEVEL}` - Set echo level (Default `{DEFAULT_ECHO_LEVEL}`) or on/off\n"
            f"`.volume {MIN_VOLUME}-{MAX_VOLUME}` - Set volume gain (Default `{DEFAULT_VOLUME}%`)\n"
            "`.status` - Relay status\n"
            "`.vchelp` - Help"
        )


async def start_userbot_from_session(session_str: str) -> tuple[bool, str]:
    global user_client, calls

    async with user_lock:
        try:
            state["active"] = False
            state["source_joined"] = False
            state["target"] = None

            if calls is not None:
                try:
                    await maybe_await(calls.stop())
                except Exception:
                    pass
                calls = None

            if user_client is not None:
                try:
                    await user_client.disconnect()
                except Exception:
                    pass
                user_client = None

            u_client = TelegramClient(
                StringSession(session_str),
                API_ID,
                API_HASH,
            )
            await u_client.connect()

            if not await u_client.is_user_authorized():
                await u_client.disconnect()
                return False, "Session authorized nahi hai."

            u_calls = PyTgCalls(u_client)
            await attach_user_handlers(u_client, u_calls)
            await maybe_await(u_calls.start())

            user_client = u_client
            calls = u_calls

            if state["source"]:
                ok_src, err_src = await ensure_source_joined(u_client, u_calls)
                if not ok_src:
                    log.warning("Initial source VC join skipped/failed: %s", err_src)

            me = await u_client.get_me()
            log.info("Userbot active: %s (%s)", me.first_name, me.id)
            return True, f"Logged in as **{me.first_name}** (`{me.id}`)"
        except Exception as e:
            log.exception("Failed to start userbot")
            return False, str(e)


# ==========================================
# LOGIN BOT HANDLERS (/start -> Number -> OTP -> 2FA)
# ==========================================

@bot.on(events.NewMessage(pattern=r"^/start$"))
async def bot_start_handler(event):
    uid = event.sender_id
    saved = load_saved_session()
    status_line = "✅ Saved/Owner session mil gaya." if saved else "⚠️ Abhi koi session login nahi hai."

    old = login_states.pop(uid, None)
    if old and old.get("client"):
        try:
            await old["client"].disconnect()
        except Exception:
            pass

    login_states[uid] = {"step": "waiting_phone"}

    await event.reply(
        "👋 **VC Relay Login Bot**\n\n"
        f"{status_line}\n\n"
        "User account login karne ke liye apna **Phone Number** bhejein (country code ke saath, jaise `+919876543210`):\n"
        "Cancel karne ke liye `/cancel` bhejein."
    )


@bot.on(events.NewMessage(pattern=r"^/cancel$"))
async def bot_cancel_handler(event):
    uid = event.sender_id
    st = login_states.pop(uid, None)
    if st and st.get("client"):
        try:
            await st["client"].disconnect()
        except Exception:
            pass
    await event.reply("❌ Login process cancel kar diya gaya.")


@bot.on(events.NewMessage(incoming=True))
async def bot_login_steps_handler(event):
    if not event.is_private:
        return

    text = (event.raw_text or "").strip()
    if text.startswith("/"):
        return

    uid = event.sender_id
    st = login_states.get(uid)
    if not st:
        return

    step = st.get("step")

    if step == "waiting_phone":
        phone = text.replace(" ", "")
        temp_client = TelegramClient(StringSession(), API_ID, API_HASH)
        await temp_client.connect()

        try:
            sent = await temp_client.send_code_request(phone)
            st["phone"] = phone
            st["phone_code_hash"] = sent.phone_code_hash
            st["client"] = temp_client
            st["step"] = "waiting_otp"

            await event.reply(
                "📩 **OTP bhej diya gaya hai!**\n\n"
                "Apna OTP bhejein (jaise `12345` ya `1 2 3 4 5`):"
            )
        except Exception as e:
            await temp_client.disconnect()
            login_states.pop(uid, None)
            await event.reply(f"❌ OTP bhejne mein error: `{e}`\nDobara `/start` karein.")

    elif step == "waiting_otp":
        code = text.replace(" ", "").replace("-", "")
        temp_client: TelegramClient = st["client"]

        try:
            await temp_client.sign_in(
                phone=st["phone"],
                code=code,
                phone_code_hash=st["phone_code_hash"],
            )

            sess_str = temp_client.session.save()
            save_session_string(sess_str)
            await temp_client.disconnect()
            login_states.pop(uid, None)

            ok, info = await start_userbot_from_session(sess_str)
            if ok:
                await event.reply(
                    f"✅ **Login Successful!**\n{info}\n\n"
                    f"Session `{SESSION_FILE}` mein save ho gaya hai.\n\n"
                    "**Aapka OWNER_SESSION:**\n"
                    f"`{sess_str}`\n\n"
                    "Ab `.forward TARGET_GC_ID` use kar sakte hain."
                )
            else:
                await event.reply(
                    f"⚠️ Session save ho gaya, par VC client start nahi hua: `{info}`\n\n"
                    f"**OWNER_SESSION:**\n`{sess_str}`"
                )

        except SessionPasswordNeededError:
            st["step"] = "waiting_2fa"
            await event.reply(
                "🔐 **2FA (Two-Step Verification) Password required hai.**\n\n"
                "Apna 2FA password bhejein:"
            )

        except PhoneCodeInvalidError:
            await event.reply("❌ Galat OTP! Sahi OTP bhejein ya `/cancel` karein.")

        except Exception as e:
            try:
                await temp_client.disconnect()
            except Exception:
                pass
            login_states.pop(uid, None)
            await event.reply(f"❌ Sign-in error: `{e}`\nDobara `/start` karein.")

    elif step == "waiting_2fa":
        password = text
        temp_client: TelegramClient = st["client"]

        try:
            await temp_client.sign_in(password=password)

            sess_str = temp_client.session.save()
            save_session_string(sess_str)
            await temp_client.disconnect()
            login_states.pop(uid, None)

            ok, info = await start_userbot_from_session(sess_str)
            if ok:
                await event.reply(
                    f"✅ **2FA ke saath Login Successful!**\n{info}\n\n"
                    f"Session `{SESSION_FILE}` mein save ho gaya hai.\n\n"
                    "**Aapka OWNER_SESSION:**\n"
                    f"`{sess_str}`\n\n"
                    "Ab `.forward TARGET_GC_ID` use kar sakte hain."
                )
            else:
                await event.reply(
                    f"⚠️ Session save ho gaya, par VC client start nahi hua: `{info}`\n\n"
                    f"**OWNER_SESSION:**\n`{sess_str}`"
                )

        except Exception as e:
            try:
                await temp_client.disconnect()
            except Exception:
                pass
            login_states.pop(uid, None)
            await event.reply(f"❌ 2FA login fail: `{e}`\nDobara `/start` karein.")


# ==========================================
# MAIN
# ==========================================

async def main():
    log_thread_limits()
    await bot.start(bot_token=BOT_TOKEN)
    bot_me = await bot.get_me()
    log.info("Login bot running as @%s (%s)", bot_me.username, bot_me.id)

    saved_session = load_saved_session()
    if saved_session:
        ok, info = await start_userbot_from_session(saved_session)
        log.info("Auto-start session result: %s | %s", ok, info)

    print(
        "\n"
        "=========================================\n"
        "   TELEGRAM VC RELAY + LOGIN BOT READY\n"
        "=========================================\n"
        f"Login Bot    : @{bot_me.username}\n"
        f"Fixed Source : {state['source']}\n"
        "PyTgCalls    : 3.0.1\n"
        "Audio        : PCM 48kHz Stereo\n"
        f"Default Loud : +{DEFAULT_LOUD_DB:.0f} dB\n"
        f"Default Boost: {DEFAULT_BOOST}/{MAX_BOOST}\n"
        f"Default Echo : {DEFAULT_ECHO_LEVEL}/{MAX_ECHO_LEVEL}\n"
        f"Default Vol  : {DEFAULT_VOLUME}%\n"
        "Limiter      : OFF\n"
        "=========================================\n"
    )

    try:
        await bot.run_until_disconnected()
    finally:
        state["active"] = False
        if calls is not None:
            await safe_leave_call(calls, state["target"])
            if state["source_joined"]:
                await safe_leave_call(calls, state["source"])
            try:
                await maybe_await(calls.stop())
            except Exception:
                pass

        for st in list(login_states.values()):
            if st.get("client"):
                try:
                    await st["client"].disconnect()
                except Exception:
                    pass
        login_states.clear()

        if user_client is not None:
            try:
                await user_client.disconnect()
            except Exception:
                pass

        await bot.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
