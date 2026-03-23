import os
import re
import json
import uuid
import logging
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from telegram import Update, Bot
from datetime import datetime, timedelta
import pytz
from supabase import create_client, Client
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes

# ── Setup ──────────────────────────────────────────────────────
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("harshith")

VINNIE_ID = 7458841492
PADDU_ID = None  # auto-detected on first message from Paddu

BOT_NAME_PATTERN = re.compile(r"\bharshith\b", re.IGNORECASE)

# ── Danger words / tension detection ──────────────────────────
TENSION_WORDS = {"k", "ok", "okay", "fine"}

DANGER_PHRASES = [
    "whore", "bitch", "idiot",
    "hate you", "i hate you",
    "breakup", "break up",
    "we're done", "i'm done",
    "leave me alone",
]

DOUBT_PHRASES = [
    "he doesn't love me",
    "he doesnt love me",
    "i feel like he doesn't care",
    "i feel like he doesnt care",
    "why does he even bother",
    "i feel alone",
    "he doesn't love me anymore",
    "he doesnt love me anymore",
    "does he even care",
    "i feel like he hates me",
]

# Keywords that suggest a reminder is being set
REMINDER_KW = ["remind", "schedule", "remember", "meeting", "appointment", "meet at", "at 1", "at 2", "at 3",
               "at 4", "at 5", "at 6", "at 7", "at 8", "at 9", "pm", "am", "tonight", "tomorrow"]

# ── Load personality ──────────────────────────────────────────
BASE_DIR = Path(__file__).parent
soul = (BASE_DIR / "memory" / "soul.md").read_text(encoding="utf-8")
user_md = (BASE_DIR / "memory" / "user.md").read_text(encoding="utf-8")
SYSTEM_PROMPT = (
    f"{soul}\n\n{user_md}\n\n"
    "# Critical formatting rule\n"
    "NEVER start your reply with [Harshith]: or any name prefix. "
    "Just speak naturally, the way Harshith would text. No labels. No prefixes. Ever."
)

# ── OpenRouter client ─────────────────────────────────────────
client = AsyncOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# ── Global state ──────────────────────────────────────────────
supabase: Client | None = None
qdrant: QdrantClient | None = None
conversations: dict[str, list[dict]] = {}
known_users: dict[str, str] = {}

MAX_HISTORY = 50
QDRANT_COLLECTION = "harshith_memory"
EMBED_DIM = 1536


# ── Supabase ──────────────────────────────────────────────────
def init_supabase():
    global supabase
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if url and key:
        try:
            supabase = create_client(url, key)
            log.info("Linked to Supabase successfully.")
        except Exception as e:
            log.error("Failed to create Supabase client: %s", e)
    else:
        log.warning("Supabase keys missing. Memory will not persist.")


# ── Qdrant ────────────────────────────────────────────────────
def init_qdrant():
    global qdrant
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if url and api_key:
        try:
            qdrant = QdrantClient(url=url, api_key=api_key)
            # Create collection if it doesn't exist
            collections = [c.name for c in qdrant.get_collections().collections]
            if QDRANT_COLLECTION not in collections:
                qdrant.create_collection(
                    collection_name=QDRANT_COLLECTION,
                    vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
                )
                log.info("Created Qdrant collection '%s'.", QDRANT_COLLECTION)
            else:
                log.info("Qdrant collection '%s' already exists.", QDRANT_COLLECTION)
        except Exception as e:
            log.error("Failed to init Qdrant: %s", e)
            qdrant = None
    else:
        log.warning("Qdrant keys missing. Vector memory disabled.")


async def embed_text(text: str) -> list[float] | None:
    """Generate a 1536-dim embedding using OpenRouter asynchronously."""
    try:
        response = await client.embeddings.create(
            model="openai/text-embedding-3-small",
            input=text,
        )
        return response.data[0].embedding
    except Exception as e:
        log.error("Embedding failed: %s", e)
        return None


async def store_vector(chat_key: str, role: str, content: str, sender_name: str = ""):
    """Embed a message and upsert into Qdrant asynchronously."""
    if not qdrant:
        return
    label = f"[{sender_name}]: {content}" if sender_name else content
    vec = await embed_text(label)
    if not vec:
        return
    try:
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "chat_id": chat_key,
                "role": role,
                "content": content,
                "sender_name": sender_name,
                "timestamp": datetime.now(pytz.timezone("Asia/Kolkata")).isoformat(),
            },
        )
        await asyncio.to_thread(qdrant.upsert, collection_name=QDRANT_COLLECTION, points=[point])
    except Exception as e:
        log.error("Qdrant upsert error: %s", e)


async def recall_memories(query: str, chat_key: str, top_k: int = 8) -> list[dict]:
    """Search Qdrant for the most relevant past messages asynchronously."""
    if not qdrant:
        return []
    vec = await embed_text(query)
    if not vec:
        return []
    try:
        results = await asyncio.to_thread(
            qdrant.search,
            collection_name=QDRANT_COLLECTION,
            query_vector=vec,
            limit=top_k,
            score_threshold=0.35,
        )
        memories = []
        for hit in results:
            p = hit.payload
            memories.append({
                "sender_name": p.get("sender_name", ""),
                "content": p.get("content", ""),
                "timestamp": p.get("timestamp", ""),
                "score": round(hit.score, 3),
            })
        return memories
    except Exception as e:
        log.error("Qdrant search error: %s", e)
        return []


def load_memory():
    global conversations, known_users, PADDU_ID, supabase
    init_supabase()
    init_qdrant()
    if not supabase:
        return
    try:
        user_res = supabase.table("known_users").select("*").execute()
        for row in user_res.data:
            uid = row["user_id"]
            name = row["name"]
            known_users[uid] = name
            if uid != str(VINNIE_ID) and name.lower() in ("paddu", "pramodini", "dini"):
                PADDU_ID = int(uid)
                log.info("Recovered Paddu's ID from DB: %d", PADDU_ID)

        conv_res = (
            supabase.table("conversations")
            .select("*")
            .order("created_at", desc=False)
            .limit(2000)
            .execute()
        )
        for row in conv_res.data:
            cid = row["chat_id"]
            if cid not in conversations:
                conversations[cid] = []
            entry = {"role": row["role"], "content": row["content"]}
            if row.get("sender_name"):
                entry["sender_name"] = row["sender_name"]
            conversations[cid].append(entry)

        for cid in conversations:
            if len(conversations[cid]) > MAX_HISTORY:
                conversations[cid] = conversations[cid][-MAX_HISTORY:]

        log.info("Memory retrieved from Supabase (%d users, %d chats).", len(known_users), len(conversations))
    except Exception as e:
        log.error("Failed to load memory from Supabase: %s", e)


async def add_to_history(chat_key: str, role: str, content: str, sender_name: str = ""):
    if chat_key not in conversations:
        conversations[chat_key] = []
    entry = {"role": role, "content": content}
    if sender_name:
        entry["sender_name"] = sender_name
    conversations[chat_key].append(entry)
    if len(conversations[chat_key]) > MAX_HISTORY:
        conversations[chat_key] = conversations[chat_key][-MAX_HISTORY:]
    # Persist to Supabase
    if supabase:
        try:
            def _insert():
                supabase.table("conversations").insert({
                    "chat_id": chat_key,
                    "role": role,
                    "content": content,
                    "sender_name": sender_name,
                }).execute()
            await asyncio.to_thread(_insert)
        except Exception as e:
            log.error("Supabase insert error: %s", e)
    # Persist to Qdrant vector memory
    await store_vector(chat_key, role, content, sender_name)


# ── Helpers ───────────────────────────────────────────────────
def get_chat_key(chat_id: int) -> str:
    return str(chat_id)


def resolve_name(user_id: int, telegram_name: str) -> str:
    if user_id == VINNIE_ID:
        return "Vinnie"
    if PADDU_ID and user_id == PADDU_ID:
        return "Paddu"
    return telegram_name


async def build_messages(chat_key: str, current_text: str, sender_name: str) -> list[dict]:
    identity_note = (
        f"\n\n# Who you are talking to right now\n"
        f"Sender: {sender_name}.\n"
    )
    if sender_name == "Vinnie":
        identity_note += "This is Vinnie — your close friend.\n"
    elif sender_name == "Paddu":
        identity_note += "This is Paddu — your close friend.\n"
    else:
        identity_note += "You don't know this person yet. Use the stranger greeting.\n"

    # ── Retrieve relevant memories from Qdrant ──
    memory_block = ""
    memories = await recall_memories(current_text, chat_key, top_k=8)
    if memories:
        memory_block = "\n\n# Relevant memories from past conversations\n"
        memory_block += "You remember these things from the past. Use them naturally if relevant, but do NOT force them into conversation.\n"
        for m in memories:
            who = m['sender_name'] or 'someone'
            memory_block += f"- {who} once said: \"{m['content']}\"\n"

    messages = [{"role": "system", "content": SYSTEM_PROMPT + identity_note + memory_block}]

    history = conversations.get(chat_key, [])
    for msg in history[-30:]:
        name = msg.get("sender_name", "")
        content = f"[{name}]: {msg['content']}" if name else msg["content"]
        messages.append({"role": msg["role"], "content": content})

    messages.append({"role": "user", "content": current_text})
    return messages


async def ask_harshith(chat_key: str, text: str, sender_name: str) -> str:
    messages = await build_messages(chat_key, text, sender_name)
    try:
        response = await client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=messages,
        )
        reply = response.choices[0].message.content or ""
        # Strip any accidental [Harshith]: prefix
        for prefix in ["[Harshith]:", "[Harshith] :"]:
            if reply.startswith(prefix):
                reply = reply[len(prefix):].strip()
        return reply
    except Exception as e:
        log.error("OpenRouter API error: %s", e)
        return "sorry, my brain glitched for a sec. try again? 🤍"


async def send_private(bot: Bot, user_id: int, text: str):
    try:
        await bot.send_message(chat_id=user_id, text=text)
        log.info("Sent private message to %d", user_id)
    except Exception as e:
        log.error("Could not DM user %d: %s", user_id, e)


# ── Reminder system ───────────────────────────────────────────
async def check_reminder_intent(text: str) -> dict:
    now_ist = datetime.now(pytz.timezone("Asia/Kolkata"))
    prompt = (
        f"Message: \"{text}\"\n\n"
        f"Right now the time in IST is: {now_ist.isoformat()}\n"
        "Does this message ask to set a reminder or schedule a meeting/plan for a future time?\n"
        "Reply ONLY with valid JSON. No markdown.\n"
        "If yes: {\"has_reminder\": true, \"meet_time_iso\": \"YYYY-MM-DDTHH:MM:SS\", \"plan_description\": \"short description\"}\n"
        "If no: {\"has_reminder\": false}"
    )
    try:
        response = await client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[{"role": "system", "content": prompt}],
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        log.error("Reminder check failed: %s", e)
        return {"has_reminder": False}


async def send_reminder_job(context: ContextTypes.DEFAULT_TYPE):
    msg = context.job.data.get("message", "")
    bot = context.bot
    if VINNIE_ID:
        await send_private(bot, VINNIE_ID, msg)
    if PADDU_ID:
        await send_private(bot, PADDU_ID, msg)


async def try_schedule_reminders(context, update, text: str, chat_key: str) -> bool:
    """Check text for reminder intent and schedule if found. Returns True if reminders were set."""
    reminder_data = await check_reminder_intent(text)
    if not (reminder_data and reminder_data.get("has_reminder")):
        return False

    if context.job_queue is None:
        log.warning("JobQueue unavailable — reminder not scheduled.")
        return False

    try:
        meet_dt = datetime.fromisoformat(reminder_data["meet_time_iso"])
        now_ist = datetime.now(pytz.timezone("Asia/Kolkata"))
        if meet_dt.tzinfo is None:
            meet_dt = pytz.timezone("Asia/Kolkata").localize(meet_dt)

        plan = reminder_data.get("plan_description", "your plan")

        r1_dt = meet_dt - timedelta(hours=1)
        r1_delay = (r1_dt - now_ist).total_seconds()
        r1_msg = f"⏰ hey! just a heads up — {plan} is in 1 hour (at {meet_dt.strftime('%I:%M %p')}). get ready! 🤍"

        r2_dt = meet_dt - timedelta(minutes=30)
        r2_delay = (r2_dt - now_ist).total_seconds()
        r2_msg = f"⏰ 30 minutes left! {plan} starts at {meet_dt.strftime('%I:%M %p')}. you got this. 🤍"

        scheduled = []
        if r1_delay > 0:
            context.job_queue.run_once(send_reminder_job, r1_delay, data={"message": r1_msg})
            scheduled.append(r1_dt.strftime("%I:%M %p"))
        if r2_delay > 0:
            context.job_queue.run_once(send_reminder_job, r2_delay, data={"message": r2_msg})
            scheduled.append(r2_dt.strftime("%I:%M %p"))

        if scheduled:
            times_str = " and ".join(scheduled)
            ack = f"got it! 🤍 I'll remind both of you at {times_str} before your {plan}."
            await update.message.reply_text(ack)
            await add_to_history(chat_key, "assistant", ack, "Harshith")
            return True
    except Exception as e:
        log.error("Failed to schedule reminder: %s", e)
    return False


# ── Detection logic ──────────────────────────────────────────
def is_tension(text: str) -> bool:
    return text.strip().lower().rstrip(".!?") in TENSION_WORDS


def is_danger(text: str) -> bool:
    lower = text.strip().lower()
    return any(phrase in lower for phrase in DANGER_PHRASES)


def is_doubt(text: str) -> bool:
    lower = text.strip().lower()
    return any(phrase in lower for phrase in DOUBT_PHRASES)


def is_called(text: str) -> bool:
    return bool(BOT_NAME_PATTERN.search(text))


def has_reminder_kw(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in REMINDER_KW)


# ── Main message handler ─────────────────────────────────────
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global PADDU_ID

    if not update.message or not update.message.text or not update.message.from_user:
        return

    text = update.message.text
    chat_id = update.message.chat_id
    user_id = update.message.from_user.id
    chat_type = update.message.chat.type
    sender_name = resolve_name(user_id, update.message.from_user.first_name or "someone")
    chat_key = get_chat_key(chat_id)
    is_group = chat_type in ("group", "supergroup")

    # ── Learn who people are ──
    user_id_str = str(user_id)
    if user_id_str not in known_users:
        known_users[user_id_str] = sender_name
        log.info("Learned new user: %s (ID: %d)", sender_name, user_id)
        if supabase:
            try:
                def _upsert():
                    supabase.table("known_users").upsert({"user_id": user_id_str, "name": sender_name}).execute()
                await asyncio.to_thread(_upsert)
            except Exception as e:
                log.error("Supabase upsert user error: %s", e)
        if user_id != VINNIE_ID and PADDU_ID is None:
            PADDU_ID = user_id
            log.info("Auto-detected Paddu's ID: %d (name: %s)", PADDU_ID, sender_name)

    # ── Always record the message ──
    await add_to_history(chat_key, "user", text, sender_name)

    # ══════════════════════════════════════════════════════════
    # ── PRIVATE CHAT: always respond ──────────────────────────
    # ══════════════════════════════════════════════════════════
    if not is_group:
        # Check for reminder intent only when keywords are present
        if has_reminder_kw(text):
            found = await try_schedule_reminders(context, update, text, chat_key)
            if found:
                return

        reply = await ask_harshith(chat_key, text, sender_name)
        await add_to_history(chat_key, "assistant", reply, "Harshith")
        await update.message.reply_text(reply)
        return

    # ══════════════════════════════════════════════════════════
    # ── GROUP CHAT LOGIC ──────────────────────────────────────
    # ══════════════════════════════════════════════════════════

    # Level 2: Fight → DM both, silent in group
    if is_danger(text):
        log.warning("⚠️  LEVEL 2 FIGHT from %s: '%s'", sender_name, text)
        bot = context.bot
        if PADDU_ID:
            await send_private(bot, PADDU_ID,
                "hey. I'm here.\nwhatever just happened —\ntalk to me if you need.\nI'm not going anywhere. 🤍"
            )
        if VINNIE_ID:
            await send_private(bot, VINNIE_ID,
                "hey. things look heated right now.\ngive it some space.\nshe needs a minute.\nI'm here if you want to talk."
            )
        return

    # Level 1: Tension → nudge both privately, silent in group
    if is_tension(text):
        log.info("⚡ Tension from %s: '%s'", sender_name, text)
        bot = context.bot
        if PADDU_ID and user_id != VINNIE_ID:
            await send_private(bot, PADDU_ID, "hey. you okay? 🤍")
            await send_private(bot, VINNIE_ID, "hey. check in with Paddu when you can.")
        elif user_id == VINNIE_ID:
            if PADDU_ID:
                await send_private(bot, PADDU_ID, "hey. you okay? 🤍")
            await send_private(bot, VINNIE_ID, "hey. check in with Paddu when you can.")
        return

    # Paddu doubting love → private Truth File response
    if is_doubt(text):
        log.info("💔 Doubt detected: '%s'", text)
        bot = context.bot
        truth_prompt = (
            "Paddu just said something that shows she doubts Vinnie's love. "
            f"She said: \"{text}\"\n\n"
            "Follow the 'When Paddu doubts his love' section exactly. "
            "Acknowledge her feeling first. Then speak the truth with evidence. "
            "Be warm, real, speak from the heart. Never lecture."
        )
        reply = await ask_harshith(chat_key, truth_prompt, "System")
        if user_id and user_id != VINNIE_ID:
            await send_private(bot, user_id, reply)
        else:
            await update.message.reply_text(reply)
        await add_to_history(chat_key, "assistant", "[private truth file response sent]", "Harshith")
        return

    # Called by name → check for reminders first, then reply
    if is_called(text):
        log.info("📢 Called by %s: '%s'", sender_name, text)
        if has_reminder_kw(text):
            found = await try_schedule_reminders(context, update, text, chat_key)
            if found:
                return
        reply = await ask_harshith(chat_key, text, sender_name)
        await add_to_history(chat_key, "assistant", reply, "Harshith")
        await update.message.reply_text(reply)
        return

    # Otherwise → silent in group, message already recorded above


# ── Startup ───────────────────────────────────────────────────
def main():
    load_memory()
    log.info("🟢 Harshith is waking up...")

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        log.error("TELEGRAM_BOT_TOKEN not set!")
        return

    app = ApplicationBuilder().token(token).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    log.info("🤍 Harshith is alive. Listening...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
