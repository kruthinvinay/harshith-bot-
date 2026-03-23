import os
import re
import json
import signal
import logging
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from telegram import Update, Bot
from datetime import datetime, timedelta
import pytz
from supabase import create_client, Client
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

# ── Load personality ──────────────────────────────────────────
BASE_DIR = Path(__file__).parent
soul = (BASE_DIR / "memory" / "soul.md").read_text(encoding="utf-8")
user_md = (BASE_DIR / "memory" / "user.md").read_text(encoding="utf-8")
SYSTEM_PROMPT = f"{soul}\n\n{user_md}"

# ── OpenRouter client ─────────────────────────────────────────
client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# global vars
supabase: Client | None = None

# chat_id → list of {role, content, sender_name}
conversations: dict[str, list[dict]] = {}
# user_id → display name
known_users: dict[str, str] = {}

MAX_HISTORY = 50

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

def load_memory():
    global conversations, known_users, PADDU_ID, supabase
    init_supabase()
    
    if not supabase:
        return

    try:
        # Load known users
        user_res = supabase.table("known_users").select("*").execute()
        for row in user_res.data:
            uid = row["user_id"]
            name = row["name"]
            known_users[uid] = name
            if uid != str(VINNIE_ID) and name.lower() in ("paddu", "pramodini", "dini"):
                PADDU_ID = int(uid)
                log.info("Recovered Paddu's ID from DB: %d", PADDU_ID)
        
        # Load conversations
        conv_res = supabase.table("conversations").select("*").order("created_at", desc=False).limit(2000).execute()
        for row in conv_res.data:
            cid = row["chat_id"]
            if cid not in conversations:
                conversations[cid] = []
            
            entry = {"role": row["role"], "content": row["content"]}
            if row.get("sender_name"):
                entry["sender_name"] = row["sender_name"]
            conversations[cid].append(entry)
            
        # trim
        for cid in conversations:
            if len(conversations[cid]) > MAX_HISTORY:
                conversations[cid] = conversations[cid][-MAX_HISTORY:]
                
        log.info("Memory retrieved from Supabase (%d users, %d chats).", len(known_users), len(conversations))
    except Exception as e:
        log.error("Failed to load memory from Supabase: %s", e)

def save_memory():
    # Deprecated for Supabase, row-by-row inserts handle states.
    pass


# ── Helpers ───────────────────────────────────────────────────
def get_chat_key(chat_id: int) -> str:
    return str(chat_id)


def resolve_name(user_id: int, telegram_name: str) -> str:
    """Map a Telegram user ID to Vinnie/Paddu's real name."""
    if user_id == VINNIE_ID:
        return "Vinnie"
    if PADDU_ID and user_id == PADDU_ID:
        return "Paddu"
    return telegram_name


def add_to_history(chat_key: str, role: str, content: str, sender_name: str = ""):
    if chat_key not in conversations:
        conversations[chat_key] = []
    entry = {"role": role, "content": content}
    if sender_name:
        entry["sender_name"] = sender_name
    conversations[chat_key].append(entry)
    # Trim to last MAX_HISTORY messages
    if len(conversations[chat_key]) > MAX_HISTORY:
        conversations[chat_key] = conversations[chat_key][-MAX_HISTORY:]
        
    if supabase:
        try:
            supabase.table("conversations").insert({
                "chat_id": chat_key,
                "role": role,
                "content": content,
                "sender_name": sender_name
            }).execute()
        except Exception as e:
            log.error("Supabase insert error: %s", e)


def build_messages(chat_key: str, current_text: str, sender_name: str) -> list[dict]:
    """Build the message list for the LLM with system prompt + history."""
    # Add identity context so the LLM knows who it's talking to
    identity_note = (
        f"\n\n# Current conversation context\n"
        f"The person talking to you right now is: {sender_name}.\n"
    )
    if sender_name == "Vinnie":
        identity_note += "This is Vinnie — your close friend. Greet him warmly as Vinnie.\n"
    elif sender_name == "Paddu":
        identity_note += "This is Paddu — your close friend. Greet her warmly as Paddu.\n"
    else:
        identity_note += "You don't know this person yet. Use the stranger greeting.\n"

    messages = [{"role": "system", "content": SYSTEM_PROMPT + identity_note}]

    # Add conversation history
    history = conversations.get(chat_key, [])
    for msg in history[-30:]:  # last 30 messages for context window
        name = msg.get("sender_name", "")
        content = msg["content"]
        if name:
            content = f"[{name}]: {content}"
        messages.append({"role": msg["role"], "content": content})

    # Add current message
    messages.append({"role": "user", "content": f"[{sender_name}]: {current_text}"})
    return messages


async def ask_harshith(chat_key: str, text: str, sender_name: str) -> str:
    """Get a response from the LLM as Harshith."""
    messages = build_messages(chat_key, text, sender_name)
    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=messages,
        )
        reply = response.choices[0].message.content
        # Strip accidental [Harshith]: prefix the LLM sometimes adds
        if reply.startswith("[Harshith]:"):
            reply = reply[len("[Harshith]:"):].strip()
        return reply
    except Exception as e:
        log.error("OpenRouter API error: %s", e)
        return "sorry, my brain glitched for a sec. try again? 🤍"


async def send_private(bot: Bot, user_id: int, text: str):
    """Send a private message to a user."""
    try:
        await bot.send_message(chat_id=user_id, text=text)
        log.info("Sent private message to %d", user_id)
    except Exception as e:
        log.error("Could not DM user %d: %s", user_id, e)

async def check_reminder_intent(text: str) -> dict:
    """Uses LLM to check if the message wants to schedule a reminder/meeting."""
    now_ist = datetime.now(pytz.timezone("Asia/Kolkata"))
    prompt = (
        f"Message: \"{text}\"\n\n"
        f"Right now the time in IST is: {now_ist.isoformat()}\n"
        "Does this message ask to set a reminder or schedule a meeting/plan for a future time?\n"
        "Reply ONLY with valid JSON. No markdown.\n"
        "If yes: {\"has_reminder\": true, \"meet_time_iso\": \"YYYY-MM-DDTHH:MM:SS\", \"plan_description\": \"short description of what they need to do\"}\n"
        "If no: {\"has_reminder\": false}"
    )
    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[{"role": "system", "content": prompt}],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        log.error("Reminder check failed: %s", e)
        return {"has_reminder": False}

async def send_reminder_job(context: ContextTypes.DEFAULT_TYPE):
    job = context.job
    msg = job.data.get("message", "")
    bot = context.bot
    if VINNIE_ID:
        await send_private(bot, VINNIE_ID, msg)
    if PADDU_ID:
        await send_private(bot, PADDU_ID, msg)


# ── Detection logic ──────────────────────────────────────────
def is_tension(text: str) -> bool:
    """Level 1: standalone short tension words."""
    stripped = text.strip().lower().rstrip(".!?")
    return stripped in TENSION_WORDS


def is_danger(text: str) -> bool:
    """Level 2: danger phrases."""
    lower = text.strip().lower()
    return any(phrase in lower for phrase in DANGER_PHRASES)


def is_doubt(text: str) -> bool:
    """Paddu doubting his love."""
    lower = text.strip().lower()
    return any(phrase in lower for phrase in DOUBT_PHRASES)


def is_called(text: str) -> bool:
    """Was Harshith called by name?"""
    return bool(BOT_NAME_PATTERN.search(text))


# ── Main message handler ─────────────────────────────────────
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global PADDU_ID

    if not update.message or not update.message.text:
        return

    text = update.message.text
    chat_id = update.message.chat_id
    user_id = update.message.from_user.id
    chat_type = update.message.chat.type  # "private", "group", "supergroup"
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
                supabase.table("known_users").upsert({"user_id": user_id_str, "name": sender_name}).execute()
            except Exception as e:
                log.error("Supabase upsert user error: %s", e)
        # Auto-detect Paddu: if this is a new user who is NOT Vinnie
        if user_id != VINNIE_ID and PADDU_ID is None:
            PADDU_ID = user_id
            log.info("Auto-detected Paddu's ID: %d (name: %s)", PADDU_ID, sender_name)

    # ── Always record the message in history ──
    add_to_history(chat_key, "user", text, sender_name)

    # ── Check for reminders ──
    REMINDER_KW = ["remind", "meet", "schedule", "remember"]
    if any(kw in text.lower() for kw in REMINDER_KW) or is_called(text) or not is_group:
        # Check intent
        reminder_data = await check_reminder_intent(text)
        if reminder_data and reminder_data.get("has_reminder"):
            try:
                meet_dt = datetime.fromisoformat(reminder_data["meet_time_iso"])
                now_ist = datetime.now(pytz.timezone("Asia/Kolkata"))
                if meet_dt.tzinfo is None:
                    meet_dt = pytz.timezone("Asia/Kolkata").localize(meet_dt)

                plan = reminder_data.get("plan_description", "your plan")

                # Schedule 1 hour before
                r1_dt = meet_dt - timedelta(hours=1)
                r1_delay = (r1_dt - now_ist).total_seconds()
                r1_msg = f"⏰ hey! just a heads up — {plan} is in 1 hour (at {meet_dt.strftime('%I:%M %p')}). get ready! 🤍"

                # Schedule 30 minutes before
                r2_dt = meet_dt - timedelta(minutes=30)
                r2_delay = (r2_dt - now_ist).total_seconds()
                r2_msg = f"⏰ 30 minutes! {plan} starts at {meet_dt.strftime('%I:%M %p')}. you got this. 🤍"

                scheduled = []
                if r1_delay > 0:
                    context.job_queue.run_once(send_reminder_job, r1_delay, data={"message": r1_msg})
                    scheduled.append(r1_dt.strftime('%I:%M %p'))
                if r2_delay > 0:
                    context.job_queue.run_once(send_reminder_job, r2_delay, data={"message": r2_msg})
                    scheduled.append(r2_dt.strftime('%I:%M %p'))

                if scheduled:
                    times_str = " and ".join(scheduled)
                    ack_msg = f"got it! 🤍 I'll remind both of you at {times_str} before your {plan}."
                    await update.message.reply_text(ack_msg)
                    add_to_history(chat_key, "assistant", ack_msg, "Harshith")
                    save_memory()
                    return
            except Exception as e:
                log.error("Failed to schedule reminder: %s", e)

    # ── Private chat: always respond ──
    if not is_group:
        reply = await ask_harshith(chat_key, text, sender_name)
        add_to_history(chat_key, "assistant", reply, "Harshith")
        await update.message.reply_text(reply)
        save_memory()
        return

    # ── Group chat logic ──

    # Level 2: Danger words → private messages, stay silent in group
    if is_danger(text):
        log.warning("⚠️  LEVEL 2 FIGHT DETECTED from %s: '%s'", sender_name, text)
        bot = context.bot

        if PADDU_ID:
            await send_private(bot, PADDU_ID,
                "hey. I'm here.\n"
                "whatever just happened —\n"
                "talk to me if you need.\n"
                "I'm not going anywhere. 🤍"
            )
        if VINNIE_ID:
            await send_private(bot, VINNIE_ID,
                "hey. things look heated right now.\n"
                "give it some space.\n"
                "she needs a minute.\n"
                "I'm here if you want to talk."
            )
        save_memory()
        return  # stay silent in group

    # Level 1: Tension → gentle private nudges, stay silent in group
    if is_tension(text):
        log.info("⚡ Level 1 tension detected from %s: '%s'", sender_name, text)
        bot = context.bot

        if PADDU_ID and user_id != VINNIE_ID:
            # Tension from Paddu's side
            await send_private(bot, PADDU_ID, "hey. you okay? 🤍")
            await send_private(bot, VINNIE_ID,
                "hey. check in with Paddu when you can."
            )
        elif user_id == VINNIE_ID:
            # Tension from Vinnie's side
            if PADDU_ID:
                await send_private(bot, PADDU_ID, "hey. you okay? 🤍")
            await send_private(bot, VINNIE_ID,
                "hey. check in with Paddu when you can."
            )
        save_memory()
        return  # stay silent in group

    # Paddu doubting his love → Truth File response (private)
    if is_doubt(text):
        log.info("💔 Paddu doubt detected: '%s'", text)
        bot = context.bot
        sender_id = user_id

        # Generate a personalized Truth File response
        truth_prompt = (
            "Paddu just said something that shows she doubts Vinnie's love. "
            "She said: \"" + text + "\"\n\n"
            "You MUST follow the 'When Paddu doubts his love' section in your personality exactly. "
            "Acknowledge her feeling first. Then speak the truth with evidence. "
            "Use the specific examples from your knowledge about Vinnie. "
            "Be warm, real, and speak from the heart. Never lecture."
        )
        reply = await ask_harshith(chat_key, truth_prompt, "System")
        if sender_id and sender_id != VINNIE_ID:
            await send_private(bot, sender_id, reply)
        else:
            # If we can't tell who it is, respond in the group
            await update.message.reply_text(reply)
        add_to_history(chat_key, "assistant", "[private truth file response sent]", "Harshith")
        save_memory()
        return

    # Called by name → respond in group
    if is_called(text):
        log.info("📢 Harshith was called by %s: '%s'", sender_name, text)
        reply = await ask_harshith(chat_key, text, sender_name)
        add_to_history(chat_key, "assistant", reply, "Harshith")
        await update.message.reply_text(reply)
        save_memory()
        return

    # Otherwise → stay silent in group, just record the message
    save_memory()


# ── Startup ───────────────────────────────────────────────────
def main():
    load_memory()
    log.info("🟢 Harshith is waking up...")

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        log.error("TELEGRAM_BOT_TOKEN not set in .env!")
        return

    app = ApplicationBuilder().token(token).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Save memory on shutdown
    def shutdown_handler(signum, frame):
        log.info("Shutting down, saving memory...")
        save_memory()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown_handler)
    signal.signal(signal.SIGINT, shutdown_handler)

    log.info("🤍 Harshith is alive. Listening...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
