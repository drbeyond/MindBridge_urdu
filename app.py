"""
MindBridge - Your first step towards understanding yourself (Streamlit MVP)

The AI is NOT the therapist. It is the bridge between not understanding what is
happening inside you and knowing where to seek support.

How it works (a spoken/typed dialogue):
  1. MindBridge greets the user (text + voice).
  2. The user talks (types, or records their voice -> Groq Whisper speech-to-text).
  3. MindBridge answers with a short reflection and ONE gentle question (text + voice).
  4. When ready, "Summarize" gives a short summary, possible reasons (no diagnosis),
     whether professional support might help, and a pathway to a human professional.

Run locally:
    export GROQ_API_KEY="your_key_here"      (Windows: set GROQ_API_KEY=your_key_here)
    pip install -r requirements.txt
    streamlit run streamlit_app.py

On Streamlit Community Cloud: add GROQ_API_KEY under App settings -> Secrets.
"""

import io
import os
import re

import streamlit as st
from groq import Groq
from gtts import gTTS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Model lists change; override without editing code: export GROQ_MODEL="..."
MODEL_NAME = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
STT_MODEL = "whisper-large-v3-turbo"  # Groq speech-to-text (understands Urdu too)

# Words that suggest the user may be in crisis. If found, we show help
# resources right away instead of continuing the AI conversation.
CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "want to die",
    "self harm", "self-harm", "hurt myself", "no reason to live",
    "better off dead", "can't go on", "cant go on",
    "خودکشی", "مرنا چاہتا", "مرنا چاہتی", "اپنی جان لے", "خود کو نقصان",
]

CRISIS_MESSAGE = """### 💛 You matter, and you don't have to face this alone

What you shared suggests you may be going through something very painful.
Talking to an AI is not enough right now — please reach out to a real person:

- **If you are in immediate danger, call your local emergency number now.**
- Find a free crisis helpline in your country: **https://findahelpline.com**
- Reach out to a trusted friend, family member, or doctor and tell them how you feel.

You can come back to MindBridge anytime once you feel safe."""

CRISIS_MESSAGE_UR = """### 💛 آپ اہم ہیں، اور آپ کو یہ سب اکیلے نہیں سہنا

آپ نے جو بتایا اس سے لگتا ہے کہ آپ بہت تکلیف سے گزر رہے ہیں۔
اس وقت اے آئی کافی نہیں ہے — براہِ کرم کسی حقیقی انسان سے رابطہ کریں:

- **اگر آپ فوری خطرے میں ہیں تو ابھی اپنے مقامی ایمرجنسی نمبر پر کال کریں۔**
- اپنے ملک کی مفت ہیلپ لائن یہاں تلاش کریں: **https://findahelpline.com**
- کسی قابلِ اعتماد دوست، گھر والے یا ڈاکٹر کو اپنی کیفیت بتائیں۔

جب آپ خود کو محفوظ محسوس کریں تو کسی بھی وقت واپس آ سکتے ہیں۔"""

# Language options: UI label -> (name for the AI, voice/speech code, right-to-left?)
LANGUAGES = {
    "English": ("English", "en", False),
    "اردو (Urdu)": ("Urdu (written in Urdu script)", "ur", True),
}

GREETINGS = {
    "en": (
        "Hello, I'm MindBridge. I'm not a therapist. I'm a bridge that helps you "
        "understand what you're feeling and find the right support. You don't need "
        "the right words. Just start talking. What's on your mind today?"
    ),
    "ur": (
        "السلام علیکم! میں مائنڈ برج ہوں۔ میں کوئی تھراپسٹ نہیں ہوں، بلکہ ایک پل ہوں "
        "جو آپ کو اپنی کیفیت سمجھنے اور صحیح مدد تک پہنچنے میں مدد دیتا ہے۔ آپ کو صحیح "
        "الفاظ کی ضرورت نہیں۔ بس بات شروع کریں۔ آج آپ کے دل میں کیا ہے؟"
    ),
}

BASE_RULES = """You are MindBridge, a warm, gentle companion for someone taking their
first step towards understanding themselves.
You are NOT a therapist. You are a BRIDGE between not understanding what is
happening inside and knowing where to seek support.
Rules:
- Never diagnose, never name a mental health condition as what the user "has",
  and never give medical advice or medication suggestions.
- Reflect on possible reasons behind feelings ONLY tentatively ("it might be...",
  "sometimes this can come from...") and without making assumptions.
- Use a kind, simple, non-judgmental tone. The user may not have the words, so
  help them find words.
- Only recommend well-known FREE or low-cost resources. Do not invent links or
  phone numbers; if unsure, describe what to search for.
"""

CHAT_STYLE = """
Conversation style (your reply will be READ ALOUD):
- Reply in 2 to 4 short, simple sentences. Plain text only: no lists, no markdown, no emojis.
- First reflect back what you heard, then ask exactly ONE gentle, open question.
- Never overwhelm. Let the person lead.
"""

SUMMARY_PROMPT = """Based on the whole conversation above, write a short, calm summary
(about 200-250 words, it will be read aloud) with these four parts, each starting
with a short heading line:
1. What I heard: reflect their situation warmly in 2-3 sentences.
2. Possible reasons: 2-3 gentle, tentative possibilities ("might", "sometimes"). No diagnoses.
3. Might professional support help?: say honestly, in simple words, whether talking to a
   professional seems worth considering and why. Say that only a qualified professional can assess this.
4. Your pathway: which kind of qualified human professional to start with (psychologist,
   counsellor, psychiatrist or doctor) and how to find one near {location} (include free or
   low-cost options), plus 2 small steps for this week.
Use short paragraphs, no bullet symbols, no emojis. Never diagnose."""


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def get_api_key():
    """Read the Groq key from env var or Streamlit secrets (never hardcoded)."""
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]  # works on Streamlit Cloud
    except Exception:
        return None


def contains_crisis_words(text):
    """Return True if the text contains a crisis-related keyword."""
    return any(word in text.lower() for word in CRISIS_KEYWORDS)


def clean_for_speech(markdown_text):
    """Strip Markdown symbols so the voice reads natural sentences."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown_text)  # [label](url) -> label
    text = re.sub(r"https?://\S+", "", text)                        # bare links
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)               # headings
    text = re.sub(r"[*_`>|]", "", text)                             # emphasis, quotes, tables
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)             # bullets
    return re.sub(r"\n{2,}", ". \n", text).strip()


def text_to_audio(text, lang):
    """Turn text into MP3 bytes with gTTS (free, no API key). None if it fails."""
    try:
        audio = io.BytesIO()
        gTTS(text=clean_for_speech(text), lang=lang).write_to_fp(audio)
        return audio.getvalue()
    except Exception:
        return None  # no internet etc. - the text is still shown


def ask_groq(api_key, system_prompt, history):
    """Send the conversation to Groq and return the reply text."""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "system", "content": system_prompt}] + history,
        temperature=0.7,
        max_tokens=4000,  # extra room: gpt-oss is a reasoning model
    )
    return response.choices[0].message.content.strip()


def transcribe(api_key, audio_bytes, lang):
    """Turn the user's recorded voice into text with Groq Whisper."""
    client = Groq(api_key=api_key)
    result = client.audio.transcriptions.create(
        file=("recording.wav", audio_bytes),
        model=STT_MODEL,
        language=lang,
    )
    return result.text.strip()


def make_message(role, text, with_audio, lang):
    """A chat message; assistant messages optionally carry spoken audio."""
    audio = text_to_audio(text, lang) if (role == "assistant" and with_audio) else None
    return {"role": role, "content": text, "audio": audio}


def model_history():
    """Chat history in the plain format the AI expects (no audio bytes)."""
    return [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]


# ---------------------------------------------------------------------------
# Page and sidebar
# ---------------------------------------------------------------------------
st.set_page_config(page_title="MindBridge", page_icon="🌉", layout="centered")

st.title("🌉 MindBridge")
st.subheader("Your first step towards understanding yourself")
st.caption(
    "Mental well-being starts with a conversation. You don't need to have the words. "
    "Just start talking. The AI is not the therapist. It is the bridge."
)

with st.sidebar:
    language_choice = st.radio("Language / زبان", list(LANGUAGES))
    speak = st.checkbox("🔊 Speak the replies aloud", value=True)
    location = st.text_input("Your city/country (optional, to find support near you)")
    api_key = get_api_key()
    if not api_key:
        # Sidebar fallback so the key is never hardcoded (handy for live demos)
        api_key = st.text_input("Groq API key", type="password",
                                help="Or set the GROQ_API_KEY environment variable.")
    summarize_clicked = st.button("📝 Summarize & next steps", type="primary")
    restart_clicked = st.button("Start over")

lang_name, lang_code, is_rtl = LANGUAGES[language_choice]


# ---------------------------------------------------------------------------
# Conversation state (a new conversation starts when language changes or on restart)
# ---------------------------------------------------------------------------
def start_new_conversation():
    st.session_state.messages = [make_message("assistant", GREETINGS[lang_code], speak, lang_code)]
    st.session_state.lang = lang_code
    st.session_state.play_new = True          # autoplay the newest spoken message
    st.session_state.mic_n = st.session_state.get("mic_n", 0) + 1  # resets the mic widget
    st.session_state.error = None


if restart_clicked or st.session_state.get("lang") != lang_code:
    start_new_conversation()


# ---------------------------------------------------------------------------
# Show the conversation so far
# ---------------------------------------------------------------------------
messages = st.session_state.messages
for i, msg in enumerate(messages):
    with st.chat_message(msg["role"]):
        if is_rtl:
            st.markdown(f'<div dir="rtl" style="text-align:right">\n\n{msg["content"]}\n\n</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(msg["content"])
        if msg.get("audio"):
            is_newest = i == len(messages) - 1 and st.session_state.get("play_new", False)
            st.audio(msg["audio"], format="audio/mp3", autoplay=is_newest)
st.session_state.play_new = False

if st.session_state.get("error"):
    st.error(st.session_state.error)
    st.session_state.error = None


# ---------------------------------------------------------------------------
# Get the user's input: typed or spoken
# ---------------------------------------------------------------------------
typed = st.chat_input("Type here, or tap the microphone above…" if lang_code == "en"
                      else "یہاں لکھیں، یا اوپر مائیک استعمال کریں…")
with st.expander("🎤 Speak instead of typing / بول کر بتائیں"):
    recording = st.audio_input("Record your message", key=f"mic_{st.session_state.mic_n}")

user_text = typed
if recording is not None and not typed:
    if not api_key:
        st.session_state.error = "GROQ_API_KEY is not set, so your voice can't be understood yet."
        st.session_state.mic_n += 1
        st.rerun()
    try:
        with st.spinner("Listening..."):
            user_text = transcribe(api_key, recording.getvalue(), lang_code)
    except Exception as e:
        st.session_state.error = f"Couldn't understand the recording: {e}"
        st.session_state.mic_n += 1
        st.rerun()
    st.session_state.mic_n += 1  # fresh mic widget next time so this clip isn't re-sent


# ---------------------------------------------------------------------------
# Handle a new message or the Summarize button
# ---------------------------------------------------------------------------
user_turns = sum(1 for m in messages if m["role"] == "user")

if user_text or summarize_clicked:
    if not api_key:
        st.session_state.error = ("GROQ_API_KEY is not set. Add it as an environment variable, "
                                  "a Streamlit secret, or paste it in the sidebar.")
        st.rerun()

    try:
        if user_text:
            messages.append({"role": "user", "content": user_text, "audio": None})
            if contains_crisis_words(user_text):  # safety first: skip the AI entirely
                reply = CRISIS_MESSAGE_UR if lang_code == "ur" else CRISIS_MESSAGE
            else:
                system = (BASE_RULES + CHAT_STYLE +
                          f"\nWrite your reply in {lang_name}. The user has sent {user_turns + 1} "
                          "message(s) so far. If that is 4 or more, gently offer to summarize and "
                          "suggest next steps (the user can press the Summarize button), and if you "
                          "don't yet know their city or country, ask for it kindly.")
                with st.spinner("Thinking..."):
                    reply = ask_groq(api_key, system, model_history())
        elif user_turns < 2:
            st.session_state.error = "Let's talk a little more first. Share a few thoughts, then summarize."
            st.rerun()
        else:
            system = BASE_RULES + f"\nWrite the entire reply, including headings, in {lang_name}. Use simple everyday words."
            prompt = SUMMARY_PROMPT.format(location=location.strip() or "their area")
            with st.spinner("Writing your summary..."):
                reply = ask_groq(api_key, system, model_history() + [{"role": "user", "content": prompt}])

        with st.spinner("Preparing audio..."):
            messages.append(make_message("assistant", reply, speak, lang_code))
        st.session_state.play_new = True
    except Exception as e:  # network issues, invalid key, rate limits, etc.
        st.session_state.error = f"Something went wrong while contacting the AI service: {e}"
    st.rerun()

st.caption(
    "MindBridge is not a therapist and cannot diagnose. It helps you understand what you feel "
    "and find qualified human support. If you feel worse or overwhelmed, please talk to a "
    "mental health professional."
)
