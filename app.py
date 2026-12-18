"""
MindBridge - Your first step towards understanding yourself (Streamlit MVP)

Idea: the AI is NOT the therapist. It is the bridge between not understanding
what is happening inside you and knowing where to seek support.

Flow: user just starts talking -> Groq LLM gently reflects, explores possible
reasons (no diagnosis), says whether professional support might help, points
to a pathway to a qualified human professional, and offers a small self-care
roadmap -> everything is shown on the page.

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
from gtts import gTTS
from groq import Groq

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Groq retired llama-3.3-70b-versatile (Aug 2026); gpt-oss-120b is its recommended replacement.
# Model lists change, so you can override without editing code: export GROQ_MODEL="..."
MODEL_NAME = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

# Words that suggest the user may be in crisis. If found, we show help
# resources right away instead of a self-help roadmap.
CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "want to die",
    "self harm", "self-harm", "hurt myself", "no reason to live",
    "better off dead", "can't go on", "cant go on",
    "خودکشی", "مرنا چاہتا", "مرنا چاہتی", "اپنی جان لے", "خود کو نقصان",
]

CRISIS_MESSAGE = """
### 💛 You matter, and you don't have to face this alone

What you wrote suggests you may be going through something very painful.
Talking to an AI is not enough right now — please reach out to a real person:

- **If you are in immediate danger, call your local emergency number now.**
- Find a free crisis helpline in your country: **https://findahelpline.com**
- Reach out to a trusted friend, family member, or doctor and tell them how you feel.

You can come back to MindBridge anytime once you feel safe.
"""

CRISIS_MESSAGE_UR = """
### 💛 آپ اہم ہیں، اور آپ کو یہ سب اکیلے نہیں سہنا

آپ نے جو لکھا اس سے لگتا ہے کہ آپ بہت تکلیف سے گزر رہے ہیں۔
اس وقت اے آئی کافی نہیں ہے — براہِ کرم کسی حقیقی انسان سے رابطہ کریں:

- **اگر آپ فوری خطرے میں ہیں تو ابھی اپنے مقامی ایمرجنسی نمبر پر کال کریں۔**
- اپنے ملک کی مفت ہیلپ لائن یہاں تلاش کریں: **https://findahelpline.com**
- کسی قابلِ اعتماد دوست، گھر والے یا ڈاکٹر کو اپنی کیفیت بتائیں۔

جب آپ خود کو محفوظ محسوس کریں تو کسی بھی وقت واپس آ سکتے ہیں۔
"""

# Language options: UI label -> (name for the AI, gTTS voice code, right-to-left?)
LANGUAGES = {
    "English": ("English", "en", False),
    "اردو (Urdu)": ("Urdu (written in Urdu script)", "ur", True),
}

SYSTEM_PROMPT = """You are MindBridge, a warm, gentle companion for someone taking
their first step towards understanding themselves.
You are NOT a therapist. You are a BRIDGE between not understanding what is
happening inside and knowing where to seek support.
Rules:
- Never diagnose, never name a mental health condition as what the user "has",
  and never give medical advice or medication suggestions.
- Reflect on possible reasons behind feelings ONLY tentatively ("it might be...",
  "sometimes this can come from...") and without making assumptions. Invite the
  user to correct you.
- Use a kind, simple, non-judgmental tone. The user may not have the words, so
  help them find words.
- Be honest about when professional support could be helpful, without alarming.
- Only recommend well-known FREE or low-cost resources. Do not invent links or
  phone numbers; if unsure, describe what to search for.
"""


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


def build_prompt(story, current_mood, desired_feeling, duration, daily_hours, location, language="English"):
    """Turn the user's words into a clear prompt for the LLM."""
    return f"""Someone has started talking. Here is what they shared, in their own words:

\"\"\"{story}\"\"\"

Other details:
- How they feel right now: {current_mood or "Not sure"}
- Feeling they would like to move towards: {desired_feeling or "Not stated"}
- Time they can give to a self-care roadmap: {duration or "Not stated"}, about {daily_hours or "a little"} hour(s) per day
- Location (for finding local support): {location or "Not provided"}

Reply in Markdown with exactly these sections:

## 1. What I'm hearing
Reflect their words back warmly in 3-4 sentences. Help them name what they may
be feeling. Do not assume; invite them to correct you.

## 2. Possible reasons behind these feelings
Offer 3-4 gentle, tentative possibilities (e.g. stress, sleep, isolation, big
life changes, unmet needs). Use words like "might" and "sometimes". No diagnoses,
no condition names as labels.

## 3. Might professional support help?
Honestly explain, in simple language, which signs would suggest talking to a
professional would be helpful (e.g. feelings lasting weeks, affecting sleep,
work or relationships, or feeling stuck). Say clearly whether, based on what
they shared, support seems worth considering, while stressing that only a
qualified professional can assess this.

## 4. Your pathway to a human professional
Practical steps: which kinds of qualified professionals exist (psychologist,
counsellor, psychiatrist, GP) and how they differ; how to find one near
{location or "their area"} (including free or low-cost options); what to say
in a first appointment; 3 questions they could ask. Make it feel easy and safe.

## 5. A small self-care roadmap while you take that step
Short phases that fit their time and move towards their desired feeling, with:
practical exercises, one small community action, and free resources.

## 6. Your goal
One or two sentences on what they could understand or feel by the end.

Keep it clear, calm and not overwhelming.

Write the ENTIRE reply, including all section headings, in {language}. Use simple, everyday words."""


def contains_crisis_words(*texts):
    """Return True if any text contains a crisis-related keyword."""
    combined = " ".join(t.lower() for t in texts if t)
    return any(word in combined for word in CRISIS_KEYWORDS)


def clean_for_speech(markdown_text):
    """Strip Markdown symbols so the voice reads natural sentences."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown_text)  # [label](url) -> label
    text = re.sub(r"https?://\S+", "", text)                          # bare links
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)                 # headings
    text = re.sub(r"[*_`>|]", "", text)                                # emphasis, quotes, tables
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)               # bullets
    return re.sub(r"\n{2,}", ". \n", text).strip()


def text_to_audio(markdown_text, lang="en"):
    """Turn the reply into MP3 audio (bytes) using gTTS (free, no API key)."""
    audio = io.BytesIO()
    gTTS(text=clean_for_speech(markdown_text), lang=lang).write_to_fp(audio)
    return audio.getvalue()


def call_groq(api_key, prompt):
    """Send the prompt to Groq and return the generated text."""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=4000,  # extra room: gpt-oss is a reasoning model
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Streamlit interface
# ---------------------------------------------------------------------------
st.set_page_config(page_title="MindBridge", page_icon="🌉", layout="centered")

st.title("🌉 MindBridge")
st.subheader("Your first step towards understanding yourself")
st.markdown(
    "**Mental well-being starts with a conversation.** A safe, accessible "
    "starting point to explore your thoughts, understand your emotions and "
    "discover the support you may need. **You don't need to have the words. "
    "Just start talking.**"
)

# What MindBridge helps you do
st.markdown(
    "- 🪞 **Reflect** on possible reasons behind how you feel — without assumptions or diagnoses\n"
    "- 🧭 **Understand** whether professional support might be helpful\n"
    "- 🤝 **Find a pathway** to a qualified human professional when needed"
)

# What makes this different
with st.expander("What makes this different?"):
    st.markdown(
        "The traditional mental health model often starts with *finding a therapist*. "
        "MindBridge starts much earlier."
    )
    st.table({
        "Traditional pathway": [
            "Recognize a problem", "Find a psychologist",
            "Make an appointment", "Seek professional support",
        ],
        "MindBridge pathway": [
            "Start talking to AI", "Explore what you're feeling",
            "Understand possible next steps", "Connect when appropriate",
        ],
    })
    st.info(
        "**The AI is not the therapist. It is the bridge** between not "
        "understanding what is happening inside you and knowing where to seek support."
    )

api_key = get_api_key()
if not api_key:
    # Sidebar fallback so the key is never hardcoded (handy for live demos)
    api_key = st.sidebar.text_input(
        "Groq API key", type="password",
        help="Or set the GROQ_API_KEY environment variable.",
    )

# --- Input fields ---
language_choice = st.radio("Language / زبان", list(LANGUAGES), horizontal=True)
lang_name, lang_code, is_rtl = LANGUAGES[language_choice]
story = st.text_area(
    "Just start talking — what's on your mind?",
    placeholder="You don't need the right words. Write whatever comes, even if it's messy "
                "or you're not sure what you feel.",
    height=160,
)
current_mood = st.radio(
    "If you had to pick, how are you feeling right now?",
    ["Happy", "Okay", "Stressed / Anxious", "Sad", "Depressed", "Not sure"],
    index=None,
)
desired_feeling = st.text_input(
    "Is there a feeling you'd like to move towards? (optional)",
    placeholder="e.g. calm, hopeful, understood",
)
col1, col2 = st.columns(2)
with col1:
    duration = st.selectbox(
        "Self-care roadmap length",
        ["2 weeks", "1 month", "3 months", "6 months"],
        index=None, placeholder="Choose duration",
    )
with col2:
    daily_hours = st.selectbox(
        "Hours per day you can give",
        ["0.5", "1", "2", "3", "5"],
        index=None, placeholder="Choose hours",
    )
location = st.text_input("Your city/country (optional, to find support near you)")
speak = st.checkbox("🔊 Also read the response aloud / جواب آواز میں بھی سنائیں", value=True)

# --- Generate button ---
if st.button("Start the conversation", type="primary"):
    # 1. Handle missing inputs
    if len(story.strip()) < 15:
        st.warning("Please share a little more about what's on your mind — a few words or sentences is fine.")
    # 2. Safety check before generating anything
    elif contains_crisis_words(story, desired_feeling):
        st.error("Please read this first.")
        st.markdown(CRISIS_MESSAGE_UR if lang_code == "ur" else CRISIS_MESSAGE)
    # 3. Need an API key
    elif not api_key:
        st.error("GROQ_API_KEY is not set. Add it as an environment variable, "
                 "a Streamlit secret, or paste it in the sidebar.")
    # 4. Call the AI, handling errors gracefully
    else:
        try:
            with st.spinner("Listening..."):
                prompt = build_prompt(story.strip(), current_mood, desired_feeling.strip(),
                                      duration, daily_hours, location.strip(), lang_name)
                reply = call_groq(api_key, prompt)
            if is_rtl:
                st.markdown(f'<div dir="rtl" style="text-align:right">\n\n{reply}\n\n</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(reply)
            if speak:
                try:
                    with st.spinner("Preparing audio..."):
                        st.audio(text_to_audio(reply, lang_code), format="audio/mp3")
                except Exception:
                    # Text is already shown, so a voice failure should not break the app
                    st.info("Audio isn't available right now (it needs an internet connection), but your full response is above.")
            st.divider()
            st.caption(
                "MindBridge is not a therapist and cannot diagnose. It is a bridge to "
                "help you understand what you feel and find qualified human support. "
                "If you feel worse or overwhelmed, please talk to a mental health professional."
            )
        except Exception as e:  # network issues, invalid key, rate limits, etc.
            st.error(f"Something went wrong while contacting the AI service: {e}")
