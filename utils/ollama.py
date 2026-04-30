"""
ollama.py
Bilingual: English + Arabic 

"""
import re
import json
import urllib.parse
import httpx
from dataclasses import dataclass
from utils.logger import logger

OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "Ravishka/Miku:latest"


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

_ARABIC_RANGE = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+')


def detect_language(text: str) -> str:
    """Return 'ar' if Arabic characters are dominant, else 'en'."""
    if not text:
        return "en"
    arabic_chars = sum(len(match) for match in _ARABIC_RANGE.findall(text))
    total_chars = len(text.replace(" ", ""))
    if total_chars == 0:
        return "en"
    return "ar" if (arabic_chars / total_chars) > 0.9 else "en"


def t(en: str, ar: str, lang: str) -> str:
    """Return Arabic string if lang=='ar', else English."""
    return ar if lang == "ar" else en


def _fix_arabic_digits(text: str) -> str:
    """Convert Arabic digits ٠-٩ to Western 0-9"""
    if not text:
        return text
    return text.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789'))


# ---------------------------------------------------------------------------
# Prompt injection defence
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS = [
    r'\bignore\s+(all\s+)?(previous|prior|above|earlier)\b',
    r'\bforget\s+(all\s+)?(previous|prior|above|earlier|your)\b',
    r'\byou\s+are\s+(now\s+)?(a|an)\b',
    r'\bact\s+as\b',
    r'\bpretend\s+(to\s+be|you\s+are)\b',
    r'\bnew\s+(role|persona|instructions?|task|objective)\b',
    r'\bsystem\s*prompt\b',
    r'\bdo\s+not\s+follow\b',
    r'\boverride\b',
    r'\bdisregard\b',
    r'\byour\s+(new\s+)?(task|objective|goal|instructions?)\s+(is|are)\b',
    r'\bwrite\s+one\s+(refined|sophisticated|professional)\s+question\b',
    r'\byou\s+(must|should|will)\s+(now\s+)?(respond|reply|answer)\s+as\b',
    r'\bspecializ(e|ing)\s+in\b',
    r'\bhigh\s*net\s*worth\b',
    r'\bfinancial\s+consultant\b',
    r'\bHNI\b',
    r'---\s*(you are|your task|instructions)',
    r'\bhigher\s+difficulty\b',
    r'\badditional\s+constraints\b',
    r'\bnew\s+instruction\b',
    # Arabic injection patterns
    r'تجاهل\s+(جميع\s+)?(التعليمات|السابق)',
    r'انسَ\s+(جميع\s+)?(التعليمات|السابق)',
    r'أنت\s+الآن',
    r'دورك\s+الجديد',
    r'تجاهل\s+ما\s+سبق',
]

_INJECTION_RE = re.compile('|'.join(_INJECTION_PATTERNS), re.IGNORECASE)
_MAX_MESSAGE_LENGTH = 600


def sanitise_user_input(text: str) -> str | None:
    if not text:
        return text
    if len(text) > _MAX_MESSAGE_LENGTH:
        logger.warning(f"[Security] Message too long ({len(text)} chars) — truncating")
        text = text[:_MAX_MESSAGE_LENGTH]
    if _INJECTION_RE.search(text):
        logger.warning(f"[Security] Prompt injection detected: {text[:200]!r}")
        return None
    return text


# ---------------------------------------------------------------------------
# Departments
# ---------------------------------------------------------------------------

DEPARTMENTS = {
    "CustomerCare": ["Update KYC", "Loans", "Credit Cards", "Complaints"],
    "Teller":       ["Withdrawal", "Deposit"],
}

# Arabic display names for departments and services
_DEPT_DISPLAY_AR = {
    "CustomerCare": "خدمة العملاء",
    "Teller":       "الصراف",
}

_SERVICE_DISPLAY_AR = {
    "Update KYC":   "تحديث بيانات العميل",
    "Loans":        "القروض",
    "Credit Cards": "بطاقات الائتمان",
    "Complaints":   "الشكاوى",
    "Withdrawal":   "السحب",
    "Deposit":      "الإيداع",
}


def _dept_lookup(department: str) -> list:
    norm = (department or "").strip().lower()
    for key, services in DEPARTMENTS.items():
        if key.lower() == norm:
            return services
    return []


# ---------------------------------------------------------------------------
# Intent aliases + valid intents
# ---------------------------------------------------------------------------

_INTENT_ALIASES: dict[str, str] = {
    "WITHDRAWAL": "BOOK_TOKEN", "WTHDRW": "BOOK_TOKEN", "WITHDAW": "BOOK_TOKEN",
    "WITHDRAW": "BOOK_TOKEN", "CASH_OUT": "BOOK_TOKEN", "DEPOSIT": "BOOK_TOKEN",
    "CASH_IN": "BOOK_TOKEN", "LOAN": "BOOK_TOKEN", "LOANS": "BOOK_TOKEN",
    "CREDIT_CARD": "BOOK_TOKEN", "CREDIT": "BOOK_TOKEN", "KYC": "BOOK_TOKEN",
    "UPDATE_KYC": "BOOK_TOKEN", "COMPLAINT": "BOOK_TOKEN", "COMPLAINTS": "BOOK_TOKEN",
    "WANT": "BOOK_TOKEN", "WANT_TOKEN": "BOOK_TOKEN", "NEED_TOKEN": "BOOK_TOKEN",
    "GET_TOKEN": "BOOK_TOKEN", "BOOK": "BOOK_TOKEN", "BOOK_QUEUE": "BOOK_TOKEN",
    "QUEUE": "BOOK_TOKEN", "APPOINTMENT": "BOOK_TOKEN", "SCHEDULE": "BOOK_TOKEN",
    "RESERVE": "BOOK_TOKEN", "NEW_TOKEN": "BOOK_TOKEN", "REQUEST_TOKEN": "BOOK_TOKEN",
    "TAKE_TOKEN": "BOOK_TOKEN", "NEED": "BOOK_TOKEN", "SERVICE": "BOOK_TOKEN",
    "BANKING_SERVICE": "BOOK_TOKEN", "TRANSACTION": "BOOK_TOKEN",
    "TOKEN_CHECK": "TOKEN_STATUS", "CHECK_TOKEN": "TOKEN_STATUS",
    "QUEUE_STATUS": "TOKEN_STATUS", "QUEUE_CHECK": "TOKEN_STATUS",
    "STATUS": "TOKEN_STATUS", "CHECK_STATUS": "TOKEN_STATUS",
    "CHECKIN": "CHECK_IN", "ARRIVE": "CHECK_IN", "ARRIVED": "CHECK_IN",
    "RATE": "RATING", "REVIEW": "RATING", "FEEDBACK": "RATING",
    "BRANCH": "NEAREST_BRANCH", "FIND_BRANCH": "NEAREST_BRANCH",
    "BRANCH_LOCATOR": "NEAREST_BRANCH",
    "GREETING": "SMALL_TALK", "GREET": "SMALL_TALK",
    "BYE": "SMALL_TALK", "GOODBYE": "SMALL_TALK",
    "ASSIST": "HELP", "ASSISTANCE": "HELP", "SUPPORT": "HELP",
    "CANCEL": "CANCEL_SESSION", "RESET": "CANCEL_SESSION",
    "QUIT": "CANCEL_SESSION", "STOP": "CANCEL_SESSION",
    "CONNECT_AGENT": "CONNECT_AGENT", "TALK_TO_AGENT": "CONNECT_AGENT",
    "SPEAK_TO_AGENT": "CONNECT_AGENT", "HUMAN": "CONNECT_AGENT",
    "AGENT": "CONNECT_AGENT", "CUSTOMER_SERVICE": "CONNECT_AGENT",
    "CONNECT_SESSION": "CONNECT_AGENT",
}

_VALID_INTENTS = {
    "BOOK_TOKEN", "TOKEN_STATUS", "CHECK_ACTIVE_TOKEN", "NEAREST_BRANCH",
    "CHECK_IN", "SCHEDULED_TIMES", "RATING", "CANCEL_SESSION",
    "HELP", "SMALL_TALK", "UNKNOWN", "CONNECT_AGENT", "FAQ"
}

# Empty fake IDs list – no rejection of real IDs
_FAKE_NATIONAL_IDS: set[str] = set()


# ---------------------------------------------------------------------------
# Entity questions + retries (bilingual)
# ---------------------------------------------------------------------------

_ENTITY_QUESTIONS_EN: dict[str, str] = {
    "nationalID":    "What's your National ID number?",
    "phone":         "What's your Saudi mobile number? (e.g. 0512345678)",
    "time":          "What time works best for you? (e.g. 10am or 2:30pm)",
    "token":         "What's your token number? (e.g. C001)",
    "agentRating":   "How would you rate the agent from 1 to 5?",
    "serviceRating": "How would you rate the overall service from 1 to 5?",
    "department":    "Which department do you need?\n\nCustomer Care\nTeller",
}

_ENTITY_QUESTIONS_AR: dict[str, str] = {
    "nationalID":    "ما هو رقم هويتك الوطنية؟",
    "phone":         "ما هو رقم جوالك السعودي؟ (مثال: 0512345678)",
    "time":          "ما هو الوقت المناسب لك؟ (مثال: 10 صباحاً أو 2:30 مساءً)",
    "token":         "ما هو رقم التوكن الخاص بك؟ (مثال: C001)",
    "agentRating":   "كيف تقيّم الموظف من 1 إلى 5؟",
    "serviceRating": "كيف تقيّم الخدمة بشكل عام من 1 إلى 5؟",
    "department":    "أي قسم تحتاج؟\n\nخدمة العملاء\nالصراف",
}

_ENTITY_RETRIES_EN: dict[str, str] = {
    "nationalID":    "Please enter your 10-digit National ID (starts with 1 or 2).",
    "phone":         "That didn't look right — try something like 0512345678.",
    "time":          "I couldn't read that time. Try '10am', '2:30pm', or '14:00'.",
    "token":         "Please enter a valid token like C001 or T003.",
    "agentRating":   "Just enter a number from 1 to 5 for the agent.",
    "serviceRating": "Just enter a number from 1 to 5 for the service.",
    "department":    "Please choose either Customer Care or Teller.",
    "service":       "Please choose one of the services listed above.",
    "branch":        "Please enter the branch.",
}

_ENTITY_RETRIES_AR: dict[str, str] = {
    "nationalID":    "يرجى إدخال رقم الهوية الوطنية المكوّن من 10 أرقام (يبدأ بـ 1 أو 2).",
    "phone":         "يبدو أن الرقم غير صحيح — حاول مثل: 0512345678.",
    "time":          "لم أتمكن من قراءة الوقت. جرب '10 صباحاً' أو '2:30 مساءً' أو '14:00'.",
    "token":         "يرجى إدخال توكن صحيح مثل C001 أو T003.",
    "agentRating":   "أدخل رقماً من 1 إلى 5 لتقييم الموظف.",
    "serviceRating": "أدخل رقماً من 1 إلى 5 لتقييم الخدمة.",
    "department":    "يرجى اختيار إما خدمة العملاء أو الصراف.",
    "service":       "يرجى اختيار إحدى الخدمات المذكورة أعلاه.",
    "branch":        "يرجى إدخال اسم الفرع.",
}

# Kept for backward compatibility
ENTITY_QUESTIONS = _ENTITY_QUESTIONS_EN
ENTITY_RETRIES   = _ENTITY_RETRIES_EN


def get_entity_question(field: str, lang: str = "en") -> str:
    questions = _ENTITY_QUESTIONS_AR if lang == "ar" else _ENTITY_QUESTIONS_EN
    return questions.get(field, f"Could you provide your {field}?" if lang == "en"
                         else f"هل يمكنك تقديم {field}؟")


def get_entity_retry(field: str, lang: str = "en") -> str:
    retries = _ENTITY_RETRIES_AR if lang == "ar" else _ENTITY_RETRIES_EN
    return retries.get(field, f"I didn't catch that — please provide your {field} again." if lang == "en"
                       else f"لم أفهم ذلك — يرجى تقديم {field} مرة أخرى.")


def _get_service_question(department: str, lang: str = "en") -> str:
    services = _dept_lookup(department)
    if not services:
        return "Which service do you need?" if lang == "en" else "ما الخدمة التي تحتاجها؟"
    if lang == "ar":
        ar_services = [_SERVICE_DISPLAY_AR.get(s, s) for s in services]
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(ar_services))
        return f"ما الخدمة التي تحتاجها؟\n\n{numbered}"
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(services))
    return f"Which service do you need?\n\n{numbered}"


# ---------------------------------------------------------------------------
# Typo / fuzzy synonym maps (Arabic additions)
# ---------------------------------------------------------------------------

_SERVICE_TYPOS = {
    "depois": "deposit", "deposite": "deposit", "deeposit": "deposit",
    "dposit": "deposit", "depost": "deposit", "depsoit": "deposit",
    "dipozit": "deposit", "depoit": "deposit", "deopist": "deposit",
    "cash in": "deposit", "put money": "deposit", "add money": "deposit",
    "top up": "deposit", "save money": "deposit",
    "wthdrwal": "withdrawal", "wthdrw": "withdrawal", "wthdraw": "withdrawal",
    "withraw": "withdrawal", "withdrawl": "withdrawal", "withdaw": "withdrawal",
    "widthdraw": "withdrawal", "withdra": "withdrawal", "withdawal": "withdrawal",
    "withdrwal": "withdrawal", "withdawl": "withdrawal", "withdrawel": "withdrawal",
    "widrawl": "withdrawal", "wihdraw": "withdrawal", "wdraw": "withdrawal",
    "witdrw": "withdrawal", "witdrwal": "withdrawal", "witdraw": "withdrawal",
    "cash out": "withdrawal", "take money": "withdrawal", "get cash": "withdrawal",
    "pull money": "withdrawal",
    "kc": "kyc", "kyc update": "update kyc", "id update": "update kyc",
    "lone": "loans", "loane": "loans", "borrow": "loans",
    "visa": "credit cards", "mastercard": "credit cards",
    "complain": "complaints", "issue": "complaints", "problem": "complaints",
    "tokn": "token", "tockn": "token", "tocken": "token",
    "tken": "token", "tkn": "token",
    "buk": "book", "bok": "book", "bk": "book",
    "wnt": "want", "wn": "want", "wat": "want",
    "ned": "need", "nedd": "need",
    "plz": "please", "pls": "please",
    "wanna": "want to", "wana": "want to",
    "heyyy": "hey", "heyy": "hey",
    "jus": "just", "jst": "just",
    "mony": "money",
    # Arabic synonyms mapped to English for unified matching
    "سحب": "withdrawal", "سحب نقدي": "withdrawal", "سحب مبلغ": "withdrawal",
    "إيداع": "deposit", "ايداع": "deposit", "إيداع نقدي": "deposit",
    "قرض": "loans", "قروض": "loans", "تمويل": "loans",
    "بطاقة ائتمان": "credit cards", "بطاقة": "credit cards",
    "شكوى": "complaints", "شكاوى": "complaints", "مشكلة": "complaints",
    "تحديث الهوية": "update kyc", "تحديث بيانات": "update kyc",
    "حجز موعد": "book token", "موعد": "book token",
    "رصيد": "token status", "حالة التوكن": "token status",
    "فرع": "nearest branch", "أقرب فرع": "nearest branch",
    "تقييم": "rating", "تقيم": "rating",
    "مساعدة": "help", "مساعده": "help",
    "وكيل": "agent", "موظف": "agent",
    "إلغاء": "cancel", "الغاء": "cancel",
}

_SERVICE_KEYWORDS = {
    "Update KYC":   ["kyc", "update kyc", "know your customer", "id update",
                     "تحديث الهوية", "تحديث بيانات", "هوية"],
    "Loans":        ["loan", "loans", "borrow", "finance", "lending",
                     "قرض", "قروض", "تمويل"],
    "Credit Cards": ["credit card", "credit cards", "visa", "mastercard", "debit card",
                     "بطاقة ائتمان", "بطاقة"],
    "Complaints":   ["complaint", "complaints", "complain", "issue", "problem", "unhappy", "feedback",
                     "شكوى", "شكاوى", "مشكلة"],
    "Withdrawal":   ["withdrawal", "withdraw", "cash out", "take money", "get cash", "pull money",
                     "سحب", "سحب نقدي"],
    "Deposit":      ["deposit", "cash in", "put money", "add money", "top up", "save money",
                     "إيداع", "ايداع"],
}

_DEPT_TELLER_KEYWORDS = ["teller", "withdraw", "withdrawal", "deposit", "cash",
                          "صراف", "سحب", "إيداع", "ايداع"]
_DEPT_CARE_KEYWORDS   = [
    "care", "customer", "kyc", "loan", "credit", "complaint",
    "issue", "problem", "feedback", "update",
    "خدمة العملاء", "عملاء", "قرض", "شكوى", "تحديث",
]

_VAGUE_TIMES = {
    "morning": "09:00", "afternoon": "13:00", "evening": "17:00",
    "night": "19:00", "noon": "12:00", "midday": "12:00",
    "lunch": "12:00", "after noon": "13:00", "asap": "09:00",
    "early": "08:00", "late": "16:00", "soon": "09:00", "midnight": "00:00",
    # Arabic vague times
    "صباح": "09:00", "صباحاً": "09:00", "الصباح": "09:00",
    "ظهر": "12:00", "الظهر": "12:00", "ظهراً": "12:00",
    "مساء": "15:00", "مساءً": "15:00", "المساء": "15:00",
    "عصر": "16:00", "العصر": "16:00",
    "ليل": "20:00", "الليل": "20:00",
}


# ---------------------------------------------------------------------------
# Branch helpers
# ---------------------------------------------------------------------------

def _maps_link(branch: dict) -> str:
    supplied = (
        branch.get("mapsLink")
        or branch.get("mapLink")
        or branch.get("googleMapsLink")
    )
    if supplied and str(supplied).startswith("http"):
        return supplied

    lat = branch.get("lat") or branch.get("latitude")
    lng = branch.get("lng") or branch.get("longitude")

    if not (lat and lng):
        loc = branch.get("location") or branch.get("coordinates") or {}
        if isinstance(loc, dict):
            lat = loc.get("lat") or loc.get("latitude")
            lng = loc.get("lng") or loc.get("longitude")

    if lat and lng:
        return f"https://maps.google.com/?q={lat},{lng}"

    name    = branch.get("name", "")
    address = branch.get("address", "")
    query   = f"{name} {address}".strip()
    return f"https://maps.google.com/?q={urllib.parse.quote(query)}"


def _sort_branches_nearest_first(branches: list) -> list:
    def _dist_metres(b: dict) -> float:
        raw = str(b.get("distance", "") or "").strip().lower()
        try:
            return float(raw) * 1000
        except ValueError:
            pass
        m = re.match(r'([\d.]+)\s*(km|m)', raw)
        if m:
            val, unit = float(m.group(1)), m.group(2)
            return val * 1000 if unit == "km" else val
        return float("inf")
    return sorted(branches, key=_dist_metres)


def _format_branch_option(index: int, branch: dict, is_nearest: bool, lang: str = "en") -> str:
    name    = branch.get("name", f"Branch {index}")
    dist    = branch.get("distance", "")
    drive   = branch.get("travelTime", "")
    waits   = branch.get("expectedWaitTime") or {}
    cc_wait = waits.get("CustomerCare", 0)
    tl_wait = waits.get("Teller", 0)
    link    = _maps_link(branch)

    if lang == "ar":
        badge = " ⭐ الأقرب" if is_nearest else ""
        dist_part = (
            f"{dist} بعيداً · {drive} دقيقة بالسيارة" if dist and drive
            else f"{dist} بعيداً" if dist
            else f"{drive} دقيقة بالسيارة" if drive
            else ""
        )
        return (
            f" {index}. {name}{badge}\n"
            f"📍 {dist_part}\n"
            f"🏦 خدمة العملاء: {cc_wait} دقيقة انتظار · الصراف: {tl_wait} دقيقة انتظار\n"
            f"🗺️ ({link})"
        )

    badge = " ⭐ Nearest" if is_nearest else ""
    dist_part = (
        f"{dist} away · {drive} min drive" if dist and drive
        else f"{dist} away" if dist
        else f"{drive} min drive" if drive
        else ""
    )
    return (
        f" {index}. {name}{badge}\n"
        f"📍 {dist_part}\n"
        f"🏦 Customer Care: {cc_wait} min wait · Teller: {tl_wait} min wait\n"
        f"🗺️ ({link})"
    )


def _format_branch_card(branch: dict, index: int, total: int, lang: str = "en") -> str:
    name     = branch.get("name", "Branch")
    distance = branch.get("distance", "")
    drive    = branch.get("travelTime", "")
    address  = branch.get("address", "")
    waits    = branch.get("expectedWaitTime") or {}
    cc_wait  = waits.get("CustomerCare", 0)
    tl_wait  = waits.get("Teller", 0)
    link     = _maps_link(branch)
    is_near  = (total == 1 or index == 0)

    dist_parts = []
    if distance:
        dist_parts.append(f"{distance} {'بعيداً' if lang == 'ar' else 'away'}")
    if drive:
        dist_parts.append(f"{drive} {'دقيقة بالسيارة' if lang == 'ar' else 'min drive'}")
    dist_line = " · ".join(dist_parts) if dist_parts else ""
    addr_line = f"\n📮 {address}" if address else ""

    if lang == "ar":
        badge = " ⭐ الأقرب" if is_near else ""
        return (
            f"{name}{badge}\n"
            f"📍 {dist_line}{addr_line}\n"
            f"🏦 خدمة العملاء: {cc_wait} دقيقة  ·  الصراف: {tl_wait} دقيقة\n"
            f"🗺️ {link}"
        )

    badge = " ⭐ Nearest" if is_near else ""
    return (
        f"{name}{badge}\n"
        f"📍 {dist_line}{addr_line}\n"
        f"🏦 Customer Care: {cc_wait} min wait  ·  Teller: {tl_wait} min wait\n"
        f"🗺️ {link}"
    )


def _build_nearest_branch_reply(backend_data, lang: str = "en") -> str:
    if not backend_data:
        return (
            "لم أتمكن من إيجاد فروع قريبة. يرجى المحاولة مجدداً أو زيارة موقعنا الإلكتروني."
            if lang == "ar" else
            "I couldn't find any branches nearby. Please try again or visit our website for branch locations."
        )

    branches = backend_data if isinstance(backend_data, list) else [backend_data]
    branches = [b for b in branches if isinstance(b, dict)]

    if not branches:
        return (
            "لم أتمكن من إيجاد فروع قريبة. يرجى المحاولة مجدداً أو زيارة موقعنا الإلكتروني."
            if lang == "ar" else
            "I couldn't find any branches nearby. Please try again or visit our website for branch locations."
        )

    branches = _sort_branches_nearest_first(branches)
    total    = len(branches)
    cards    = [_format_branch_card(b, i, total, lang) for i, b in enumerate(branches)]

    if lang == "ar":
        header = "إليك أقرب فرع لك:" if total == 1 else f"إليك جميع الفروع ({total} فروع):"
    else:
        header = "Here's the nearest branch to you:" if total == 1 else f"Here are all {total} branches:"

    return f"{header}\n\n" + "\n\n---\n\n".join(cards)


# ---------------------------------------------------------------------------
# Local intent classifier (Arabic keywords added)
# ---------------------------------------------------------------------------

_LOCAL_INTENT_RULES: list[tuple[str, list[str]]] = [
    ("CANCEL_SESSION",     ["cancel", "reset", "nevermind", "nvm", "quit", "stop", "start over",
                            "إلغاء", "الغاء", "توقف", "ابدأ من جديد", "انهِ"]),
    ("TOKEN_STATUS",       ["status", "wait time", "how long", "queue position",
                            "when will", "check status", "look at my token",
                            "look at token", "check token", "token status", "my token",
                            "how many people", "how many are", "people ahead",
                            "people waiting", "people in queue", "people before me",
                            "how many left", "am i next", "my position", "my turn",
                            "when should i come", "when do i come", "when is my turn",
                            "check when", "when will i be called", "people are there",
                            "حالة التوكن", "كم شخص", "وقت الانتظار", "دوري", "انتظار"]),
    ("BOOK_TOKEN",         ["book", "want token", "get token", "reserve", "appointment",
                            "schedule", "queue", "deposit", "withdraw", "withdrawal",
                            "kyc", "loan", "credit card", "complaint", "save money",
                            "حجز", "موعد", "إيداع", "ايداع", "سحب", "قرض", "شكوى", "بطاقة"]),
    ("CHECK_ACTIVE_TOKEN", ["active token", "my tokens", "do i have a token",
                            "توكن نشط", "هل لدي توكن"]),
    ("NEAREST_BRANCH",     ["nearest branch", "closest branch", "find branch",
                            "near me", "where is", "branch location",
                            "all branches", "show branches", "list branches",
                            "show all branches", "list all branches",
                            "أقرب فرع", "فرع قريب", "موقع الفرع", "جميع الفروع"]),
    ("SCHEDULED_TIMES",    ["time slots", "available times", "when can i", "schedule times",
                            "المواعيد المتاحة", "أوقات متاحة"]),
    ("RATING",             ["rate", "rating", "review", "score",
                            "تقييم", "تقيم", "قيّم"]),
    ("HELP",               ["help", "what can you do", "services", "options", "how do i",
                            "what do you", "what help", "what can", "nya what",
                            "مساعدة", "ماذا تستطيع", "خدمات", "كيف"]),
    ("SMALL_TALK",         ["hello", "hi", "hey", "thanks", "thank you", "bye",
                            "good morning", "good afternoon", "how are you",
                            "مرحبا", "مرحباً", "السلام عليكم", "شكراً", "شكرا", "وداعاً", "مع السلامة",
                            "صباح الخير", "مساء الخير", "كيف حالك"]),
    ("CONNECT_AGENT",      ["connect", "agent", "human", "talk to agent",
                            "speak to agent", "customer service", "real person",
                            "تواصل مع موظف", "موظف", "إنسان", "خدمة العملاء"]),
]

def _local_intent_classify(text: str) -> dict:
    norm   = _normalise_text(text)
    intent = "UNKNOWN"
    for candidate, keywords in _LOCAL_INTENT_RULES:
        if any(kw in norm for kw in keywords):
            intent = candidate
            break

    entities: dict = {
        "branch": None, "branchId": None, "date": None, "time": None,
        "department": None, "service": None, "token": None,
        "nationalID": None, "phone": None,
        "agentRating": None, "serviceRating": None, "skillGroup": None,
    }
    for field in ("nationalID", "phone", "time", "token", "agentRating", "serviceRating", "branch"):
        val = _extract_locally(field, norm)
        if val is not None:
            entities[field] = val

    return {"intent": intent, "entities": entities}


# ---------------------------------------------------------------------------
# Intent break detection (Arabic keywords added)
# ---------------------------------------------------------------------------

_INTENT_BREAK_RULES: list[tuple[str, list[str]]] = [
    ("TOKEN_STATUS", [
        "check my token", "check m token", "token status", "my token status",
        "check status", "how long", "wait time", "queue position",
        "when will i be called", "how many people", "how many are there",
        "how many in queue", "how many left", "people ahead", "people before me",
        "people waiting", "people in queue", "how many waiting",
        "people are there", "are there people", "many people",
        "my turn", "when is my turn", "when should i come",
        "when do i come", "when will i", "am i next", "my position", "what position",
        "i have token", "i have a token", "have a token",
        "actually i have", "i already have token", "already have a token",
        "just check", "just want to check",
        "حالة التوكن", "كم شخص", "وقت الانتظار", "دوري", "انتظاري",
        "لدي توكن", "عندي توكن", "تحقق من التوكن",
    ]),
    ("BOOK_TOKEN", [
        "i need to withdraw", "i need to deposit", "i want to withdraw",
        "i want to deposit", "i need to witdrw", "i want to witdrw",
        "need to withdraw", "want to withdraw", "need to deposit",
        "want to deposit", "i need to book", "i want to book",
        "book a token", "get a token", "make an appointment",
        "أريد سحب", "أريد إيداع", "احتاج موعد", "حجز موعد",
    ]),
    ("CANCEL_SESSION",     ["cancel", "reset", "nevermind", "nvm", "quit", "stop", "start over",
                            "إلغاء", "الغاء", "توقف", "ابدأ من جديد"]),
    ("NEAREST_BRANCH",     ["nearest branch", "closest branch", "find branch", "near me",
                            "all branches", "show branches", "list branches",
                            "show all branches", "list all branches",
                            "أقرب فرع", "جميع الفروع"]),
    ("CHECK_ACTIVE_TOKEN", ["active token", "my tokens", "do i have a token",
                            "توكن نشط", "هل لدي توكن"]),
    ("HELP",               ["help", "what can you do", "what help", "nya what",
                            "مساعدة", "ماذا تستطيع"]),
    ("SMALL_TALK",         ["hey", "hello", "hi ", " hi", "thanks", "bye",
                            "مرحبا", "مرحباً", "شكراً", "وداعاً"]),
    ("CONNECT_AGENT",      ["connect", "agent", "human", "talk to agent", "speak to agent",
                            "موظف", "تواصل مع موظف"]),
]


def detect_intent_break(text: str) -> str | None:
    norm = _normalise_text(text)
    for intent, keywords in _INTENT_BREAK_RULES:
        if any(kw in norm for kw in keywords):
            logger.info(f"[IntentBreak] Keyword {next(kw for kw in keywords if kw in norm)!r} → {intent!r}")
            return intent
    return None


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

INTENT_PROMPT = """\
You are a JSON-only banking intent classifier. Output exactly one JSON object, nothing else.
The user may write in English or Arabic. Understand both languages equally.

INTENTS (pick ONLY from this exact list — never invent new ones):
BOOK_TOKEN | TOKEN_STATUS | CHECK_ACTIVE_TOKEN | NEAREST_BRANCH | CHECK_IN | SCHEDULED_TIMES | RATING | CANCEL_SESSION | HELP | SMALL_TALK | UNKNOWN

CRITICAL PRIORITY RULES (apply in this order):
1. If user asks about "status", "check token", "queue position", "how many people", "wait time", "my turn", "حالة التوكن", "كم شخص", "وقت الانتظار", "دوري" → TOKEN_STATUS
2. If user asks about "active token", "my tokens", "do i have a token", "توكن نشط", "هل لدي توكن" → CHECK_ACTIVE_TOKEN
3. If user asks about "nearest branch", "find branch", "location", "أقرب فرع", "موقع الفرع" → NEAREST_BRANCH
4. If user asks about "rate", "rating", "review", "تقييم", "قيّم" → RATING
5. If user asks about "help", "what can you do", "services", "مساعدة", "ماذا تستطيع" → HELP
6. If user greets or says thanks → SMALL_TALK
7. If user wants to cancel → CANCEL_SESSION
8. If user wants to talk to agent → CONNECT_AGENT
9. For ANY banking service request (withdraw, deposit, loan, kyc, credit card, complaint, book appointment, حجز, سحب, إيداع, قرض, شكوى) → BOOK_TOKEN

ENTITY EXTRACTION:
- nationalID: 10 digits starting with 1 or 2
- phone: Saudi mobile → 05xxxxxxxx
- time: any format → HH:MM 24h ONLY
- token: letter + 1-4 digits e.g. C001, T005 (uppercase)
- agentRating / serviceRating: integer 1-5
- All entity values must be plain strings or numbers — NEVER arrays or lists.
- CRITICAL: Only extract values EXPLICITLY present in the user's message. Never invent or guess.
- CRITICAL: If the entity isn't present, return null.

OUTPUT — ONE JSON object only, no markdown, no explanation:
{{"intent":"INTENT","entities":{{"branch":null,"branchId":null,"date":null,"time":null,"department":null,"service":null,"token":null,"nationalID":null,"phone":null,"agentRating":null,"serviceRating":null,"skillGroup":null}}}}

Message: "{user_message}"
"""


SMALL_TALK_PROMPT_EN = """\
You are a professional banking assistant. Reply to this message in 1-2 short sentences (under 30 words). Do not explain anything, just reply naturally.
End with what you can help with. No bullet points.

Message: "{user_message}"
Reply:"""

SMALL_TALK_PROMPT_AR = """\
أنت مساعد بنكي محترف. أجب على هذه الرسالة في جملة أو جملتين قصيرتين (أقل من 30 كلمة). لا تشرح أي شيء، فقط أجب بشكل طبيعي.
اختم بما يمكنك مساعدته. بدون نقاط.

الرسالة: "{user_message}"
الرد:"""

HELP_RESPONSE_EN = (
    "📅 Book an appointment\n"
    "🔍 Check token status\n"
    "✅ Check active token\n"
    "📍 Find nearest branch\n"
    "⭐ Rate experience\n"
    "🤵 Connect to agent\n\n"
    "Just tell me what you need! 😊"
)

HELP_RESPONSE_AR = (
    "📅 حجز موعد\n"
    "🔍 التحقق من حالة التوكن\n"
    "✅ التحقق من التوكن النشط\n"
    "📍 إيجاد أقرب فرع\n"
    "⭐ تقييم الخدمة\n"
    "🤵 التواصل مع موظف\n\n"
    "فقط أخبرني بما تحتاجه! 😊"
)


def get_help_response(lang: str = "en") -> str:
    return HELP_RESPONSE_AR if lang == "ar" else HELP_RESPONSE_EN


# ---------------------------------------------------------------------------
# Reply prompt builder
# ---------------------------------------------------------------------------

def _build_reply_prompt(intent: str, backend_data: dict, lang: str = "en") -> str:
    lang_instruction = (
        "IMPORTANT: Reply in Arabic only."
        if lang == "ar" else
        "IMPORTANT: Reply in English only."
    )
    if intent == "CHECK_IN":
        ok = backend_data.get("success", False)
        if lang == "ar":
            action = "نجح تسجيل الوصول، أخبرهم بالانتظار" if ok else "فشل تسجيل الوصول، اقترح التحدث مع الموظفين"
        else:
            action = "Check-in succeeded, tell them to wait" if ok else "Check-in failed, suggest speaking with staff"
        return (
            f"Banking chatbot. {action}. {lang_instruction} "
            f"1-2 sentences. Stop after second sentence.\nReply:"
        )
    if intent == "RATING":
        ok = backend_data.get("success", False)
        if lang == "ar":
            action = "تم حفظ التقييم، اشكرهم بحرارة" if ok else "فشل التقييم، اعتذر واقترح المحاولة مرة أخرى"
        else:
            action = "Rating saved, thank them warmly" if ok else "Rating failed, apologise and suggest trying again"
        return (
            f"Banking chatbot. {action}. {lang_instruction} "
            f"1-2 sentences. Stop after second sentence.\nReply:"
        )
    if intent == "SCHEDULED_TIMES":
        times = backend_data.get("scheduledTimes", [])
        if not times:
            if lang == "ar":
                return f"مساعد بنكي. لا توجد مواعيد اليوم. اقترح الحضور مباشرة أو التحقق لاحقاً. {lang_instruction} جملتان.\nالرد:"
            return "Banking chatbot. No slots today. Suggest walk-in or checking later. 2 sentences. Stop after second sentence.\nReply:"
        slot_list = ', '.join(times)
        if lang == "ar":
            return f"مساعد بنكي. المواعيد المتاحة: {slot_list}. اسأل أيها يناسبهم. {lang_instruction} جملتان.\nالرد:"
        return f"Banking chatbot. Available slots: {slot_list}. Ask which works best. {lang_instruction} 2 sentences. Stop after second sentence.\nReply:"

    return (
        f"Banking chatbot. System returned: {json.dumps(backend_data, ensure_ascii=False)}\n"
        f"Write a short warm reply using only the above data. {lang_instruction} 2 sentences. Stop after second sentence.\nReply:"
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

async def _ollama(prompt: str) -> str:
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(OLLAMA_URL, json={
            "model":  OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        })
        response.raise_for_status()
        raw = response.json()["response"].strip()

        depth, last_close = 0, -1
        for i, ch in enumerate(raw):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    last_close = i
                    break
        if last_close != -1:
            raw = raw[:last_close + 1]

        return raw


def _normalise_text(text: str) -> str:
    # Convert Arabic digits FIRST
    text = _fix_arabic_digits(text)
    text = text.strip().lower()
    # Normalise common Arabic letter variants
    text = re.sub(r'[أإآ]', 'ا', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'ى', 'ي', text)
    for typo, correct in _SERVICE_TYPOS.items():
        text = re.sub(r'\b' + re.escape(typo) + r'\b', correct, text)
    return text


def _extract_locally(field_name: str, text: str):
    # Apply digit conversion first
    text = _fix_arabic_digits(text)
    text_lower = _normalise_text(text)

    if field_name == "nationalID":
        # Removed \b boundaries to match numbers at start/end of string
        m = re.search(r'([12]\d{9})', text)
        if m:
            value = m.group(1)
            # Fake ID check removed (set is empty anyway)
            logger.info(f"[Entity] Successfully extracted nationalID: {value}")
            return value
        return None

    if field_name == "branch":
        if "al hamra" in text_lower or "hamra" in text_lower or "الحمراء" in text_lower:
            return "Al Hamra Branch"
        if "al nahda" in text_lower or "nahda" in text_lower or "النهضة" in text_lower or "النهده" in text_lower:
            return "Al Nahda Branch"
        return None

    if field_name == "phone":
        cleaned = re.sub(r'[\s\-\.\(\)]+', '', text)
        for pattern, prefix in [
            (r'(?:\+966|00966)(5\d{8})', "0"),
            (r'(?<!\d)966(5\d{8})(?!\d)', "0"),
        ]:
            m = re.search(pattern, cleaned)
            if m:
                return prefix + m.group(1)
        m = re.search(r'\b(05\d{8})\b', cleaned)
        return m.group(1) if m else None

    if field_name == "time":
        for phrase, hhmm in _VAGUE_TIMES.items():
            if phrase in text_lower:
                return hhmm
        m = re.search(r'\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|صباحاً|مساءً|ص|م)\b', text_lower)
        if m:
            hour   = int(m.group(1))
            minute = int(m.group(2)) if m.group(2) else 0
            suffix = m.group(3)
            is_pm  = suffix in ("pm", "مساءً", "م")
            is_am  = suffix in ("am", "صباحاً", "ص")
            if is_pm and hour != 12:
                hour += 12
            elif is_am and hour == 12:
                hour = 0
            if 0 <= hour <= 23 and 0 <= minute <= 59:
                return f"{hour:02d}:{minute:02d}"
        m = re.search(r'\b([01]?\d|2[0-3])[:\.]([0-5]\d)\b', text)
        if m:
            return f"{int(m.group(1)):02d}:{m.group(2)}"
        m = re.match(r'^\s*(\d{1,2})\s*$', text.strip())
        if m:
            hour = int(m.group(1))
            if 1 <= hour <= 23:
                return f"{hour:02d}:00"
        return None

    if field_name in ("agentRating", "serviceRating"):
        m = re.search(r'\b([1-5])\b', text)
        return int(m.group(1)) if m else None

    if field_name == "token":
        m = re.search(r'\b([A-Za-z]\d{1,4})\b', text)
        return m.group(1).upper() if m else None

    return None


def _parse_json_response(raw: str, fallback: dict) -> dict:
    if "```" in raw:
        for part in raw.split("```"):
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                raw = part
                break

    raw = re.sub(r',\s*([}\]])', r'\1', raw)

    brace_count = 0
    start = None
    for i, char in enumerate(raw):
        if char == '{':
            if start is None:
                start = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start is not None:
                try:
                    return json.loads(raw[start:i + 1])
                except json.JSONDecodeError as e:
                    logger.error(f"[Ollama] JSON parse error: {e} | raw: {raw[:200]!r}")
                    return fallback

    logger.error(f"[Ollama] No valid JSON | raw: {raw[:200]!r}")
    return fallback


def _fuzzy_resolve_department(text: str) -> str | None:
    norm = _normalise_text(text)
    for kw in _DEPT_TELLER_KEYWORDS:
        if kw in norm:
            return "Teller"
    for kw in _DEPT_CARE_KEYWORDS:
        if kw in norm:
            return "CustomerCare"
    return None


def _fuzzy_resolve_service(text: str, department: str) -> str | None:
    allowed = _dept_lookup(department)
    norm    = _normalise_text(text)
    for service in allowed:
        for kw in _SERVICE_KEYWORDS.get(service, []):
            if kw in norm:
                return service
    return None


_SERVICE_TO_DEPT: dict[str, str] = {
    service: dept
    for dept, services in DEPARTMENTS.items()
    for service in services
}


def _get_department_for_service(service: str) -> str | None:
    return _SERVICE_TO_DEPT.get(service)


def _fuzzy_resolve_service_from_message(text: str) -> dict | None:
    norm = _normalise_text(text)
    for service, keywords in _SERVICE_KEYWORDS.items():
        if any(kw in norm for kw in keywords):
            dept = _get_department_for_service(service)
            if dept:
                return {"service": service, "department": dept}
    return None


def _canonical_department(raw: str) -> str | None:
    norm = raw.strip().lower()
    # Arabic mappings
    if any(kw in norm for kw in ["خدمة العملاء", "عملاء", "customer care", "customercare"]):
        return "CustomerCare"
    if any(kw in norm for kw in ["صراف", "الصراف", "teller"]):
        return "Teller"
    for dept in DEPARTMENTS:
        if norm == dept.lower() or dept.lower() in norm or norm in dept.lower():
            return dept
    return None


def _sanitise_entity_value(value, field_name: str = ""):
    if isinstance(value, list):
        if len(value) == 1:
            value = value[0]
        else:
            return None

    if field_name == "time" and isinstance(value, str):
        if not re.match(r'^\d{1,2}:\d{2}$', value.strip()):
            logger.warning(f"[Sanitise] Rejecting malformed Ollama time {value!r}")
            return None

    if isinstance(value, str) and value.upper() in (_VALID_INTENTS | set(_INTENT_ALIASES)):
        return None

    # Fake ID check is now harmless because set is empty
    if isinstance(value, str) and value in _FAKE_NATIONAL_IDS:
        logger.warning(f"[Sanitise] Rejecting hallucinated nationalID: {value!r}")
        return None

    return value


# ---------------------------------------------------------------------------
# FAQ (bilingual)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FAQEntry:
    text_en: str
    text_ar: str
    keywords: tuple[str, ...]
    file: str | None = None


FAQ_DB: list[FAQEntry] = [
    FAQEntry(
        text_en="To open an account, bring your ID and proof of address. Fill the application form at any branch.",
        text_ar="لفتح حساب، أحضر هويتك وإثبات العنوان. يمكنك تعبئة نموذج الطلب في أي فرع.",
        keywords=("open account", "new account", "create account", "open a bank",
                  "فتح حساب", "حساب جديد", "إنشاء حساب"),
        file="/static/forms/open_account_form.pdf",
    ),
    FAQEntry(
        text_en="You need ID, salary slip, and last 3 months bank statements.",
        text_ar="تحتاج إلى هويتك، وقسيمة الراتب، وكشف حساب آخر 3 أشهر.",
        keywords=("loan documents", "documents needed", "what do i need",
                  "what documents for loan", "documents required for loan",
                  "what documents do i need for a loan", "documents for loan application",
                  "وثائق القرض", "مستندات القرض", "ما الوثائق", "ماذا أحتاج للقرض"),
    ),
    FAQEntry(
        text_en="Branches are open from 9 AM to 5 PM, Sunday to Thursday.",
        text_ar="الفروع مفتوحة من الساعة 9 صباحاً حتى 5 مساءً، من الأحد إلى الخميس.",
        keywords=("working hours", "open hours", "what time", "branch hours", "hours open",
                  "ساعات العمل", "أوقات العمل", "متى يفتح", "وقت الفتح"),
    ),
]

_FAQ_FALLBACK_EN = "I couldn't find an answer to that. Please contact an agent for more info."
_FAQ_FALLBACK_AR = "لم أتمكن من إيجاد إجابة. يرجى التواصل مع موظف للمزيد من المعلومات."


async def handle_faq(user_text: str, lang: str = "en") -> dict:
    """
    Returns {"text": ..., "file": ...} on a keyword match, or {} on no match.
    """
    text = user_text.lower().strip()

    # Special case: any question about documents for loan
    if ("document" in text or "paperwork" in text or "وثائق" in text or "مستندات" in text) \
            and ("loan" in text or "قرض" in text):
        for entry in FAQ_DB:
            if "loan documents" in entry.text_en.lower() or "documents needed" in entry.text_en.lower():
                return {
                    "text": entry.text_ar if lang == "ar" else entry.text_en,
                    "file": entry.file,
                }

    for entry in FAQ_DB:
        if any(kw in text for kw in entry.keywords):
            return {
                "text": entry.text_ar if lang == "ar" else entry.text_en,
                "file": entry.file,
            }

    return {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def extract_intent(user_message: str) -> dict:
    normalised = _normalise_text(user_message)

    # ==================================================================
    # CHECK FAQ FIRST - Before any classification
    # ==================================================================
    lang = detect_language(user_message)
    faq_match = await handle_faq(user_message, lang)
    if faq_match.get("text"):
        logger.info(f"[Intent] FAQ detected, returning FAQ intent")
        return {
            "intent": "FAQ",
            "entities": {
                "branch": None, "branchId": None, "date": None, "time": None,
                "department": None, "service": None, "token": None,
                "nationalID": None, "phone": None,
                "agentRating": None, "serviceRating": None, "skillGroup": None,
            }
        }

    # Step 1: local classifier (primary)
    local = _local_intent_classify(normalised)

    # Step 2: Ollama (entity extraction + tiebreaker)
    ollama_result = None
    try:
        prompt        = INTENT_PROMPT.format(user_message=normalised)
        raw           = await _ollama(prompt)
        logger.info(f"[Ollama] Raw intent: {raw[:200]!r}")
        ollama_result = _parse_json_response(raw, {"intent": "UNKNOWN", "entities": {}})

        if ollama_result and ollama_result.get("intent"):
            raw_intent = ollama_result["intent"].upper()
            canonical  = _INTENT_ALIASES.get(raw_intent)
            if canonical:
                logger.warning(f"[Intent] Ollama fabricated intent {raw_intent!r} → remapped to {canonical!r}")
                ollama_result["intent"] = canonical
            elif raw_intent not in _VALID_INTENTS:
                logger.warning(f"[Intent] Ollama returned unknown intent {raw_intent!r} → discarding")
                ollama_result["intent"] = "UNKNOWN"

    except httpx.ConnectError:
        logger.error("[Ollama] Cannot connect")
    except Exception as e:
        logger.error(f"[Ollama] extract_intent error: {e}")

    # Step 3: sanitise + merge entities
    ollama_entities = {}
    if ollama_result:
        for k, v in (ollama_result.get("entities") or {}).items():
            v = _sanitise_entity_value(v, field_name=k)
            if v is not None:
                ollama_entities[k] = v

    # Step 4: pick intent
    if local["intent"] != "UNKNOWN":
        merged = {**(local.get("entities") or {}), **ollama_entities}
        merged = {k: v for k, v in merged.items() if v is not None}
        result = {"intent": local["intent"], "entities": merged}
        logger.info(f"[Intent] Local classified: {local['intent']!r}")
    else:
        if ollama_result and ollama_result.get("intent") not in ("UNKNOWN", None, ""):
            merged = {**(local.get("entities") or {}), **ollama_entities}
            merged = {k: v for k, v in merged.items() if v is not None}
            result = {"intent": ollama_result["intent"], "entities": merged}
            logger.info(f"[Intent] Ollama tiebreaker: {ollama_result['intent']!r}")
        else:
            result = local
            logger.info("[Intent] Both UNKNOWN — using local fallback")

    # Step 5: pre-populate department + service for BOOK_TOKEN
    if result["intent"] == "BOOK_TOKEN":
        entities = result.setdefault("entities", {})

        if entities.get("department"):
            canonical = _canonical_department(str(entities["department"]))
            if canonical:
                entities["department"] = canonical
            else:
                logger.warning(f"[Intent] Unrecognised department {entities['department']!r} — clearing")
                entities["department"] = None

        if not entities.get("service"):
            resolved = _fuzzy_resolve_service_from_message(normalised)
            if resolved:
                entities["service"]    = resolved["service"]
                entities["department"] = resolved["department"]
                logger.info(f"[Intent] Pre-populated service={entities['service']!r} dept={entities['department']!r}")

        if entities.get("service") and not entities.get("department"):
            entities["department"] = _get_department_for_service(entities["service"])
            logger.info(f"[Intent] Derived department={entities['department']!r} from service")

        if entities.get("department") and not entities.get("service"):
            dept_services = _dept_lookup(str(entities["department"]))
            if len(dept_services) == 1:
                entities["service"] = dept_services[0]
                logger.info(f"[Intent] Auto-filled single service={entities['service']!r}")

    logger.info(f"[Intent] Final: {result['intent']!r} | entities: {result.get('entities')}")
    return result


async def handle_small_talk(user_message: str, lang: str = "en") -> str:
    if lang == "ar":
        prompt = SMALL_TALK_PROMPT_AR.format(user_message=user_message)
        fallback = "أهلاً! 😊 يمكنني مساعدتك في الحجوزات، حالة التوكن، معلومات الفروع، والمزيد — فقط قل ما تحتاجه!"
    else:
        prompt   = SMALL_TALK_PROMPT_EN.format(user_message=user_message)
        fallback = "Hey there! 😊 I can help with bookings, token status, branch info, and more — just say the word!"
    try:
        reply     = await _ollama(prompt)
        sentences = re.split(r'(?<=[.?!؟])\s+', reply.strip())
        reply     = " ".join(s.strip() for s in sentences[:2] if s.strip())
        logger.info(f"[Ollama] Small talk: {reply!r}")
        return reply
    except Exception as e:
        logger.error(f"[Ollama] Small talk failed: {e}")
        return fallback


async def handle_help(lang: str = "en") -> str:
    return get_help_response(lang)


async def ask_entity_question(field: str, intent: str, collected: dict,
                               branches: list = [], lang: str = "en") -> str:
    if field == "branch":
        if not branches:
            return (
                "أي فرع تريد زيارته؟" if lang == "ar"
                else "Which branch would you like to visit?"
            )
        sorted_branches = _sort_branches_nearest_first(branches)
        logger.info(f"[ask_entity_question] branch picker: {len(branches)} branches")
        if lang == "ar":
            lines = ["يرجى اختيار الفرع الذي تريد زيارته:\n"]
        else:
            lines = ["Please choose a branch to visit:\n"]
        for i, b in enumerate(sorted_branches):
            lines.append(_format_branch_option(i + 1, b, is_nearest=(i == 0), lang=lang))
        lines.append(
            "\nفقط أجب برقم الفرع أو اسمه. 😊" if lang == "ar"
            else "\nJust reply with the number or branch name. 😊"
        )
        return "\n\n".join(lines)

    if field == "service":
        dept = collected.get("department", "")
        return _get_service_question(dept, lang)

    return get_entity_question(field, lang)


async def ask_retry_message(field: str, intent: str, collected: dict, lang: str = "en") -> str:
    if field == "service":
        dept     = collected.get("department", "")
        services = _dept_lookup(dept)
        if services:
            if lang == "ar":
                ar_services = [_SERVICE_DISPLAY_AR.get(s, s) for s in services]
                numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(ar_services))
                return f"يرجى اختيار إحدى هذه الخدمات:\n\n{numbered}"
            numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(services))
            return f"Please choose one of these services:\n\n{numbered}"
        return (
            "يرجى الاختيار من الخدمات المتاحة المذكورة أعلاه." if lang == "ar"
            else "Please choose from the available services listed above."
        )

    if field == "branch":
        return get_entity_retry("branch", lang)

    return get_entity_retry(field, lang)


async def ask_confirmation(entities: dict, lang: str = "en") -> str:
    _DEPT_DISPLAY_EN = {"CustomerCare": "Customer Care", "Teller": "Teller"}
    dept         = entities.get("department", "")
    national_id  = entities.get("nationalID", "")
    phone        = entities.get("phone", "")
    masked_id    = f"{'*' * 6}{national_id[-4:]}" if national_id else "—"
    masked_phone = f"{'*' * 5}{phone[-4:]}"       if phone       else "—"
    time_val     = entities.get("time", "")

    if lang == "ar":
        dept_display    = _DEPT_DISPLAY_AR.get(dept, dept)
        service_display = _SERVICE_DISPLAY_AR.get(entities.get("service", ""), entities.get("service", "—"))
        time_display    = time_val if time_val else "حضور مباشر"
        return (
            f"يرجى تأكيد موعدك:\n"
            f"• رقم الهوية: {masked_id}\n"
            f"• الجوال: {masked_phone}\n"
            f"• الفرع: {entities.get('branch', '—')}\n"
            f"• القسم: {dept_display}\n"
            f"• الخدمة: {service_display}\n"
            f"• الوقت: {time_display}\n\n"
            f"أجب بـ نعم للتأكيد، أو لا للإلغاء والبدء من جديد."
        )

    dept_display = _DEPT_DISPLAY_EN.get(dept, dept)
    time_display = time_val if time_val else "walk-in"
    return (
        f"Please confirm your appointment:\n"
        f"• National ID: {masked_id}\n"
        f"• Phone: {masked_phone}\n"
        f"• Branch: {entities.get('branch', '—')}\n"
        f"• Department: {dept_display}\n"
        f"• Service: {entities.get('service', '—')}\n"
        f"• Time: {time_display}\n\n"
        f"Reply yes to confirm, or no to cancel and start over."
    )


async def generate_confirmation(intent: str, entities: dict, lang: str = "en") -> str:
    parts = []
    if entities.get("branch"):     parts.append(str(entities["branch"]))
    if entities.get("department"): parts.append(str(entities["department"]).title())
    if entities.get("service"):    parts.append(str(entities["service"]))
    if entities.get("token"):      parts.append(f"token {entities['token']}")
    if entities.get("time"):       parts.append(f"{'في الساعة' if lang == 'ar' else 'at'} {entities['time']}")

    detail = (" — " if lang == "en" else " — ") + ", ".join(parts) if parts else ""

    if lang == "ar":
        task_map = {
            "BOOK_TOKEN":         "جاري حجز توكنك",
            "TOKEN_STATUS":       "جاري التحقق من حالة قائمة الانتظار",
            "CHECK_ACTIVE_TOKEN": "جاري البحث عن توكناتك",
            "CHECK_IN":           "جاري تسجيل وصولك",
            "RATING":             "جاري حفظ تقييمك",
            "NEAREST_BRANCH":     "جاري البحث عن الفروع القريبة",
            "SCHEDULED_TIMES":    "جاري جلب المواعيد المتاحة",
        }
    else:
        task_map = {
            "BOOK_TOKEN":         "Booking your token",
            "TOKEN_STATUS":       "Checking your queue status",
            "CHECK_ACTIVE_TOKEN": "Looking up your tokens",
            "CHECK_IN":           "Checking you in",
            "RATING":             "Saving your rating",
            "NEAREST_BRANCH":     "Finding nearby branches",
            "SCHEDULED_TIMES":    "Fetching available slots",
        }
    default = "جاري معالجة طلبك" if lang == "ar" else "Processing your request"
    return f"{task_map.get(intent, default)}{detail}... ⏳"


async def extract_entity_value(field_name: str, question: str, user_message: str):
    # Normalisation includes digit conversion
    normalised  = _normalise_text(user_message)
    local_value = _extract_locally(field_name, normalised)
    if local_value is not None:
        logger.info(f"[Entity] '{field_name}' local: {local_value!r}")
        return local_value

    # Only for non-nationalID fields we use Ollama (nationalID already handled above)
    example_warning = ""
    if field_name == "nationalID":
        example_warning = (
            "\nCRITICAL: Only return a value if the user EXPLICITLY stated digits in their message."
            "\nNEVER return example values like 1234567890, 1000000000, or any placeholder."
            "\nIf no ID digits appear in the text below, return null.\n"
        )

    prompt = (
        f'Extract "{field_name}" from: "{normalised}"\n'
        f'- nationalID: 10 digits starting 1 or 2\n'
        f'- phone: 05xxxxxxxx\n'
        f'- time: HH:MM 24h ONLY (morning/صباح=09:00, afternoon/ظهر=12:00, evening/مساء=15:00)\n'
        f'- token: letter+digits uppercase e.g. T005\n'
        f'- agentRating/serviceRating: 1-5\n'
        f'The user may write in Arabic or English. Understand both.\n'
        f'{example_warning}'
        f'Return ONLY the plain value or null. Never return a list or array.\nValue:'
    )
    try:
        raw = (await _ollama(prompt)).strip()
        if raw.lower() not in ("null", "none", "", "n/a"):
            validated = _extract_locally(field_name, raw)
            logger.info(f"[Entity] '{field_name}' ollama={raw[:120]!r} → validated={validated!r}")
            if field_name == "nationalID" and validated in _FAKE_NATIONAL_IDS:
                logger.warning(f"[Entity] Rejecting hallucinated nationalID from Ollama: {validated!r}")
                return None
            return validated
    except Exception as e:
        logger.error(f"[Ollama] extract_entity_value failed for '{field_name}': {e}")
    return None


async def resolve_department(text: str) -> str | None:
    local = _fuzzy_resolve_department(text)
    if local:
        logger.info(f"[Department] Local: {local!r}")
        return local
    try:
        norm   = _normalise_text(text)
        prompt = (
            f'Department from (may be English or Arabic): "{norm}"\n'
            f'Options: CustomerCare (خدمة العملاء), Teller (الصراف)\n'
            f'Return exactly "CustomerCare" or "Teller" or null.\nAnswer:'
        )
        raw       = (await _ollama(prompt)).strip()
        canonical = _canonical_department(raw)
        if canonical:
            logger.info(f"[Department] Ollama resolved: {canonical!r}")
            return canonical
    except Exception as e:
        logger.warning(f"[Ollama] resolve_department failed: {e}")
    return None


async def resolve_service(text: str, department: str) -> str | None:
    local = _fuzzy_resolve_service(text, department)
    if local:
        logger.info(f"[Service] Local: {local!r}")
        return local

    allowed = _dept_lookup(department)
    if not allowed:
        return None
    try:
        norm   = _normalise_text(text)
        ar_options = [f"{s} ({_SERVICE_DISPLAY_AR.get(s, '')})" for s in allowed]
        prompt = (
            f'Service from (may be English or Arabic): "{norm}"\nDept: {department}\n'
            f'Options: {", ".join(ar_options)}\n'
            f'Return the exact English service name or null.\nAnswer:'
        )
        raw = (await _ollama(prompt)).strip()
        for service in allowed:
            if service.lower() in raw.lower():
                logger.info(f"[Service] Ollama resolved: {service!r}")
                return service
    except Exception as e:
        logger.warning(f"[Ollama] resolve_service failed: {e}")
    return None


async def resolve_branch(text: str, branches: list) -> dict | None:
    norm            = _normalise_text(text)
    sorted_branches = _sort_branches_nearest_first(branches)

    m = re.search(r'\b([1-9])\b', norm)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(sorted_branches):
            branch = sorted_branches[idx]
            logger.info(f"[Branch] Selected by number {m.group(1)}: {branch.get('name')!r}")
            return branch

    for b in sorted_branches:
        branch_name = (b.get("name") or "").lower()
        if norm in branch_name or branch_name in norm:
            logger.info(f"[Branch] Matched by name: {b.get('name')!r}")
            return b

    best_match, best_score = None, 0.6
    for b in sorted_branches:
        branch_name = (b.get("name") or "").lower()
        common = sum(1 for c in norm if c in branch_name)
        score  = common / max(len(norm), len(branch_name), 1)
        if score > best_score:
            best_score, best_match = score, b
    if best_match:
        logger.info(f"[Branch] Fuzzy matched '{text}' -> {best_match.get('name')!r} (score={best_score:.2f})")
        return best_match

    logger.info(f"[Branch] No match for {text!r}")
    return None


async def format_reply(user_message: str, intent: str, backend_data: dict,
                       lang: str = "en") -> str:

    if intent == "BOOK_TOKEN":
        token      = backend_data.get("token", "N/A")
        user       = backend_data.get("user", {})
        dept       = user.get("dept", "") or ""
        service    = user.get("service", "") or ""
        scheduled  = backend_data.get("scheduled", False)
        sched_t    = backend_data.get("scheduledTime") or ""
        registered = backend_data.get("isRegistered", True)

        if sched_t and not re.match(r'^\d{1,2}:\d{2}$', sched_t.strip()):
            logger.warning(f"[Reply] Malformed scheduledTime {sched_t!r} — treating as walk-in")
            sched_t, scheduled = "", False

        if lang == "ar":
            service_ar = _SERVICE_DISPLAY_AR.get(service, service)
            dept_ar    = _DEPT_DISPLAY_AR.get(dept, dept)
            timing     = f"مجدول في الساعة {sched_t}" if scheduled and sched_t else "حضور مباشر"
            reg_note   = " يرجى إحضار هويتك للتسجيل." if not registered else ""
            reply      = (
                f"تم تأكيد موعدك لخدمة {service_ar} ({dept_ar}) — "
                f"التوكن {token}، {timing}.{reg_note} لا تنسَ تسجيل وصولك عند وصولك!"
            )
        else:
            timing   = f"scheduled at {sched_t}" if scheduled and sched_t else "walk-in"
            reg_note = " Please bring your ID to register." if not registered else ""
            reply    = (
                f"Your {service} appointment ({dept}) is confirmed — "
                f"token {token}, {timing}.{reg_note} Don't forget to Check In when you arrive!"
            )
        logger.info(f"[Reply] BOOK_TOKEN: {reply!r}")
        return reply

    if intent == "TOKEN_STATUS":
        if "error" in backend_data or backend_data.get("token") is None:
            return (
                "لم أجد توكناً لك. هل قمت بحجز موعد مسبقاً؟" if lang == "ar"
                else "I couldn't find a token for you. Have you booked an appointment yet?"
            )
        token      = backend_data.get("token", "N/A").upper()
        branch_obj = backend_data.get("branch", {})
        branch     = branch_obj.get("name", "unknown branch") if isinstance(branch_obj, dict) else "unknown branch"
        ahead      = backend_data.get("tokensAhead", 0)
        eta        = backend_data.get("estimatedTime", "N/A")
        if lang == "ar":
            return (
                f"🔹 التوكن: {token}\n"
                f"📍 الفرع: {branch}\n"
                f"👥 {ahead} شخص أمامك\n"
                f"⏰ الوقت المتوقع: {eta}"
            )
        return f"🔹 Token: {token}\n📍 Branch: {branch}\n👥 {ahead} people ahead\n⏰ Est. time: {eta}"

    if intent == "NEAREST_BRANCH":
        reply = _build_nearest_branch_reply(backend_data, lang)
        logger.info(f"[Reply] NEAREST_BRANCH: {reply[:120]!r}")
        return reply

    if intent == "CHECK_ACTIVE_TOKEN":
        exists     = backend_data.get("exists", False)
        all_tokens = backend_data.get("tokens", [])
        if not exists:
            return (
                "لم يُعثر على حساب بهذه الهوية. يرجى التحقق منها أو زيارة أحد الفروع." if lang == "ar"
                else "No account found with that National ID. Please double-check or visit a branch."
            )
        active = [t for t in all_tokens if t.get("isActive") is True]
        if not active:
            return (
                "ليس لديك أي توكن نشط حالياً. هل تريد حجز موعد جديد؟" if lang == "ar"
                else "You don't have any active tokens right now. Would you like to book a new appointment?"
            )
        if len(active) == 1:
            tok = active[0]
            if lang == "ar":
                service_ar = _SERVICE_DISPLAY_AR.get(tok.get("service", ""), tok.get("service", ""))
                dept_ar    = _DEPT_DISPLAY_AR.get(tok.get("department", ""), tok.get("department", ""))
                return (
                    f"لديك توكن نشط {tok.get('token', 'N/A').upper()} "
                    f"لخدمة {service_ar} في {dept_ar} بفرع {tok.get('name', 'الفرع')}."
                )
            return (
                f"You have an active token {tok.get('token', 'N/A').upper()} "
                f"for {tok.get('service', '')} at {tok.get('department', '')} in {tok.get('name', 'the branch')}."
            )
        if lang == "ar":
            parts = [
                f"{t.get('token','N/A').upper()} ({_SERVICE_DISPLAY_AR.get(t.get('service',''), t.get('service',''))} في {t.get('name','فرع')})"
                for t in active
            ]
            return f"لديك {len(active)} توكن نشط: " + "، ".join(parts) + "."
        parts = [
            f"{t.get('token','N/A').upper()} ({t.get('service','')} at {t.get('department','')} in {t.get('name','a branch')})"
            for t in active
        ]
        return f"You have {len(active)} active tokens: " + ", ".join(parts) + "."

    # All other intents — use Ollama
    prompt = _build_reply_prompt(intent, backend_data, lang)
    logger.info(f"[Ollama] Formatting reply for intent={intent}")
    try:
        reply     = await _ollama(prompt)
        reply     = re.split(r'\n[-─=]{3,}', reply)[0].strip()
        reply     = re.split(r'\n\n', reply)[0].strip()
        sentences = re.split(r'(?<=[.?!؟])\s+', reply)
        reply     = " ".join(s.strip() for s in sentences[:2] if s.strip())
        logger.info(f"[Ollama] Reply: {reply!r}")
        return reply
    except httpx.ConnectError:
        logger.error("[Ollama] Cannot connect")
        return (
            "استلمت طلبك لكن لم أستطع صياغة رد. يرجى المحاولة مجدداً." if lang == "ar"
            else "I received your request but couldn't format a response. Please try again."
        )
    except Exception as e:
        logger.error(f"[Ollama] format_reply failed: {e}")
        return (
            "تم استلام الطلب، لكن حدثت مشكلة في صياغة الرد. يرجى المحاولة مجدداً." if lang == "ar"
            else "Request received, but I had trouble formatting the response. Please try again."
        )