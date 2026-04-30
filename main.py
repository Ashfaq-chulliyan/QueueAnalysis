import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from models.payloads import (
    ChatRequest, ChatResponse,
    GetTokenRequest, RatingRequest, TokenStatusRequest,
    CheckActiveTokenRequest, CheckInRequest, ScheduledTimesRequest,
)
from utils.logger import logger
from utils.ollama import (
    extract_intent, extract_entity_value, format_reply,
    resolve_department, resolve_service, handle_small_talk,
    ask_entity_question, ask_retry_message, generate_confirmation,
    handle_help, sanitise_user_input, detect_intent_break,
    resolve_branch, ask_confirmation, DEPARTMENTS, handle_faq,
    detect_language,
)
from utils.backend import (
    call_backend, book_token, submit_rating,
    token_status, check_active_token, check_in, scheduled_times,
)

app = FastAPI(
    title="Banking Chatbot",
    description="AI-powered queue management chatbot",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static", html=True), name="static")

_sessions: dict = {}
_pending_rating: dict[str, bool] = {}

REQUIRED_ENTITIES = {
    "BOOK_TOKEN":         ["nationalID", "phone", "branch", "department", "service", "time"],
    "RATING":             ["token", "agentRating", "serviceRating"],
    "TOKEN_STATUS":       ["token"],
    "CHECK_IN":           ["token"],
    "CHECK_ACTIVE_TOKEN": ["nationalID"],
    "NEAREST_BRANCH":     ["location"],
    "SCHEDULED_TIMES":    ["token"],
}


# ---------------------------------------------------------------------------
# Bilingual static replies
# ---------------------------------------------------------------------------

def _blocked_reply(lang: str) -> str:
    if lang == "ar":
        return (
            "أنا هنا فقط للمساعدة في الخدمات البنكية كالحجز، حالة التوكن، ومعلومات الفروع. "
            "يرجى إرسال رسالة عادية وسأكون سعيداً بمساعدتك! 😊"
        )
    return (
        "I'm only able to help with banking services like booking, token status, "
        "and branch info. Please send a regular message and I'll be happy to assist! 😊"
    )


def _cancel_reply(lang: str) -> str:
    if lang == "ar":
        return "لا مشكلة! تم إلغاء الجلسة. أخبرني متى تحتاج مساعدة 😊"
    return "No problem! Session cancelled. Let me know whenever you need help 😊"


def _agent_reply(lang: str) -> str:
    if lang == "ar":
        return "انتهت جلستك. يتم تحويلك الآن إلى موظف. مع السلامة! 👋"
    return "Your chat session has ended. You are now being transferred to an agent. Goodbye! 👋"


def _unknown_reply(lang: str) -> str:
    if lang == "ar":
        return (
            "لم أفهم ذلك 😅 إليك ما يمكنني مساعدتك به:\n\n"
            "📅 حجز موعد\n"
            "🔍 التحقق من حالة التوكن\n"
            "✅ التحقق من التوكن النشط\n"
            "📍 إيجاد أقرب فرع\n"
            "⭐ تقييم الخدمة\n"
            "🤵 التواصل مع موظف"
        )
    return (
        "I didn't quite get that 😅 Here's what I can help you with:\n\n"
        "📅 Book an appointment\n"
        "🔍 Check token status\n"
        "✅ Check active token\n"
        "📍 Find nearest branch\n"
        "⭐ Rate experience\n"
        "🤵 Connect to agent"
    )


def _share_location_reply(lang: str) -> str:
    if lang == "ar":
        return "📍 يرجى مشاركة موقعك حتى أتمكن من إيجاد أقرب فرع لك."
    return "📍 Please share your location so I can find the nearest branch for you."


def _no_branch_reply(lang: str) -> str:
    if lang == "ar":
        return "لم أتمكن من إيجاد فروع قريبة منك. يرجى المحاولة مجدداً أو زيارة موقعنا الإلكتروني."
    return "I couldn't find any branches near you. Please try again or visit our website."


def _confirm_yes_no_reply(lang: str) -> str:
    if lang == "ar":
        return "يرجى الرد بـ نعم للتأكيد أو لا للإلغاء."
        return "Please reply with yes to confirm or no to cancel."


def _booking_cancelled_reply(lang: str) -> str:
    if lang == "ar":
        return "حسناً، تم إلغاء الحجز. أخبرني إذا أردت البدء من جديد أو تحتاج مساعدة! 😊"
    return "Okay, I've cancelled the booking. Let me know if you'd like to start over or need help! 😊"


def _backend_error_reply(lang: str) -> str:
    if lang == "ar":
        return "⚠️ حدث خطأ ما. يرجى المحاولة مجدداً بعد قليل."
    return "⚠️ Something went wrong on our end. Please try again in a moment."


def _format_error_reply(lang: str, confirmation: str) -> str:
    if lang == "ar":
        return f"{confirmation}\n\nتم استلام طلبك، لكن حدثت مشكلة في صياغة الرد. يرجى المحاولة مجدداً."
    return (
        f"{confirmation}\n\n"
        "Your request was received, but I had trouble formatting the response. "
        "Please try again."
    )


def _rating_pending_reply(lang: str) -> str:
    if lang == "ar":
        return "تم استلام طلب التقييم. ستتم مطالبتك بالتقييم في رسالتك التالية."
    return "Rating request received. You will be asked to rate on your next message."


def _faq_not_found_reply(lang: str) -> str:
    if lang == "ar":
        return "لم أتمكن من إيجاد إجابة لذلك."
    return "I couldn't find an answer to that."


def _faq_download_suffix(link: str, lang: str) -> str:
    if lang == "ar":
        return f"\n\n يمكنك تحميل النموذج من هنا: [تحميل]({link})"
    return f"\n\n  You can download the form here: [Download]({link})"


def _ollama_error_reply(lang: str) -> str:
    if lang == "ar":
        return "عذراً، حدث خطأ في معالجة طلبك. يرجى المحاولة مجدداً."
    return "Sorry, something went wrong processing your request. Please try again."


# ---------------------------------------------------------------------------
# Confirmation yes/no detection (bilingual)
# ---------------------------------------------------------------------------

_CONFIRM_YES = {
    "yes", "y", "confirm", "ok", "yeah", "yup", "yep",
    "sure", "correct", "proceed", "go ahead", "absolutely",
    "نعم", "اوك", "موافق", "تأكيد", "صح", "أكد", "تمام", "اه", "آه", "أيوه",
}

_CONFIRM_NO = {
    "no", "n", "cancel", "nevermind", "nope", "nah",
    "dont", "don't", "stop", "wrong",
    "لا", "إلغاء", "الغاء", "لأ", "لالا",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_session(user_id: str) -> dict:
    if user_id not in _sessions:
        _sessions[user_id] = {
            "intent":         None,
            "entities":       {},
            "pending_entity": None,
            "lang":           "en",
        }
    return _sessions[user_id]


def _reset_session(session: dict, new_intent: str) -> None:
    session["intent"]         = new_intent
    session["entities"]       = {}
    session["pending_entity"] = None
    # lang intentionally NOT reset — preserves user's language across intent switches


def _first_missing(intent: str, entities: dict) -> str | None:
    for field in REQUIRED_ENTITIES.get(intent, []):
        value = entities.get(field)
        if not value:
            return field
        if field == "service":
            dept    = entities.get("department", "")
            allowed = DEPARTMENTS.get(dept, [])
            if allowed and value not in allowed:
                logger.warning(f"[Flow] service={value!r} not valid for dept={dept!r} — clearing")
                entities["service"] = None
                return "service"
    return None


def _extract_location(loc):
    if not loc:
        logger.warning("[Location] No location provided")
        return None
    try:
        lat = loc.get("lat") if isinstance(loc, dict) else loc.lat
        lng = loc.get("lng") if isinstance(loc, dict) else loc.lng
        if lat is None or lng is None:
            logger.warning("[Location] Missing lat or lng")
            return None
        logger.info(f"[Location] Resolved: {lat}, {lng}")
        return {"lat": lat, "lng": lng}
    except Exception as e:
        logger.error(f"[Location] Failed: {e}")
        return None


def _merge_entities(session_entities: dict, new_entities: dict) -> dict:
    merged = dict(session_entities)
    for k, v in new_entities.items():
        if v is None:
            continue
        if isinstance(v, list):
            v = v[0] if len(v) == 1 else None
        if v is None:
            continue
        if k == "token" and isinstance(v, str):
            v = v.upper()
        if not merged.get(k):
            merged[k] = v
            logger.info(f"[Merge] Set {k}={v!r} from intent extraction")
    return merged


def _is_entity_only_signal(text: str) -> bool:
    import re
    if re.search(r'\b[12]\d{9}\b', text):
        return False
    if re.search(r'\b05\d{8}\b', text):
        return False
    if re.search(r'\b[A-Za-z]\d{1,4}\b', text):
        return False

    signal_phrases = [
        "i have token", "i have a token", "have a token", "already have token",
        "actually i have", "i already have", "just check", "just want to check",
        "check my token", "check token", "token status", "check status",
        "how many people", "how many are there", "people are there",
        "people waiting", "people ahead", "people before", "people in queue",
        "how many left", "how many waiting", "am i next", "my position",
        "my turn", "when is my turn", "when should i come", "when do i come",
        "when will i", "wait time", "how long",
        "give rating", "submit rating", "want to rate",
        "scheduled times", "time slots", "available times",
        "check active", "do i have token", "active token",
        "لدي توكن", "عندي توكن", "تحقق من توكن", "حالة التوكن",
        "كم شخص", "وقت الانتظار", "دوري", "متى دوري",
        "توكن نشط", "هل لدي توكن",
    ]
    return any(p in text.lower() for p in signal_phrases)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return FileResponse(
        "static/index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/get-token")
async def get_token(request: GetTokenRequest):
    return await book_token(request.dict(), request.nationalID)


@app.post("/submit-rating")
async def rating(request: RatingRequest):
    return await submit_rating(request.dict())


@app.post("/token-status")
async def token_status_endpoint(request: TokenStatusRequest):
    return await token_status(request.dict())


@app.post("/check-active-token")
async def active_token(request: CheckActiveTokenRequest):
    return await check_active_token(request.dict(), request.nationalID)


@app.post("/check-in")
async def checkin(request: CheckInRequest):
    return await check_in(request.dict())


@app.post("/scheduled-times")
async def scheduled(request: ScheduledTimesRequest):
    return await scheduled_times(request.dict())


# ---------------------------------------------------------------------------
# Main chat endpoint
# ---------------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    start   = time.time()
    user_id = request.user_id

    if not request.message:
        raise HTTPException(status_code=400, detail="Text message is required.")

    user_text = request.message.strip()
    logger.info(f"[/chat] user_id={user_id} | message: {user_text!r}")
    logger.info(f"[/chat] location received: {request.location}")

    # Detect language from this message — updates every turn so users can switch mid-session
    lang = detect_language(user_text)
    logger.info(f"[/chat] detected lang={lang!r}")

    # ------------------------------------------------------------------
    # Prompt injection defence
    # ------------------------------------------------------------------
    safe_text = sanitise_user_input(user_text)
    if safe_text is None:
        logger.warning(f"[/chat] Injection blocked for user_id={user_id}")
        return ChatResponse(
            reply=_blocked_reply(lang),
            intent="BLOCKED", entities={},
            pending_entity=None, raw_backend_response={},
        )
    user_text = safe_text

    # ------------------------------------------------------------------
    # Kiosk rating request
    # ------------------------------------------------------------------
    if user_text == "__RATING_REQUEST__":
        _pending_rating[user_id] = True
        logger.info(f"[Kiosk] Rating requested for {user_id}")
        return ChatResponse(
            reply=_rating_pending_reply(lang),
            intent="PENDING_RATING",
            entities={},
            pending_entity=None,
            raw_backend_response={},
        )

    if _pending_rating.pop(user_id, False):
        session = _get_session(user_id)
        session["lang"] = lang
        _reset_session(session, "RATING")
        question = await ask_entity_question("agentRating", "RATING", session["entities"], lang=lang)
        session["pending_entity"] = "agentRating"
        logger.info(f"[AutoRating] Pending rating triggered for {user_id}")
        return ChatResponse(
            reply=question,
            intent="RATING",
            entities=session["entities"],
            pending_entity="agentRating",
            raw_backend_response={},
        )

    session = _get_session(user_id)
    # Update language each turn
    session["lang"] = lang

    # ==================================================================
    # BRANCH A: mid-flow — collecting a pending entity
    # ==================================================================
    if session["pending_entity"] and session["intent"]:
        broken_intent = detect_intent_break(user_text)

        if broken_intent:
            logger.info(
                f"[Flow] Session break detected: abandoning {session['intent']!r} "
                f"→ switching to {broken_intent!r}"
            )
            _reset_session(session, broken_intent)

            if broken_intent == "CANCEL_SESSION":
                _sessions.pop(user_id, None)
                return ChatResponse(
                    reply=_cancel_reply(lang),
                    intent="CANCEL_SESSION", entities={},
                    pending_entity=None, raw_backend_response={},
                )
            if broken_intent == "SMALL_TALK":
                reply = await handle_small_talk(user_text, lang)
                return ChatResponse(
                    reply=reply, intent="SMALL_TALK", entities={},
                    pending_entity=None, raw_backend_response={},
                )
            if broken_intent == "HELP":
                reply = await handle_help(lang)
                return ChatResponse(
                    reply=reply, intent="HELP", entities={},
                    pending_entity=None, raw_backend_response={},
                )
            if broken_intent == "CONNECT_AGENT":
                _sessions.pop(user_id, None)
                return ChatResponse(
                    reply=_agent_reply(lang),
                    intent="CONNECT_AGENT", entities={},
                    pending_entity=None, raw_backend_response={},
                )

            if not _is_entity_only_signal(user_text):
                logger.info("[Flow] Break message may contain entities — re-extracting")
                try:
                    reextracted = await extract_intent(user_text)
                    session["entities"] = _merge_entities(
                        session["entities"],
                        reextracted.get("entities") or {},
                    )
                except Exception:
                    pass
            else:
                logger.info(f"[Flow] Signal-only break — skipping re-extraction for intent={broken_intent!r}")

            missing_field = _first_missing(broken_intent, session["entities"])
            if missing_field:
                question = await ask_entity_question(
                    missing_field, broken_intent, session["entities"], lang=lang
                )
                session["pending_entity"] = missing_field
                logger.info(f"[Flow] Asking for {missing_field!r}")
                return ChatResponse(
                    reply=question,
                    intent=broken_intent, entities=session["entities"],
                    pending_entity=missing_field, raw_backend_response={},
                )
            # fall through to backend call

        else:
            # Normal entity collection
            field = session["pending_entity"]

            if field == "department":
                resolved = await resolve_department(user_text)
                if resolved:
                    session["entities"]["department"] = resolved
                    session["pending_entity"] = None
                    logger.info(f"[Flow] Collected department={resolved!r}")
                else:
                    retry = await ask_retry_message(field, session["intent"], session["entities"], lang=lang)
                    return ChatResponse(
                        reply=retry,
                        intent=session["intent"], entities=session["entities"],
                        pending_entity=field, raw_backend_response={},
                    )

            elif field == "service":
                dept     = session["entities"].get("department", "")
                resolved = await resolve_service(user_text, dept)
                if resolved:
                    session["entities"]["service"] = resolved
                    session["pending_entity"] = None
                    logger.info(f"[Flow] Collected service={resolved!r}")
                else:
                    retry = await ask_retry_message(field, session["intent"], session["entities"], lang=lang)
                    return ChatResponse(
                        reply=retry,
                        intent=session["intent"], entities=session["entities"],
                        pending_entity=field, raw_backend_response={},
                    )

            elif field == "branch":
                if "_branches" in session and session["_branches"]:
                    chosen = await resolve_branch(user_text, session["_branches"])
                    if chosen:
                        session["entities"]["branchId"] = chosen.get("branchId")
                        session["entities"]["branch"]   = chosen.get("name")
                        session["pending_entity"]       = None
                        session.pop("_branches", None)
                        logger.info(f"[Flow] Collected branch: {chosen.get('name')!r} (id={chosen.get('branchId')})")
                    else:
                        question = await ask_entity_question(
                            "branch", session["intent"], session["entities"],
                            branches=session["_branches"], lang=lang,
                        )
                        return ChatResponse(
                            reply=question,
                            intent=session["intent"], entities=session["entities"],
                            pending_entity="branch", raw_backend_response={},
                        )
                else:
                    coords   = _extract_location(request.location)
                    branches = await call_backend(
                        intent="NEAREST_BRANCH",
                        entities=coords or {},
                        user_id=user_id,
                        location=request.location,
                    )
                    if not isinstance(branches, list):
                        branches = []
                    if not branches:
                        return ChatResponse(
                            reply=_no_branch_reply(lang),
                            intent=session["intent"], entities=session["entities"],
                            pending_entity="branch", raw_backend_response={},
                        )
                    session["_branches"] = branches
                    question = await ask_entity_question(
                        "branch", session["intent"], session["entities"],
                        branches=branches, lang=lang,
                    )
                    return ChatResponse(
                        reply=question,
                        intent=session["intent"], entities=session["entities"],
                        pending_entity="branch", raw_backend_response={},
                    )

            elif field == "confirmation":
                answer = user_text.strip().lower()
                if answer in _CONFIRM_YES:
                    session["confirmed"]      = True
                    session["pending_entity"] = None
                elif answer in _CONFIRM_NO:
                    _sessions.pop(user_id, None)
                    return ChatResponse(
                        reply=_booking_cancelled_reply(lang),
                        intent="CANCEL_SESSION", entities={},
                        pending_entity=None, raw_backend_response={},
                    )
                else:
                    return ChatResponse(
                        reply=_confirm_yes_no_reply(lang),
                        intent=session["intent"], entities=session["entities"],
                        pending_entity="confirmation", raw_backend_response={},
                    )

            else:
                question = await ask_entity_question(
                    field, session["intent"], session["entities"], lang=lang
                )
                value = await extract_entity_value(field, question, user_text)
                if value is not None:
                    session["entities"][field] = value
                    session["pending_entity"]  = None
                    logger.info(f"[Flow] Collected {field}={value!r}")
                else:
                    retry = await ask_retry_message(field, session["intent"], session["entities"], lang=lang)
                    return ChatResponse(
                        reply=retry,
                        intent=session["intent"], entities=session["entities"],
                        pending_entity=field, raw_backend_response={},
                    )

    # ==================================================================
    # BRANCH B: fresh message — extract intent + entities
    # ==================================================================
    else:
        try:
            ollama_result = await extract_intent(user_text)
            new_intent    = ollama_result.get("intent", "UNKNOWN")
            new_entities  = ollama_result.get("entities", {}) or {}
        except Exception as e:
            logger.error(f"[/chat] Ollama failed: {e}")
            return ChatResponse(
                reply=_ollama_error_reply(lang),
                intent="ERROR", entities={},
                pending_entity=None, raw_backend_response={},
            )

        if new_intent == "CANCEL_SESSION":
            _sessions.pop(user_id, None)
            return ChatResponse(
                reply=_cancel_reply(lang),
                intent="CANCEL_SESSION", entities={},
                pending_entity=None, raw_backend_response={},
            )

        if new_intent == "SMALL_TALK":
            reply = await handle_small_talk(user_text, lang)
            return ChatResponse(
                reply=reply, intent="SMALL_TALK", entities={},
                pending_entity=None, raw_backend_response={},
            )

        if new_intent == "HELP":
            reply = await handle_help(lang)
            return ChatResponse(
                reply=reply, intent="HELP", entities={},
                pending_entity=None, raw_backend_response={},
            )

        if new_intent == "CONNECT_AGENT":
            _sessions.pop(user_id, None)
            return ChatResponse(
                reply=_agent_reply(lang),
                intent="CONNECT_AGENT", entities={},
                pending_entity=None, raw_backend_response={},
            )

        # ------------------------------------------------------------------
        # FAQ intent
        # ------------------------------------------------------------------
        if new_intent == "FAQ":
            faq   = await handle_faq(user_text, lang)
            reply = faq.get("text", _faq_not_found_reply(lang))
            if link := faq.get("file"):
                reply += _faq_download_suffix(link, lang)

            if session.get("intent"):
                _sessions.pop(user_id, None)

            return ChatResponse(
                reply=reply,
                intent="FAQ",
                entities={},
                pending_entity=None,
                raw_backend_response={"file": faq.get("file")},
            )

        # ------------------------------------------------------------------
        # UNKNOWN intent
        # ------------------------------------------------------------------
        if new_intent in ("UNKNOWN", None):
            return ChatResponse(
                reply=_unknown_reply(lang),
                intent="UNKNOWN", entities={},
                pending_entity=None, raw_backend_response={},
            )

        if new_intent != session["intent"]:
            _reset_session(session, new_intent)
            logger.info(f"[Flow] New intent={new_intent!r} — session reset")

        session["entities"] = _merge_entities(session["entities"], new_entities)

    # ==================================================================
    # Nearest branch — needs location
    # ==================================================================
    if session["intent"] == "NEAREST_BRANCH":
        coords = _extract_location(request.location)
        if not coords:
            return ChatResponse(
                reply=_share_location_reply(lang),
                intent=session["intent"], entities=session["entities"],
                pending_entity=None, raw_backend_response={},
            )
        session["entities"]["location"] = coords
        session["entities"].update(coords)

    # ==================================================================
    # Ask for next missing entity
    # ==================================================================
    missing_field = _first_missing(session["intent"], session["entities"])
    if missing_field:
        if missing_field == "branch" and session["intent"] == "BOOK_TOKEN":
            coords   = _extract_location(request.location)
            branches = await call_backend(
                intent="NEAREST_BRANCH",
                entities=coords or {},
                user_id=user_id,
                location=request.location,
            )
            if not isinstance(branches, list):
                branches = []
            if branches:
                session["_branches"] = branches
                question = await ask_entity_question(
                    "branch", session["intent"], session["entities"],
                    branches=branches, lang=lang,
                )
                session["pending_entity"] = "branch"
                logger.info(f"[Flow] Asking for branch with picker ({len(branches)} branches)")
                return ChatResponse(
                    reply=question,
                    intent=session["intent"], entities=session["entities"],
                    pending_entity="branch", raw_backend_response={},
                )

        question = await ask_entity_question(
            missing_field, session["intent"], session["entities"], lang=lang
        )
        session["pending_entity"] = missing_field
        logger.info(f"[Flow] Asking for {missing_field!r}")
        return ChatResponse(
            reply=question,
            intent=session["intent"], entities=session["entities"],
            pending_entity=missing_field, raw_backend_response={},
        )

    # ==================================================================
    # Confirmation step (BOOK_TOKEN only)
    # ==================================================================
    if session["intent"] == "BOOK_TOKEN" and not session.get("confirmed", False):
        confirm_msg = await ask_confirmation(session["entities"], lang)
        session["pending_entity"] = "confirmation"
        logger.info("[Flow] Asking for confirmation")
        return ChatResponse(
            reply=confirm_msg,
            intent=session["intent"], entities=session["entities"],
            pending_entity="confirmation", raw_backend_response={},
        )

    # ==================================================================
    # Call backend
    # ==================================================================
    logger.info(f"[/chat] All entities collected — calling backend for intent={session['intent']!r}")

    try:
        backend_response = await call_backend(
            intent=session["intent"],
            entities=session["entities"],
            user_id=user_id,
            location=request.location,
        )
    except Exception as e:
        logger.error(f"[/chat] Backend failed: {e}")
        backend_response = {"error": str(e)}

    if "error" in backend_response:
        reply = _backend_error_reply(lang)
        logger.info(f"[/chat] Backend error: {backend_response['error']}")
    else:
        confirmation = await generate_confirmation(session["intent"], session["entities"], lang)
        logger.info(f"[/chat] Confirmation: {confirmation}")
        try:
            reply = await format_reply(user_text, session["intent"], backend_response, lang)
        except Exception as e:
            logger.error(f"[/chat] format_reply failed: {e}")
            reply = _format_error_reply(lang, confirmation)

    _sessions.pop(user_id, None)
    logger.info(f"[/chat] Cycle done in {round(time.time() - start, 2)}s | reply: {reply}")

    return ChatResponse(
        reply=reply,
        intent=session["intent"],
        entities=session["entities"],
        pending_entity=None,
        raw_backend_response=backend_response,
    )