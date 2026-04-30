import httpx
from utils.logger import logger

NODE_BASE_URL = "http://10.2.57.47:3000"
MOCK_MODE = True


# Mock response
def _mock_response(path: str, payload: dict):

    
    if path == "/get-token":
        dept       = payload.get("department", "")
        service    = payload.get("service", "")
        has_time   = bool(payload.get("scheduledTime"))

        #customer care/ teller
        prefix     = "C" if "care" in dept.lower() else "T"
        token      = f"{prefix}001"
        return {
            "token": token,
            "user": {
                "nationalID": payload.get("nationalID", ""),
                "phone":      payload.get("phone", ""),
                "name":       "Ahmed",           
                "gender":     "Male",
                "service":    service,
                "dept":       dept,
            },
            "scheduled":     has_time,
            "scheduledTime": payload.get("scheduledTime") or None,
            "isRegistered":  True,
            "potential":     False,
        }

    elif path == "/submit-rating":
        return {
            "success": True
        }

    elif path == "/token-status":
        return {
            "token":            payload.get("token", "C001"),
            "tokensAhead":      8,
            "agents":           3,
            "expectedWaitTime": 8,
            "estimatedTime":    "10:45 AM",
            "branch": {
                "id":   1,
                "name": "Al Hamra Branch",
                "location": {"lat": 21.5, "lng": 39.1}
            },
            "skillGroup":    payload.get("skillGroup", "CustomerCare"),
            "scheduled":     False,
            "scheduledTime": None,
        }

    elif path == "/check-active-token":
        return {
            "exists": True,
            "tokens": [
                {
                    "branchId":     1,
                    "name":         "Al Hamra Branch",
                    "token":        "C001",
                    "user":         {"name": "Ahmed", "phone": "0512345678"},
                    "nationalID":  "10234567890",
                    "scheduled":    False,
                    "scheduledTime": None,
                    "checked_in":   True,
                    "status":       "waiting",
                    "service":      "Loans",
                    "department":   "CustomerCare",
                    "agentRating":  None,
                    "serviceRating": None,
                    "createdAt":    "2026-04-01T01:00:00Z",
                    "isActive":     True,
                    "needsRating":  False,
                }
            ]
        }

    
    elif path == "/check-in":
        return {
            "success": True
        }

    elif path == "/scheduled-times":
        return {
            "scheduledTimes": ["09:00", "09:30", "10:00", "10:30", "11:00", "14:00", "14:30"]
        }

    elif path == "/nearest-branch":
        return [
            {
                "branchId":        1,
                "name":            "Al Hamra Branch",
                "distance":        "1.2 km",
                "travelTime":      5,
                "agentsLoggedIn":  {"CustomerCare": 2, "Teller": 3},
                "expectedWaitTime": {"CustomerCare": 8, "Teller": 5},
                "mapsLink": "https://maps.google.com/?q=21.5433,39.1728"
            },

            {
                "branchId":        2,
                "name":            "Al Nahda Branch",
                "distance":        "2.5 km",
                "travelTime":      12,
                "agentsLoggedIn":  {"CustomerCare": 1, "Teller": 2},
                "expectedWaitTime": {"CustomerCare": 15, "Teller": 10},
                "mapsLink": "https://maps.google.com/?q=21.6100,39.2100"
            }
        ]


    else:
        return {"error": f"Unknown path: {path}"}

#path to 
async def _post(path: str, payload: dict):
    if MOCK_MODE:
#log
        logger.info(f"[Backend] MOCK {path} | {payload}")
        return _mock_response(path, payload)

#real backend call
    url = f"{NODE_BASE_URL}{path}"
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        return response.json()




# 1. POST /get-token
async def book_token(entities: dict, user_id: str):
    has_time = bool(entities.get("time"))
    return await _post("/get-token", {
        "branchId":      entities.get("branchId", 1),
        "nationalID":    entities.get("nationalID") or user_id,
        "phone":         entities.get("phone", ""),
        "department":    entities.get("department", ""),
        "service":       entities.get("service", ""),
        "scheduleType":  "scheduled" if has_time else "walkin",
        "scheduledTime": entities.get("time") if has_time else None,
        "source":        "chatbot"
    })


# 2. POST /submit-rating
async def submit_rating(entities: dict):
    return await _post("/submit-rating", {
        "token":         entities.get("token"),
        "agentRating":   entities.get("agentRating"),
        "serviceRating": entities.get("serviceRating")
    })


# 3. POST /token-status
async def token_status(entities: dict):
    return await _post("/token-status", {
        "branchId": entities.get("branchId", 1),
        "token":    entities.get("token")
    })


# 4. POST /check-active-token
async def check_active_token(entities: dict, user_id: str):
    return await _post("/check-active-token", {
        "nationalID": entities.get("nationalID")
    })


# 5. POST /check-in
async def check_in(entities: dict):
    return await _post("/check-in", {
        "token": entities.get("token")
    })


# 6. POST /scheduled-times
async def scheduled_times(entities: dict):
    return await _post("/scheduled-times", {
        "branchId":   entities.get("branchId", 1),
        "skillGroup": entities.get("skillGroup") or entities.get("department", "Teller")
    })



# Router 
#this function intent to route the backend call based on the intent and entities extracted from the user message
async def call_backend(intent: str, entities: dict, user_id: str, location=None):
    if intent == "BOOK_TOKEN":
        return await book_token(entities, user_id)
    elif intent == "RATING":
        return await submit_rating(entities)
    elif intent == "TOKEN_STATUS":
        return await token_status(entities)
    elif intent == "CHECK_ACTIVE_TOKEN":
        return await check_active_token(entities, user_id)
    elif intent == "CHECK_IN":
        return await check_in(entities)
    elif intent == "SCHEDULED_TIMES":
        return await scheduled_times(entities)
    elif intent == "NEAREST_BRANCH":
    # If location is provided, use it; otherwise send empty payload (mock returns default list)
        payload = {}
        if location:
            payload = {"lat": location.lat, "lng": location.lng}
        return await _post("/nearest-branch", payload)
        return {"error": "Location required"}
    else:
        return {"error": f"Intent not mapped: {intent}"}