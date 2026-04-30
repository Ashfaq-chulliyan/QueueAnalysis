"""

this is data model 
"""


from pydantic import BaseModel
from typing import Optional, List, Union, Dict, Any


class Location(BaseModel):
    lat: float
    lng: float


class HistoryMessage(BaseModel):
    role: str   
    content: str


class ChatRequest(BaseModel):
    user_id: str
    message: Optional[str] = None
    voice: Optional[str] = None
    location: Optional[Location] = None
    history: List[HistoryMessage] = []
    context: Optional[dict] = {}   


class ChatResponse(BaseModel):
    reply: str
    intent: str
    entities: dict
    pending_entity: Optional[str] = None   
    raw_backend_response: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None


class GetTokenRequest(BaseModel):
    branchId: int = 1
    nationalID: str
    phone: str = ""
    department: str = ""
    service: str = ""
    scheduleType: str = "walkin"
    scheduledTime: Optional[str] = None
    source: str = "mobile"


class RatingRequest(BaseModel):
    token: str
    agentRating: int
    serviceRating: int


class TokenStatusRequest(BaseModel):
    branchId: int = 1
    token: str


class CheckActiveTokenRequest(BaseModel):
    nationalID: str


class CheckInRequest(BaseModel):
    token: str


class ScheduledTimesRequest(BaseModel):
    branchId: int = 1
    skillGroup: str = "Teller"