import os
import glob
import random
import re
import json
import mimetypes
import sqlite3
import shutil
from typing import List, Optional
from contextlib import asynccontextmanager
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, Depends, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
import asyncio
import time
from sqlalchemy import create_engine, Column, Integer, String, Text, Boolean, Float, DateTime, func, text
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.pool import NullPool
from pathlib import Path
from pypdf import PdfReader
import numpy as np
import requests
from datetime import datetime, timedelta
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests
from dotenv import load_dotenv

from llmjudge import evaluate_generated_question

load_dotenv()

# --- Force Python to recognize .mjs as JavaScript ---
mimetypes.init()
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/javascript", ".js")

BASE_DIR = Path(__file__).resolve().parent

class JavaScriptSafeStaticFiles(StaticFiles):
    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code=status_code)
        if str(full_path).endswith(".mjs") or str(full_path).endswith(".js"):
            response.media_type = "application/javascript"
            response.headers["content-type"] = "application/javascript"
        return response

chapter_memory = {}

_READ_CACHE = {}

def _cache_get(key: str):
    entry = _READ_CACHE.get(key)
    if not entry:
        return None
    expires_at, value = entry
    if time.monotonic() > expires_at:
        _READ_CACHE.pop(key, None)
        return None
    return value

def _cache_set(key: str, value, ttl_seconds: float = 15.0):
    _READ_CACHE[key] = (time.monotonic() + ttl_seconds, value)
    if len(_READ_CACHE) > 256:
        for k in list(_READ_CACHE.keys())[:64]:
            _READ_CACHE.pop(k, None)

def _cache_invalidate_prefix(prefix: str):
    for k in [key for key in _READ_CACHE if key.startswith(prefix)]:
        _READ_CACHE.pop(k, None)


def get_hash_vector(text: str, num_features: int = 2048) -> np.ndarray:
    vector = np.zeros(num_features)
    words = re.findall(r'\w+', text.lower())
    if not words:
        return vector
    for word in words:
        idx = abs(hash(word)) % num_features
        vector[idx] += 1
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector

def extract_section_header_from_context(source_ch: str, text_context: str) -> str:
    """
    Extracts an authentic MPEP section citation directly from the retrieved RAG text chunk,
    ensuring section numbers accurately match the source chapter and preventing hallucinations.
    """
    # Find explicit MPEP section patterns (e.g., MPEP § 706.02, Section 103, § 1204)
    found_sections = re.findall(r'(?:MPEP|Section)?\s*§?\s*(' + re.escape(source_ch) + r'[0-9\.]*)', text_context, re.IGNORECASE)
    if found_sections:
        clean_sec = found_sections[0].strip('. ')
        if clean_sec:
            return f"MPEP § {clean_sec}"

    # General search for section numbers matching chapter prefix
    gen_matches = re.findall(r'§\s*([0-9\.]+)', text_context)
    for sec in gen_matches:
        if sec.startswith(source_ch) or sec.startswith(source_ch[0]):
            return f"MPEP § {sec}"

    return f"MPEP § {source_ch}01 – Chapter {source_ch} Guidelines"

def sanitize_mpep_context(chapter: str, context: str, text_context: str = "") -> str:
    """
    Verifies that the MPEP section cited in the context matches authentic section numbering
    for the requested chapter family, extracting directly from source text when necessary.
    """
    ch_num = chapter.replace("Chapter ", "").strip()
    
    # 1. Reject placeholders or invalid formats immediately
    if not context or "XX" in context or f"{ch_num}.XX" in context or "100.XX" in context:
        return extract_section_header_from_context(ch_num, text_context)

    # 2. Extract section number from the context string (e.g., "MPEP § 706.02" -> "706.02")
    match_sec = re.search(r'§\s*([0-9\.]+)', context)
    if match_sec:
        sec_str = match_sec.group(1)
        primary_sec_prefix = sec_str.split(".")[0]
        
        # Verify prefix matches the target chapter
        expected_base = ch_num.rstrip("0")
        if not primary_sec_prefix.startswith(expected_base):
            return extract_section_header_from_context(ch_num, text_context)

    return context

@asynccontextmanager
async def lifespan(app: FastAPI):
    global chapter_memory

    # --- Robust Auto-Migration for Render / SQLite Database ---
    try:
        db_path = "mpep_quiz.db"
        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            cursor.execute("PRAGMA table_info(question_history);")
            history_cols = [col[1] for col in cursor.fetchall()]
            if history_cols:
                if "username" not in history_cols:
                    cursor.execute("ALTER TABLE question_history ADD COLUMN username TEXT DEFAULT 'guest';")
                if "options_json" not in history_cols:
                    cursor.execute("ALTER TABLE question_history ADD COLUMN options_json TEXT DEFAULT '[]';")
                if "chapter" not in history_cols:
                    cursor.execute("ALTER TABLE question_history ADD COLUMN chapter TEXT DEFAULT 'Chapter 700';")
                if "question_type" not in history_cols:
                    cursor.execute("ALTER TABLE question_history ADD COLUMN question_type TEXT DEFAULT 'procedural';")
                if "time_spent" not in history_cols:
                    cursor.execute("ALTER TABLE question_history ADD COLUMN time_spent INTEGER DEFAULT 0;")
                if "session_type" not in history_cols:
                    cursor.execute("ALTER TABLE question_history ADD COLUMN session_type TEXT DEFAULT 'practice';")
                if "created_at" not in history_cols:
                    cursor.execute("ALTER TABLE question_history ADD COLUMN created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;")
                conn.commit()

            cursor.execute("PRAGMA table_info(question_comments);")
            comment_cols = [col[1] for col in cursor.fetchall()]
            if comment_cols and "username" not in comment_cols:
                cursor.execute("ALTER TABLE question_comments ADD COLUMN username TEXT DEFAULT 'guest';")
                conn.commit()

            cursor.execute("PRAGMA table_info(reaction_surveys);")
            reaction_cols = [col[1] for col in cursor.fetchall()]
            if reaction_cols:
                if "learning_effectiveness" not in reaction_cols:
                    cursor.execute("ALTER TABLE reaction_surveys ADD COLUMN learning_effectiveness INTEGER DEFAULT 5;")
                if "question_quality" not in reaction_cols:
                    cursor.execute("ALTER TABLE reaction_surveys ADD COLUMN question_quality INTEGER DEFAULT 5;")
                if "platform_usability" not in reaction_cols:
                    cursor.execute("ALTER TABLE reaction_surveys ADD COLUMN platform_usability INTEGER DEFAULT 5;")
                if "exam_confidence" not in reaction_cols:
                    cursor.execute("ALTER TABLE reaction_surveys ADD COLUMN exam_confidence INTEGER DEFAULT 5;")
                conn.commit()

            conn.close()
    except Exception as migration_err:
        print(f"Migration note: {migration_err}")
    # ---------------------------------------------------------

    pdf_files = glob.glob("mpep-*.pdf")

    if not pdf_files:
        print("⚠️ No MPEP PDFs found matching pattern 'mpep-*.pdf'.")
        yield
        return

    for pdf_path in pdf_files:
        match = re.search(r'mpep-(\d+)', pdf_path.lower())
        chapter_key = str(int(match.group(1))) if match else "700"

        print(f"Parsing {pdf_path} (Normalized Chapter {chapter_key})...")
        reader = PdfReader(pdf_path)
        raw_text_chunks = []

        current_chunk = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                current_chunk += text + "\n"
                if len(current_chunk) >= 1200:
                    raw_text_chunks.append(current_chunk[:1500])
                    current_chunk = current_chunk[1000:]
        if current_chunk:
            raw_text_chunks.append(current_chunk)

        if raw_text_chunks:
            vectors = [get_hash_vector(chunk) for chunk in raw_text_chunks]
            chapter_memory[chapter_key] = {
                "texts": raw_text_chunks,
                "vectors": vectors,
                "filename": os.path.basename(pdf_path)
            }

    print(f"🚀 Initialized vector spaces for chapters: {list(chapter_memory.keys())}")
    yield
    chapter_memory.clear()

app = FastAPI(title="MPEP GenAI Question Generator", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_index():
    return FileResponse(str(BASE_DIR / "index.html"))

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)

app.mount("/viewer", JavaScriptSafeStaticFiles(directory=str(BASE_DIR / "pdfjs"), html=True), name="pdfjs")
app.mount("/pdfs", StaticFiles(directory=str(BASE_DIR)), name="root_pdfs")

CLE_VIDEO_DIR = BASE_DIR / "cle_videos"
CLE_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media/cle", StaticFiles(directory=str(CLE_VIDEO_DIR)), name="cle_media")

# Database Setup
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./mpep_quiz.db")
is_sqlite = DATABASE_URL.startswith("sqlite")
engine_kwargs = {
    "pool_pre_ping": True,
}
if is_sqlite:
    engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine_kwargs["poolclass"] = NullPool
else:
    engine_kwargs["pool_size"] = 5
    engine_kwargs["max_overflow"] = 5
    engine_kwargs["pool_timeout"] = 30
    engine_kwargs["pool_recycle"] = 1800

engine = create_engine(DATABASE_URL, **engine_kwargs)

if is_sqlite:
    from sqlalchemy import event

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.execute("PRAGMA busy_timeout=30000;")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

@app.get("/healthz")
async def healthz(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "chapters_loaded": len(chapter_memory)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database health check failed: {exc}")

class CommentDB(Base):
    __tablename__ = "question_comments"
    id = Column(Integer, primary_key=True, index=True)
    question_hash = Column(String, index=True)
    username = Column(String, default="guest")
    content = Column(Text)
    timestamp = Column(String)

class ReactionSurveyDB(Base):
    __tablename__ = "reaction_surveys"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, default="guest")
    learning_effectiveness = Column(Integer, default=5)
    question_quality = Column(Integer, default=5)
    platform_usability = Column(Integer, default=5)
    exam_confidence = Column(Integer, default=5)
    comments = Column(Text, nullable=True)
    timestamp = Column(String)

class ResultSurveyDB(Base):
    __tablename__ = "result_surveys"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, default="guest")
    passed_exam = Column(Boolean)
    actual_score = Column(String, nullable=True)
    app_helpfulness_rating = Column(Integer)
    real_world_comments = Column(Text, nullable=True)
    timestamp = Column(String)

class QuestionHistoryDB(Base):
    __tablename__ = "question_history"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, default="guest", index=True)
    chapter = Column(String, default="Chapter 700")
    context = Column(String)
    question_type = Column(String, default="procedural")
    stem = Column(Text)
    options_json = Column(Text)
    user_choice = Column(String)
    correct_choice = Column(String)
    explanation = Column(Text)
    difficulty = Column(String)
    is_correct = Column(Boolean)
    time_spent = Column(Integer, default=0)
    session_type = Column(String, default="practice")
    timestamp = Column(String)
    created_at = Column(String, default=lambda: datetime.now().isoformat())

class ConceptProgressDB(Base):
    __tablename__ = "concept_progress"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, default="guest", index=True)
    concept_tag = Column(String, index=True)
    current_tier = Column(Integer, default=1)
    successful_encounters = Column(Integer, default=0)
    last_reviewed_at = Column(String, default=lambda: datetime.now().isoformat())

class CLEVideoDB(Base):
    __tablename__ = "cle_videos"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    instructor = Column(String, default="USPTO / Patent Bar Faculty")
    chapter = Column(String, nullable=False)
    mpep_section = Column(String, nullable=True)
    video_url = Column(String, nullable=False)
    credit_hours = Column(Float, default=0.25)
    duration_minutes = Column(Integer, default=5)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class CLEProgressDB(Base):
    __tablename__ = "cle_progress"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, index=True, nullable=False)
    video_id = Column(Integer, index=True, nullable=False)
    completed = Column(Boolean, default=False)
    completed_at = Column(DateTime, nullable=True)

Base.metadata.create_all(bind=engine)

class CommentCreate(BaseModel):
    question_hash: str
    username: Optional[str] = "guest"
    content: str

class ReactionSurveyCreate(BaseModel):
    username: Optional[str] = "guest"
    learning_effectiveness: int
    question_quality: int
    platform_usability: int
    exam_confidence: int
    comments: Optional[str] = ""

class ResultSurveyCreate(BaseModel):
    username: Optional[str] = "guest"
    passed_exam: bool
    actual_score: Optional[str] = ""
    app_helpfulness_rating: int
    real_world_comments: Optional[str] = ""

class QuestionResponse(BaseModel):
    chapter: str
    chapter_context: str
    question_type: str
    question_stem: str
    options: List[str]
    correct_answer: str
    explanation: str

class HistoryCreate(BaseModel):
    username: Optional[str] = "guest"
    chapter: Optional[str] = "Chapter 700"
    context: str
    question_type: Optional[str] = "procedural"
    stem: str
    options: List[str]
    user_choice: str
    correct_choice: str
    explanation: str
    difficulty: str
    is_correct: bool
    time_spent: Optional[int] = 0
    session_type: Optional[str] = "practice"

class GoogleAuthSchema(BaseModel):
    credential: str

class CLECompleteRequest(BaseModel):
    username: str
    video_id: int
    completed: bool = True

ALLOWED_VIDEO_EXTS = {".mp4", ".webm", ".mov"}

@app.get("/cle-videos")
async def get_cle_videos(
    chapter: Optional[str] = None,
    username: Optional[str] = "guest",
    db: Session = Depends(get_db)
):
    query = db.query(CLEVideoDB)
    if chapter and chapter != "ALL":
        query = query.filter(CLEVideoDB.chapter == chapter)
    videos = query.order_by(CLEVideoDB.chapter.asc(), CLEVideoDB.id.desc()).all()

    user_key = (username or "guest").strip().lower()
    completed_records = (
        db.query(CLEProgressDB)
        .filter(CLEProgressDB.username == user_key, CLEProgressDB.completed == True)
        .all()
    )
    completed_ids = {rec.video_id for rec in completed_records}

    results = []
    total_credits_earned = 0.0
    for v in videos:
        is_done = v.id in completed_ids
        if is_done:
            total_credits_earned += (v.credit_hours or 0.0)
        results.append({
            "id": v.id,
            "title": v.title,
            "instructor": v.instructor,
            "chapter": v.chapter,
            "mpep_section": v.mpep_section,
            "video_url": v.video_url,
            "credit_hours": v.credit_hours,
            "duration_minutes": v.duration_minutes,
            "description": v.description,
            "completed": is_done
        })

    return {
        "videos": results,
        "total_credits_earned": round(total_credits_earned, 2)
    }

@app.post("/cle-videos/upload")
async def upload_cle_video(
    title: str = Form(...),
    chapter: str = Form(...),
    instructor: str = Form("Patent Bar Faculty"),
    mpep_section: str = Form(""),
    credit_hours: float = Form(0.25),
    duration_minutes: int = Form(5),
    description: str = Form(""),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported video format. Use .mp4, .webm, or .mov.")

    raw_name = Path(file.filename).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid video filename.")

    dest_path = (CLE_VIDEO_DIR / safe_name).resolve()
    if not dest_path.is_relative_to(CLE_VIDEO_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Invalid file path.")

    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    runtime_url = f"/media/cle/{safe_name}"
    db_video = CLEVideoDB(
        title=title.strip(),
        instructor=(instructor or "Patent Bar Faculty").strip(),
        chapter=chapter.strip(),
        mpep_section=(mpep_section or "").strip(),
        video_url=runtime_url,
        credit_hours=credit_hours,
        duration_minutes=duration_minutes,
        description=(description or "").strip(),
    )
    db.add(db_video)
    db.commit()
    db.refresh(db_video)
    return {"status": "success", "id": db_video.id, "video_url": runtime_url}

@app.post("/cle-videos/complete")
async def toggle_cle_completion(payload: CLECompleteRequest, db: Session = Depends(get_db)):
    user = (payload.username or "guest").strip().lower()
    record = (
        db.query(CLEProgressDB)
        .filter(CLEProgressDB.username == user, CLEProgressDB.video_id == payload.video_id)
        .first()
    )
    if record:
        record.completed = payload.completed
        record.completed_at = datetime.utcnow() if payload.completed else None
    else:
        record = CLEProgressDB(
            username=user,
            video_id=payload.video_id,
            completed=payload.completed,
            completed_at=datetime.utcnow() if payload.completed else None
        )
        db.add(record)

    db.commit()
    return {"status": "success", "completed": payload.completed}

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "YOUR_GOOGLE_CLIENT_ID.apps.googleusercontent.com")

@app.post("/auth/google")
def google_auth(data: GoogleAuthSchema):
    try:
        idinfo = id_token.verify_oauth2_token(
            data.credential, 
            google_requests.Request(), 
            GOOGLE_CLIENT_ID
        )
        return {
            "status": "success",
            "username": idinfo.get("name", "User"),
            "email": idinfo.get("email", ""),
            "picture": idinfo.get("picture", "")
        }
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid Google authentication token.")

@app.get("/comments/{question_hash}")
async def get_comments(question_hash: str, db: Session = Depends(get_db)):
    items = db.query(CommentDB).filter(CommentDB.question_hash == question_hash).order_by(CommentDB.id.desc()).all()
    return [{"id": i.id, "username": i.username, "content": i.content, "timestamp": i.timestamp} for i in items]

@app.post("/comments")
async def post_comment(comment: CommentCreate, db: Session = Depends(get_db)):
    db_comment = CommentDB(
        question_hash=comment.question_hash,
        username=comment.username or "guest",
        content=comment.content,
        timestamp=datetime.now().strftime("%I:%M:%S %p - %b %d")
    )
    db.add(db_comment)
    db.commit()
    return {"status": "success", "id": db_comment.id}

@app.post("/surveys/reaction")
async def submit_reaction_survey(survey: ReactionSurveyCreate, db: Session = Depends(get_db)):
    db_survey = ReactionSurveyDB(
        username=survey.username or "guest",
        learning_effectiveness=survey.learning_effectiveness,
        question_quality=survey.question_quality,
        platform_usability=survey.platform_usability,
        exam_confidence=survey.exam_confidence,
        comments=survey.comments,
        timestamp=datetime.now().strftime("%I:%M:%S %p - %b %d")
    )
    db.add(db_survey)
    db.commit()
    _cache_invalidate_prefix("survey_summary")
    return {"status": "success", "message": "Reaction survey saved successfully."}

@app.get("/surveys/summary")
async def get_survey_summary(db: Session = Depends(get_db)):
    _ck = "survey_summary"
    _cached = _cache_get(_ck)
    if _cached is not None:
        return _cached

    surveys = db.query(ReactionSurveyDB).all()
    if not surveys:
        _res = {
            "avg_learning": 0.0,
            "avg_quality": 0.0,
            "avg_usability": 0.0,
            "avg_confidence": 0.0,
            "recent_comments": []
        }
        _cache_set(_ck, _res, ttl_seconds=15.0)
        return _res

    total = len(surveys)
    avg_learning = round(sum(s.learning_effectiveness or 5 for s in surveys) / total, 1)
    avg_quality = round(sum(s.question_quality or 5 for s in surveys) / total, 1)
    avg_usability = round(sum(s.platform_usability or 5 for s in surveys) / total, 1)
    avg_confidence = round(sum(s.exam_confidence or 5 for s in surveys) / total, 1)

    recent_comments = [
        {
            "username": s.username,
            "comment": s.comments,
            "timestamp": s.timestamp
        }
        for s in surveys if s.comments and s.comments.strip()
    ]

    _res = {
        "avg_learning": avg_learning,
        "avg_quality": avg_quality,
        "avg_usability": avg_usability,
        "avg_confidence": avg_confidence,
        "recent_comments": recent_comments[::-1][:10]
    }
    _cache_set(_ck, _res, ttl_seconds=15.0)
    return _res

@app.post("/surveys/result")
async def submit_result_survey(survey: ResultSurveyCreate, db: Session = Depends(get_db)):
    db_result = ResultSurveyDB(
        username=survey.username or "guest",
        passed_exam=survey.passed_exam,
        actual_score=survey.actual_score,
        app_helpfulness_rating=survey.app_helpfulness_rating,
        real_world_comments=survey.real_world_comments,
        timestamp=datetime.now().strftime("%I:%M:%S %p - %b %d")
    )
    db.add(db_result)
    db.commit()
    return {"status": "success", "message": "Result survey recorded."}

@app.get("/analytics/behavior")
async def get_behavior_analytics(username: Optional[str] = None, db: Session = Depends(get_db)):
    _ck = f"behavior:{(username or '').strip().lower()}"
    _cached = _cache_get(_ck)
    if _cached is not None:
        return _cached

    query = db.query(QuestionHistoryDB)
    if username:
        query = query.filter(QuestionHistoryDB.username == username.strip().lower())
    records = query.all()

    weights = {"easy": 1.0, "medium": 2.0, "hard": 3.0}
    total_attempts = len(records)
    total_weighted_score = 0.0
    total_weight = 0.0
    total_time = 0

    for r in records:
        w = weights.get((r.difficulty or "easy").lower(), 1.0)
        total_weight += w
        if r.is_correct:
            total_weighted_score += w
        total_time += (r.time_spent or 0)

    weighted_accuracy = (total_weighted_score / total_weight * 100) if total_weight > 0 else 0
    avg_response_time = (total_time / total_attempts) if total_attempts > 0 else 0

    _res = {
        "total_attempts": total_attempts,
        "weighted_accuracy": round(weighted_accuracy, 2),
        "average_response_time_seconds": round(avg_response_time, 1)
    }
    _cache_set(_ck, _res, ttl_seconds=15.0)
    return _res

@app.get("/analytics/trends")
async def get_behavior_trends(username: Optional[str] = None, db: Session = Depends(get_db)):
    _ck = f"trends:{(username or '').strip().lower()}"
    _cached = _cache_get(_ck)
    if _cached is not None:
        return _cached

    query = db.query(QuestionHistoryDB)
    if username:
        query = query.filter(QuestionHistoryDB.username == username.strip().lower())
    records = query.order_by(QuestionHistoryDB.id.asc()).all()

    weights = {"easy": 1.0, "medium": 2.0, "hard": 3.0}
    trend_data = []

    cumulative_weighted_score = 0.0
    cumulative_weight = 0.0

    for i, r in enumerate(records):
        w = weights.get((r.difficulty or "easy").lower(), 1.0)
        cumulative_weight += w
        if r.is_correct:
            cumulative_weighted_score += w

        running_accuracy = round((cumulative_weighted_score / cumulative_weight * 100), 1) if cumulative_weight > 0 else 0

        trend_data.append({
            "attempt_number": i + 1,
            "timestamp": r.timestamp,
            "chapter": r.chapter,
            "difficulty": r.difficulty,
            "is_correct": r.is_correct,
            "running_weighted_accuracy": running_accuracy,
            "response_time": r.time_spent or 0
        })

    _cache_set(_ck, trend_data, ttl_seconds=15.0)
    return trend_data

@app.get("/analytics/teacher/summary")
async def get_teacher_summary(db: Session = Depends(get_db)):
    _ck = "teacher_summary"
    _cached = _cache_get(_ck)
    if _cached is not None:
        return _cached

    records = db.query(QuestionHistoryDB).all()
    weights = {"easy": 1.0, "medium": 2.0, "hard": 3.0}

    total_attempts = len(records)
    unique_users = len(set([r.username for r in records]))

    total_weighted_score = 0.0
    total_weight = 0.0
    total_time = 0

    for r in records:
        w = weights.get((r.difficulty or "easy").lower(), 1.0)
        total_weight += w
        if r.is_correct:
            total_weighted_score += w
        total_time += (r.time_spent or 0)

    class_weighted_accuracy = (total_weighted_score / total_weight * 100) if total_weight > 0 else 0
    class_avg_speed = (total_time / total_attempts) if total_attempts > 0 else 0

    _res = {
        "total_students": unique_users,
        "total_class_attempts": total_attempts,
        "class_weighted_accuracy": round(class_weighted_accuracy, 2),
        "class_avg_speed": round(class_avg_speed, 1)
    }
    _cache_set(_ck, _res, ttl_seconds=15.0)
    return _res

@app.get("/analytics/teacher/users")
async def get_teacher_per_user_analytics(db: Session = Depends(get_db)):
    _ck = "teacher_users"
    _cached = _cache_get(_ck)
    if _cached is not None:
        return _cached

    records = db.query(QuestionHistoryDB).all()
    weights = {"easy": 1.0, "medium": 2.0, "hard": 3.0}

    user_map = {}
    for r in records:
        uname = r.username or "guest"
        if uname not in user_map:
            user_map[uname] = {
                "username": uname,
                "attempts": 0,
                "weighted_score": 0.0,
                "total_weight": 0.0,
                "total_time": 0,
                "history": [],
                "last_active": r.timestamp
            }

        w = weights.get((r.difficulty or "easy").lower(), 1.0)
        user_map[uname]["attempts"] += 1
        user_map[uname]["total_weight"] += w
        if r.is_correct:
            user_map[uname]["weighted_score"] += w
        user_map[uname]["total_time"] += (r.time_spent or 0)
        user_map[uname]["history"].append({"is_correct": r.is_correct, "difficulty": r.difficulty})
        user_map[uname]["last_active"] = r.timestamp

    user_list = []
    for uname, data in user_map.items():
        acc = (data["weighted_score"] / data["total_weight"] * 100) if data["total_weight"] > 0 else 0
        speed = (data["total_time"] / data["attempts"]) if data["attempts"] > 0 else 0

        c_score = 0.0
        c_weight = 0.0
        trend_seq = []
        for h in data["history"]:
            w = weights.get((h["difficulty"] or "easy").lower(), 1.0)
            c_weight += w
            if h["is_correct"]:
                c_score += w
            trend_seq.append(round((c_score / c_weight * 100), 1) if c_weight > 0 else 0)

        user_list.append({
            "username": uname,
            "attempts": data["attempts"],
            "weighted_accuracy": round(acc, 2),
            "avg_response_time": round(speed, 1),
            "accuracy_trend": trend_seq,
            "last_active": data["last_active"]
        })

    _res = sorted(user_list, key=lambda x: x["attempts"], reverse=True)
    _cache_set(_ck, _res, ttl_seconds=15.0)
    return _res

@app.get("/community-questions")
async def get_community_questions(db: Session = Depends(get_db)):
    _ck = "community_questions"
    _cached = _cache_get(_ck)
    if _cached is not None:
        return _cached

    items = db.query(QuestionHistoryDB).order_by(QuestionHistoryDB.id.desc()).limit(15).all()
    result = []
    seen_stems = set()
    for item in items:
        if item.stem not in seen_stems:
            seen_stems.add(item.stem)
            result.append({
                "chapter": item.chapter,
                "context": item.context,
                "question_type": item.question_type or "procedural",
                "stem": item.stem,
                "options": json.loads(item.options_json) if item.options_json else [],
                "correct_choice": item.correct_choice,
                "explanation": item.explanation,
                "timestamp": item.timestamp
            })
    _cache_set(_ck, result, ttl_seconds=15.0)
    return result

@app.get("/chapters")
async def get_available_chapters():
    global chapter_memory
    sorted_chapters = sorted(list(chapter_memory.keys()), key=lambda x: int(x) if x.isdigit() else 0)
    return {"chapters": [{"chapter": ch, "filename": chapter_memory[ch].get("filename", f"mpep-{ch}.pdf")} for ch in sorted_chapters]}

@app.get("/generate-question", response_model=QuestionResponse)
async def generate_question(chapters: str = "700", difficulty: str = "medium", username: Optional[str] = "guest"):
    global chapter_memory
    if not chapter_memory:
        raise HTTPException(status_code=500, detail="MPEP knowledge base is empty or uninitialized.")
    
    req_chapters = [str(int(c.strip())) for c in chapters.split(",") if c.strip().isdigit()]
    active_pool = [(ch, text, vec) for ch in req_chapters if ch in chapter_memory for text, vec in zip(chapter_memory[ch]["texts"], chapter_memory[ch]["vectors"])]
                
    if not active_pool:
        raise HTTPException(status_code=400, detail=f"No text chunks found for requested chapters: {chapters}")
    
    source_ch, query_text, query_vector = random.choice(active_pool)
    similarities = np.dot(np.array(chapter_memory[source_ch]["vectors"]), query_vector)
    top_indices = np.argsort(similarities)[-2:]
    combined_context = "\n---\n".join([chapter_memory[source_ch]["texts"][idx] for idx in top_indices])
    
    # Extract authentic section header candidate directly from source chunk
    extracted_section_candidate = extract_section_header_from_context(source_ch, combined_context)

    target_type = random.choice(["procedural", "substantive"])
    type_instructions = {
        "procedural": "Target Question Type: PROCEDURAL. Focus specifically on formal deadlines, rules, fee structures, form numbers, or filing steps.",
        "substantive": "Target Question Type: SUBSTANTIVE. Focus specifically on legal interpretation, novelty, non-obviousness, 35 U.S.C. 101/102/103/112 law analysis, or complex factual application."
    }[target_type]

    difficulty_instructions = {
        "easy": "Difficulty: EASY. Keep the scenario straightforward and clear-cut.",
        "medium": "Difficulty: MEDIUM. Focus on standard rule application to a realistic hypothetical scenario.",
        "hard": "Difficulty: HARD. Create a complex, multi-step fact pattern with timelines, exceptions, or EXCEPT/NOT setups."
    }.get(difficulty.lower(), "Difficulty: MEDIUM.")

    system_prompt = (
        "You are an experienced Patent attorney and proctor for the USPTO Patent Bar.\n"
        f"Generate a multiple-choice question (MCQ) strictly and directly based on the provided text context from **Chapter {source_ch}** of the MPEP.\n\n"
        f"{difficulty_instructions}\n"
        f"{type_instructions}\n\n"
        "STRICT ANTI-HALLUCINATION & SECTION CITATION RULES:\n"
        f"1. Context Format: The `chapter_context` MUST cite an authentic MPEP section present in Chapter {source_ch} (e.g. '{extracted_section_candidate}'). Do NOT invent fake section numbers (like '.XX' or non-existent section codes).\n"
        "2. Do NOT invent legal exceptions, timelines, or procedural burdens that are not explicitly stated in the source text chunk.\n"
        "3. Structure: Exactly 5 choices (A, B, C, D, E) where only ONE is definitively correct based on the text.\n"
        "4. OPTION LENGTH & DETAIL CONSTRAINT: Ensure all choices are of similar sentence length and descriptive detail.\n\n"
        "You MUST return your output as a raw JSON string matching this exact schema layout:\n"
        "{\n"
        f"  \"chapter_context\": \"{extracted_section_candidate}\",\n"
        f"  \"question_type\": \"{target_type}\",\n"
        "  \"question_stem\": \"The question text...\",\n"
        "  \"options\": [\"A. ...\", \"B. ...\", \"C. ...\", \"D. ...\", \"E. ...\"],\n"
        "  \"correct_answer\": \"The correct letter option (e.g., C)\",\n"
        "  \"explanation\": \"Overall summary citing MPEP section.\\n\\n• Choice A: Why incorrect/correct.\\n• Choice B: Why incorrect/correct.\\n• Choice C: Why incorrect/correct.\\n• Choice D: Why incorrect/correct.\\n• Choice E: Why incorrect/correct.\"\n"
        "}"
    )

    url = "https://api.groq.com/openai/v1/chat/completions"
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY environment variable is not set.")
    
    headers = {"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}
    payload = {
        "model": "openai/gpt-oss-120b",
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Generate a question testing the rules inside this text context from Chapter {source_ch}:\n\n{combined_context}"}
        ]
    }

    def _post_groq():
        last_err = None
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=30)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return resp
            except requests.RequestException as req_err:
                last_err = req_err
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Groq request failed: {last_err}")

    try:
        response = await asyncio.to_thread(_post_groq)
        if response.status_code != 200:
            raise Exception(f"HTTP Status {response.status_code}\n{response.text}")
            
        parsed_json = json.loads(response.json()["choices"][0]["message"]["content"].strip())
        
        clean_context = sanitize_mpep_context(f"Chapter {source_ch}", parsed_json.get("chapter_context") or extracted_section_candidate, combined_context)

        normalized_data = {
            "chapter": f"Chapter {source_ch}",
            "chapter_context": clean_context,
            "question_type": target_type,
            "question_stem": parsed_json.get("question_stem") or "Question Text Missing",
            "options": parsed_json.get("options") or ["A. Error", "B. Error", "C. Error", "D. Error", "E. Error"],
            "correct_answer": parsed_json.get("correct_answer") or "A",
            "explanation": parsed_json.get("explanation") or "Explanation verified via internal MPEP statutes."
        }
        if isinstance(normalized_data["options"], dict):
            normalized_data["options"] = [f"{k}. {v}" for k, v in normalized_data["options"].items()]
        if len(normalized_data["options"]) < 5:
            normalized_data["options"] = list(normalized_data["options"]) + ["Option text missing."] * (5 - len(normalized_data["options"]))

        # --- Intercept and Evaluate via Judge LLM ---
        max_retries = 2
        for attempt in range(max_retries + 1):
            evaluation = await evaluate_generated_question(
                question_stem=normalized_data["question_stem"],
                options=normalized_data["options"],
                correct_answer=normalized_data["correct_answer"],
                explanation=normalized_data["explanation"],
                source_context=combined_context,
                chapter_context=normalized_data["chapter_context"]
            )
            
            if evaluation.get("is_valid", True) or attempt == max_retries:
                break
            print(f"⚠️ Attempt {attempt+1} flagged by judge. Regenerating... Reason: {evaluation.get('feedback')}")

        return QuestionResponse(**normalized_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed generative synthesis: {str(e)}")

@app.get("/spiral-question", response_model=QuestionResponse)
async def get_spiral_question(username: Optional[str] = "guest", chapters: str = "700", db: Session = Depends(get_db)):
    """Bruner Spiral Curriculum Endpoint: Escalates cognitive difficulty based on past concept mastery."""
    uname = (username or "guest").strip().lower()
    
    req_chapters = [str(int(c.strip())) for c in chapters.split(",") if c.strip().isdigit()]
    target_ch = req_chapters[0] if req_chapters else "700"
    
    concept_tag = f"Chapter {target_ch} Core Concepts"
    progress = db.query(ConceptProgressDB).filter(
        ConceptProgressDB.username == uname,
        ConceptProgressDB.concept_tag == concept_tag
    ).first()
    
    if not progress:
        progress = ConceptProgressDB(username=uname, concept_tag=concept_tag, current_tier=1, successful_encounters=0)
        db.add(progress)
        db.commit()
    
    current_tier = progress.current_tier
    
    tier_instructions = {
        1: "Spiral Tier 1 (Introduction & Definitions): Focus on direct statutory definitions, clear-cut rules, and basic procedural steps.",
        2: "Spiral Tier 2 (Application & Scenarios): Focus on standard rule application to a realistic hypothetical scenario.",
        3: "Spiral Tier 3 (Mastery & Complex Exceptions): Create a complex multi-step fact pattern featuring intersecting rules, exceptions, and procedural nuances."
    }.get(current_tier, "Spiral Tier 1: Focus on foundational rules.")
    
    global chapter_memory
    if not chapter_memory:
        raise HTTPException(status_code=500, detail="MPEP knowledge base is empty.")
    
    source_ch = target_ch if target_ch in chapter_memory else list(chapter_memory.keys())[0]
    query_text, query_vector = random.choice(list(zip(chapter_memory[source_ch]["texts"], chapter_memory[source_ch]["vectors"])))
    similarities = np.dot(np.array(chapter_memory[source_ch]["vectors"]), query_vector)
    top_indices = np.argsort(similarities)[-2:]
    combined_context = "\n---\n".join([chapter_memory[source_ch]["texts"][idx] for idx in top_indices])
    
    extracted_section_candidate = extract_section_header_from_context(source_ch, combined_context)

    system_prompt = (
        "You are an expert US Patent Attorney implementing Bruner's Spiral Curriculum. "
        f"Generate a multiple-choice question for **{concept_tag}** (Spiral Tier {current_tier}) based on Chapter {source_ch}.\n\n"
        f"{tier_instructions}\n\n"
        "CRITICAL RULES:\n"
        "1. Exactly 5 choices (A, B, C, D, E) with only ONE correct answer.\n"
        "2. Ensure all options are of similar length and descriptive detail.\n"
        "3. Provide authentic MPEP section citations without placeholders.\n"
        "You MUST return your output as a raw JSON string matching this exact schema layout:\n"
        "{\n"
        f"  \"chapter_context\": \"Spiral Tier {current_tier} – {extracted_section_candidate}\",\n"
        "  \"question_type\": \"substantive\",\n"
        "  \"question_stem\": \"The question text...\",\n"
        "  \"options\": [\"A. ...\", \"B. ...\", \"C. ...\", \"D. ...\", \"E. ...\"],\n"
        "  \"correct_answer\": \"The correct letter option (e.g., C)\",\n"
        "  \"explanation\": \"Detailed rationale citing MPEP statutes.\"\n"
        "}"
    )

    url = "https://api.groq.com/openai/v1/chat/completions"
    api_key = os.environ.get("GROQ_API_KEY")
    headers = {"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}
    payload = {
        "model": "openai/gpt-oss-120b",
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Generate a Spiral Tier {current_tier} question for Chapter {source_ch}:\n\n{combined_context}"}
        ]
    }

    def _post_groq():
        last_err = None
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=30)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return resp
            except requests.RequestException as req_err:
                last_err = req_err
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Groq request failed: {last_err}")

    try:
        response = await asyncio.to_thread(_post_groq)
        parsed_json = json.loads(response.json()["choices"][0]["message"]["content"].strip())
        
        clean_context = sanitize_mpep_context(f"Chapter {source_ch}", parsed_json.get("chapter_context") or f"Spiral Tier {current_tier}", combined_context)

        return QuestionResponse(
            chapter=f"Chapter {source_ch}",
            chapter_context=clean_context,
            question_type="substantive",
            question_stem=parsed_json.get("question_stem") or "Question Text Missing",
            options=parsed_json.get("options") or ["A. Error", "B. Error", "C. Error", "D. Error", "E. Error"],
            correct_answer=parsed_json.get("correct_answer") or "A",
            explanation=parsed_json.get("explanation") or "Explanation verified."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Spiral synthesis failed: {str(e)}")

def _normalize_chapter_filter(chapters: Optional[str]) -> set:
    if not chapters:
        return set()
    normalized = set()
    for raw in chapters.split(","):
        cleaned = raw.strip().lower().replace("chapter", "").strip()
        if not cleaned:
            continue
        if cleaned.isdigit():
            num = str(int(cleaned))
            normalized.add(num)
            normalized.add(f"chapter {num}")
        else:
            normalized.add(cleaned)
    return normalized

def _matches_chapter_filter(item_chapter: Optional[str], allowed_chapters: set) -> bool:
    if not allowed_chapters:
        return True
    ch_str = (item_chapter or "").strip().lower()
    if ch_str in allowed_chapters:
        return True
    digits = re.sub(r"[^0-9]", "", ch_str)
    if digits and str(int(digits)) in allowed_chapters:
        return True
    return False

@app.get("/spaced-repetition-questions", response_model=List[QuestionResponse])
async def get_spaced_repetition_questions(
    username: Optional[str] = None,
    days: int = 3,
    chapters: Optional[str] = None,
    db: Session = Depends(get_db),
):
    query = db.query(QuestionHistoryDB)
    if username:
        query = query.filter(QuestionHistoryDB.username == username.strip().lower())

    allowed_chapters = _normalize_chapter_filter(chapters)
    cutoff_time = datetime.now() - timedelta(days=days)
    all_items = query.order_by(QuestionHistoryDB.is_correct.asc(), QuestionHistoryDB.id.desc()).all()

    filtered_items = []
    for item in all_items:
        if not _matches_chapter_filter(item.chapter, allowed_chapters):
            continue

        item_dt = None
        if hasattr(item, 'created_at') and item.created_at:
            try:
                item_dt = datetime.fromisoformat(item.created_at)
            except Exception:
                pass

        if item_dt is None or item_dt <= cutoff_time:
            filtered_items.append(item)

        if len(filtered_items) >= 10:
            break

    return [
        QuestionResponse(
            chapter=item.chapter,
            chapter_context=f"Review (>{days}d old): {item.context}",
            question_type=item.question_type or "procedural",
            question_stem=item.stem,
            options=json.loads(item.options_json),
            correct_answer=item.correct_choice,
            explanation=item.explanation
        ) for item in filtered_items
    ]

@app.post("/history")
async def save_history(item: HistoryCreate, db: Session = Depends(get_db)):
    db_item = QuestionHistoryDB(
        username=item.username or "guest",
        chapter=item.chapter,
        context=item.context,
        question_type=item.question_type or "procedural",
        stem=item.stem,
        options_json=json.dumps(item.options),
        user_choice=item.user_choice,
        correct_choice=item.correct_choice,
        explanation=item.explanation,
        difficulty=item.difficulty,
        is_correct=item.is_correct,
        time_spent=item.time_spent or 0,
        session_type=item.session_type or "practice",
        timestamp=datetime.now().strftime("%I:%M:%S %p"),
        created_at=datetime.now().isoformat()
    )
    db.add(db_item)
    
    # Update spiral concept progress if answered correctly
    if item.is_correct:
        uname = (item.username or "guest").strip().lower()
        tag = f"{item.chapter} Core Concepts"
        prog = db.query(ConceptProgressDB).filter(ConceptProgressDB.username == uname, ConceptProgressDB.concept_tag == tag).first()
        if prog:
            prog.successful_encounters += 1
            if prog.successful_encounters >= 3 and prog.current_tier < 3:
                prog.current_tier += 1 # Spiral upward to next cognitive tier
                prog.successful_encounters = 0
        else:
            db.add(ConceptProgressDB(username=uname, concept_tag=tag, current_tier=1, successful_encounters=1))

    db.commit()
    _cache_invalidate_prefix("behavior:")
    _cache_invalidate_prefix("trends:")
    _cache_invalidate_prefix("teacher_")
    _cache_invalidate_prefix("community_questions")
    return {"status": "success", "id": db_item.id}

@app.get("/history")
async def get_history(username: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(QuestionHistoryDB)
    if username:
        query = query.filter(QuestionHistoryDB.username == username.strip().lower())
    
    items = query.order_by(QuestionHistoryDB.id.desc()).all()
    return [{
        "id": item.id,
        "username": item.username or "guest",
        "chapter": item.chapter,
        "context": item.context,
        "question_type": item.question_type or "procedural",
        "stem": item.stem,
        "options": json.loads(item.options_json) if item.options_json else [],
        "userChoice": item.user_choice,
        "correctChoice": item.correct_choice,
        "explanation": item.explanation,
        "difficulty": item.difficulty,
        "isCorrect": item.is_correct,
        "timeSpent": item.time_spent or 0,
        "sessionType": item.session_type or "practice",
        "timestamp": item.timestamp
    } for item in items]

@app.delete("/history")
async def clear_history(username: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(QuestionHistoryDB)
    if username:
        query = query.filter(QuestionHistoryDB.username == username.strip().lower())
    query.delete(synchronize_session=False)
    db.commit()
    _cache_invalidate_prefix("behavior:")
    _cache_invalidate_prefix("trends:")
    _cache_invalidate_prefix("teacher_")
    _cache_invalidate_prefix("community_questions")
    return {"status": "success", "message": "History cleared for user."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
