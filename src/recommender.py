import csv
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

@dataclass
class Song:
    """
    Represents a song and its attributes.
    Required by tests/test_recommender.py
    """
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float

@dataclass
class UserProfile:
    """
    Represents a user's taste preferences.
    Required by tests/test_recommender.py
    """
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    likes_acoustic: bool

class Recommender:
    """
    OOP implementation of the recommendation logic.
    Required by tests/test_recommender.py
    """
    def __init__(self, songs: List[Song]):
        self.songs = songs

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        # TODO: Implement recommendation logic
        return self.songs[:k]

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        # TODO: Implement explanation logic
        return "Explanation placeholder"

# Module-level embedding model singleton — loaded once on first call
_embed_model: Optional[SentenceTransformer] = None

def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        print("Loading embedding model (first run only)...")
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model

def _song_to_text(song: Dict) -> str:
    return (
        f"{song['title']} by {song['artist']}: {song['genre']} genre, "
        f"{song['mood']} mood, energy={song['energy']}, "
        f"acousticness={song['acousticness']}, valence={song['valence']}, "
        f"danceability={song['danceability']}, tempo={song['tempo_bpm']}bpm"
    )

def _prefs_to_text(user_prefs: Dict) -> str:
    parts = [
        f"genre: {user_prefs.get('genre', 'any')}",
        f"mood: {user_prefs.get('mood', 'any')}",
    ]
    for feat in ("energy", "acousticness", "valence", "danceability"):
        if feat in user_prefs:
            parts.append(f"{feat}: {user_prefs[feat]}")
    return "Music preferences — " + ", ".join(parts)

def load_songs(csv_path: str) -> List[Dict]:
    """Read a CSV of songs and return each row as a dict with numeric fields converted."""
    int_fields   = {"id", "tempo_bpm"}
    float_fields = {"energy", "valence", "danceability", "acousticness"}

    songs = []
    print(f"Loading songs from {csv_path}...")

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for field in int_fields:
                row[field] = int(row[field])
            for field in float_fields:
                row[field] = float(row[field])
            songs.append(row)
    print(f"Loaded {len(songs)} songs.")
    return songs

def score_song(user_prefs: Dict, song: Dict) -> Tuple[float, List[str]]:
    """Score one song against user preferences and return a weighted total with per-feature reasons."""
    reasons = []
    total = 0.0

    # Categorical features — exact match rule
    genre_score = 1.0 if song["genre"] == user_prefs.get("genre") else 0.0
    genre_contrib = 0.30 * genre_score
    total += genre_contrib
    if genre_score == 1.0:
        reasons.append(f"genre match: {song['genre']} (+{genre_contrib:.2f})")
    else:
        reasons.append(f"genre mismatch: {song['genre']} vs {user_prefs.get('genre')} (+{genre_contrib:.2f})")

    mood_score = 1.0 if song["mood"] == user_prefs.get("mood") else 0.0
    mood_contrib = 0.25 * mood_score
    total += mood_contrib
    if mood_score == 1.0:
        reasons.append(f"mood match: {song['mood']} (+{mood_contrib:.2f})")
    else:
        reasons.append(f"mood mismatch: {song['mood']} vs {user_prefs.get('mood')} (+{mood_contrib:.2f})")

    # Numeric features — inverse absolute distance rule
    numeric_features = [
        ("energy",        0.18),
        ("acousticness",  0.12),
        ("valence",       0.10),
        ("danceability",  0.05),
    ]

    for feature, weight in numeric_features:
        if feature in user_prefs:
            feat_score = 1.0 - abs(user_prefs[feature] - song[feature])
            contrib = weight * feat_score
            total += contrib
            reasons.append(
                f"{feature}: {song[feature]} vs {user_prefs[feature]} pref (+{contrib:.2f})"
            )

    return round(total, 4), reasons

_RAG_SCHEMA = {
    "type": "object",
    "properties": {
        "recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title":   {"type": "string"},
                    "score":   {"type": "number"},
                    "reasons": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "score", "reasons"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["recommendations"],
    "additionalProperties": False,
}

def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5) -> List[Tuple[Dict, float, List[str]]]:
    """
    RAG-powered recommender:
      1. Retrieval  — embed songs + user query, select top candidates by cosine similarity
      2. Augmentation — pass retrieved candidates as context to Claude
      3. Generation — Claude re-ranks candidates and produces natural language reasons
    Returns the same format as the original: List of (song_dict, score, reasons).
    """
    embed_model = _get_embed_model()

    # --- Retrieval ---
    song_texts = [_song_to_text(s) for s in songs]
    song_embs  = embed_model.encode(song_texts, normalize_embeddings=True)
    query_emb  = embed_model.encode([_prefs_to_text(user_prefs)], normalize_embeddings=True)
    similarities = np.dot(song_embs, query_emb.T).flatten()

    candidate_count = min(len(songs), max(k * 2, 8))
    top_indices = np.argsort(similarities)[::-1][:candidate_count]
    candidates = [
        {**songs[i], "retrieval_score": round(float(similarities[i]), 4)}
        for i in top_indices
    ]

    # --- Augmented Generation ---
    client = Anthropic()
    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        output_config={"format": {"type": "json_schema", "schema": _RAG_SCHEMA}},
        system=(
            "You are a music recommendation assistant. Given a user's music preferences and "
            "a list of candidate songs pre-retrieved by semantic embedding similarity, "
            f"select the best {k} matches, rank them by fit, and explain each choice. "
            "For each recommendation provide a score from 0.0 to 1.0 and 2–4 concise reasons."
        ),
        messages=[{
            "role": "user",
            "content": (
                f"User preferences: {json.dumps(user_prefs)}\n\n"
                f"Candidate songs:\n{json.dumps(candidates, indent=2)}"
            ),
        }],
    )

    data   = json.loads(response.content[0].text)
    ranked = data["recommendations"]

    song_by_title = {s["title"]: s for s in songs}
    return [
        (song_by_title[item["title"]], float(item["score"]), list(item["reasons"]))
        for item in ranked[:k]
        if item["title"] in song_by_title
    ]
