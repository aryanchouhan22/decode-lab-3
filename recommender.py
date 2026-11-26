from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw_skills.csv"

ALIASES = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "dl": "deep learning",
    "js": "javascript",
    "ts": "typescript",
    "cpp": "c++",
    "c plus plus": "c++",
    "postgres": "postgresql",
    "powerbi": "power bi",
    "k8s": "kubernetes",
    "node": "node.js",
    "reactjs": "react",
    "opencv": "opencv",
    "ds": "data structures",
    "aws cloud": "aws",
    "gcp": "google cloud",
}

def normalize_skill(skill: str) -> str:
    """Normalize user-entered skills and common abbreviations."""
    value = re.sub(r"\s+", " ", str(skill).strip().lower())
    return ALIASES.get(value, value)

def load_roles() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required_columns = {
        "role", "category", "description", "required_skills",
        "recommended_tools", "learning_path", "trending_score"
    }
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df.fillna("")

def available_skills(df: pd.DataFrame) -> list[str]:
    skills = set()
    for value in df["required_skills"]:
        for skill in str(value).split(";"):
            if skill.strip():
                skills.add(skill.strip())
    return sorted(skills, key=str.lower)

def recommend_roles(user_skills, top_n=3, df=None):
    """
    Content-based recommendation:
    1. Build one document per job role from its required skills and tools.
    2. Fit TF-IDF on role documents.
    3. Transform the user's skill profile into the same vector space.
    4. Rank roles by cosine similarity.
    """
    df = load_roles() if df is None else df.copy()
    cleaned = []
    for skill in user_skills:
        normalized = normalize_skill(skill)
        if normalized and normalized not in cleaned:
            cleaned.append(normalized)

    if len(cleaned) < 3:
        raise ValueError("Please provide at least three different skills.")

    role_documents = (
        df["required_skills"].astype(str).str.replace(";", " ", regex=False)
        + " "
        + df["recommended_tools"].astype(str).str.replace(";", " ", regex=False)
        + " "
        + df["description"].astype(str)
    ).tolist()

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True
    )
    role_matrix = vectorizer.fit_transform(role_documents)
    user_document = " ".join(cleaned)
    user_vector = vectorizer.transform([user_document])

    scores = cosine_similarity(user_vector, role_matrix).flatten()
    results = df.copy()
    results["similarity_score"] = scores
    results["match_percentage"] = (scores * 100).round(1)
    results = results.sort_values(
        by=["similarity_score", "trending_score"],
        ascending=[False, False]
    )
    return results.head(int(top_n)).reset_index(drop=True)

def trending_roles(top_n=3, df=None):
    """Cold-start fallback when the user has not provided enough preferences."""
    df = load_roles() if df is None else df.copy()
    return df.sort_values("trending_score", ascending=False).head(top_n).reset_index(drop=True)
