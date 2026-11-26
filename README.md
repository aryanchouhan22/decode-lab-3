# Tech Stack Recommender

A content-based recommendation system that maps a user's technical skills to relevant career roles and technology stacks.

## Features

- Accepts at least three technical skills.
- Uses a custom `raw_skills.csv` dataset containing career roles, required skills, tools, descriptions, learning paths, and a simple trending score.
- Uses TF-IDF to convert text into numerical vectors.
- Uses cosine similarity to rank career-role matches.
- Returns configurable Top-N recommendations (Top 3 by default).
- Includes a trending-role fallback for new users (cold-start handling).
- Provides an interactive Streamlit interface.

## Project structure

```text
tech_stack_recommender/
├── app.py
├── recommender.py
├── requirements.txt
├── README.md
└── data/
    └── raw_skills.csv
```

## Setup in VS Code

### 1. Open the project folder

Open `tech_stack_recommender` in VS Code.

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`. Open it in your browser.

## Test input

Try selecting these skills:

- Python
- Machine Learning
- SQL
- Pandas
- Scikit-learn

Expected high-relevance roles include Data Scientist and Machine Learning Engineer. Exact rankings depend on the contents of the dataset and TF-IDF weighting.

## Algorithm

1. Each job role is represented by its required skills, recommended tools, and description.
2. `TfidfVectorizer` converts the role documents into TF-IDF vectors.
3. The user's skills are transformed using the same fitted vectorizer.
4. `cosine_similarity` calculates the similarity between the user vector and every role vector.
5. Results are sorted by similarity score and the requested Top-N are returned.

## Dataset

`data/raw_skills.csv` is a custom educational dataset created for this assignment. It is not an externally collected job-market dataset. The `trending_score` is a demonstration value used only for cold-start fallback and tie-breaking.

## Important interpretation

A match percentage is cosine similarity multiplied by 100. It indicates text/skill alignment within this dataset; it is not a hiring probability or a guarantee of job suitability.

## Limitations and future improvements

- Expand and validate the dataset using current job descriptions.
- Add proficiency levels and years of experience.
- Add user feedback to improve recommendations.
- Add location, education, and career-goal preferences.
- Evaluate recommendations with a labelled test set and ranking metrics such as Precision@K.
