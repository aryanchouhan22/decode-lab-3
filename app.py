import streamlit as st
from recommender import load_roles, available_skills, recommend_roles, trending_roles

st.set_page_config(
    page_title="Tech Stack Recommender",
    page_icon="🧭",
    layout="wide"
)

st.title("🧭 Tech Stack Recommender")
st.caption("Discover career paths and technology stacks aligned with your skills.")

try:
    roles_df = load_roles()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

all_skills = available_skills(roles_df)

with st.sidebar:
    st.header("About this project")
    st.write(
        "A content-based recommendation system that uses TF-IDF "
        "vectorization and cosine similarity to match skills with career roles."
    )
    st.divider()
    st.write("**Recommendation pipeline**")
    st.write("1. Skill input")
    st.write("2. TF-IDF vectorization")
    st.write("3. Cosine similarity")
    st.write("4. Ranking and Top-N filtering")

st.subheader("1. Tell us about your skills")
st.write("Select at least three skills. You can also type skills that are not in the list.")

selected_skills = st.multiselect(
    "Choose your technical skills",
    options=all_skills,
    help="Example: Python, SQL, Machine Learning"
)

typed_skills = st.text_input(
    "Add other skills (comma-separated)",
    placeholder="Example: Git, Linux, PyTorch"
)

col1, col2 = st.columns([1, 1])
with col1:
    top_n = st.slider("Number of recommendations", min_value=1, max_value=10, value=3)
with col2:
    st.write("")
    st.write("")
    recommend_button = st.button("Find my best-fit roles", type="primary", use_container_width=True)

typed_list = [item.strip() for item in typed_skills.split(",") if item.strip()]
user_skills = list(dict.fromkeys(selected_skills + typed_list))

if recommend_button:
    if len(user_skills) < 3:
        st.warning("Please select or enter at least three different skills.")
    else:
        try:
            results = recommend_roles(user_skills, top_n=top_n, df=roles_df)
            st.session_state["results"] = results
            st.session_state["user_skills"] = user_skills
        except Exception as exc:
            st.error(f"Recommendation failed: {exc}")

if "results" in st.session_state:
    st.divider()
    st.subheader("2. Your recommended career paths")
    st.write("Your selected skills:", ", ".join(st.session_state["user_skills"]))

    results = st.session_state["results"]
    for index, row in results.iterrows():
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"### {index + 1}. {row['role']}")
                st.caption(f"{row['category']} · {row['description']}")
            with right:
                st.metric("Skill match", f"{row['match_percentage']}%")
            st.markdown("**Required skills**")
            st.write(", ".join(str(row["required_skills"]).split(";")))
            st.markdown("**Suggested technology stack**")
            st.write(", ".join(str(row["recommended_tools"]).split(";")))
            st.markdown("**Suggested next steps**")
            st.write(row["learning_path"])

    st.caption(
        "Match percentage is cosine similarity multiplied by 100. "
        "It measures textual skill alignment, not the probability of getting a job."
    )

with st.expander("New user? Explore trending career paths (cold-start fallback)"):
    st.write(
        "When a new user has not supplied enough skills, the system can show "
        "popular roles as a starting point. This follows the assignment's "
        "cold-start fallback concept."
    )
    popular = trending_roles(top_n=5, df=roles_df)
    st.dataframe(
        popular[["role", "category", "description", "trending_score"]],
        use_container_width=True,
        hide_index=True
    )

with st.expander("How does the recommendation engine work?"):
    st.markdown("""
    - **Content-based filtering:** compares the user's skills with job-role attributes.
    - **TF-IDF:** converts role descriptions, required skills, and tools into weighted vectors.
    - **Cosine similarity:** calculates the angle-based similarity between the user vector and each role vector.
    - **Ranking:** sorts roles by similarity and returns the Top-N results.
    """)
