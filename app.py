import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
)

MODEL_PATH = "model.pkl"


# ----------------------------------------------------------------------------
# Loading & caching
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model package...")
def load_package(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner="Preparing movie features...")
def prepare_movies(_pkg_id: str, movies: pd.DataFrame, genre_cols: tuple):
    """Build genre one-hot matrix + year column for every movie."""
    movies = movies.copy()
    movies["genres"] = movies["genres"].fillna("")
    movies["year"] = pd.to_numeric(
        movies["title"].str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce"
    )
    genre_lists = movies["genres"].str.split("|")
    genre_matrix = np.zeros((len(movies), len(genre_cols)), dtype="int8")
    idx = {g: i for i, g in enumerate(genre_cols)}
    for r, gl in enumerate(genre_lists):
        for g in gl:
            if g in idx:
                genre_matrix[r, idx[g]] = 1
    return movies.reset_index(drop=True), genre_matrix


@st.cache_data(show_spinner="Computing rating statistics...")
def rating_stats(_pkg_id: str, ratings: pd.DataFrame):
    counts = ratings["movieId"].value_counts().rename("n_ratings")
    user_counts = ratings["userId"].value_counts()
    return counts, user_counts


@st.cache_data(show_spinner=False)
def user_seen(_pkg_id: str, ratings: pd.DataFrame, user_id: int):
    return set(ratings.loc[ratings["userId"] == user_id, "movieId"].values)


# ----------------------------------------------------------------------------
# Prediction helpers
# ----------------------------------------------------------------------------
def predict_ratings(pkg, user_id: int, movie_ids: np.ndarray, genre_matrix: np.ndarray):
    """Predict the rating a user would give each movie (vectorised)."""
    n = len(movie_ids)
    feature_cols = pkg["feature_columns"]
    genre_cols = pkg["genre_columns"]

    X = pd.DataFrame(0, index=range(n), columns=feature_cols, dtype="float32")
    X["userId"] = user_id
    X["movieId"] = movie_ids
    X[genre_cols] = genre_matrix

    model = pkg["model"]
    if pkg["model_name"] == "NearestNeighbors":
        Xs = pkg["scaler"].transform(X)
        _, ind = model.kneighbors(Xs)
        preds = pkg["nn_train_y"][ind].mean(axis=1)
    else:
        preds = model.predict(X)

    return np.clip(preds, pkg["rating_min"], pkg["rating_max"])


def stars(rating: float) -> str:
    full = int(round(rating))
    return "⭐" * full + "☆" * (5 - full)


def show_movie_cards(df: pd.DataFrame, score_col: str, score_label: str, cols_per_row: int = 3):
    rows = [df.iloc[i : i + cols_per_row] for i in range(0, len(df), cols_per_row)]
    rank = 1
    for chunk in rows:
        cols = st.columns(cols_per_row)
        for col, (_, m) in zip(cols, chunk.iterrows()):
            with col.container(border=True):
                st.markdown(f"**#{rank} &nbsp; {m['title']}**")
                st.caption(m["genres"].replace("|", " • "))
                st.markdown(f"{stars(m[score_col])} &nbsp; **{m[score_col]:.2f}** {score_label}")
                if "n_ratings" in m and not pd.isna(m["n_ratings"]):
                    st.caption(f"{int(m['n_ratings']):,} ratings in dataset")
            rank += 1


# ----------------------------------------------------------------------------
# Guard: model file
# ----------------------------------------------------------------------------
st.title("🎬 Movie Recommendation System")
st.caption("Powered by the MovieLens dataset • content & rating-prediction models")

if not Path(MODEL_PATH).exists():
    st.error(
        f"`{MODEL_PATH}` not found. Run the notebook first (it saves `model.pkl`) "
        "and place the file in the same folder as this `app.py`."
    )
    st.stop()

pkg = load_package(MODEL_PATH)
pkg_id = f"{pkg['model_name']}-{len(pkg['movies_data'])}"
genre_cols = tuple(pkg["genre_columns"])

movies, genre_matrix = prepare_movies(pkg_id, pkg["movies_data"], genre_cols)
counts, user_counts = rating_stats(pkg_id, pkg["ratings_data"])
movies = movies.merge(counts, left_on="movieId", right_index=True, how="left")
movies["n_ratings"] = movies["n_ratings"].fillna(0)

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ Model Info")
    st.metric("Best model", pkg["model_name"])
    c1, c2 = st.columns(2)
    c1.metric("Movies", f"{len(movies):,}")
    c2.metric("Users", f"{user_counts.shape[0]:,}")
    st.metric("Ratings", f"{len(pkg['ratings_data']):,}")
    st.divider()
    st.caption(
        "The model predicts a user's rating for a movie from the user ID, movie ID "
        "and genres. It was trained on a 50k-row sample of ratings, so treat "
        "predictions as indicative rather than precise."
    )

tab_user, tab_similar, tab_predict, tab_explore = st.tabs(
    ["🎯 For a User", "🎞️ Similar Movies", "🔮 Predict a Rating", "📊 Explore"]
)

# ----------------------------------------------------------------------------
# Tab 1: Recommend for a user
# ----------------------------------------------------------------------------
with tab_user:
    st.subheader("Personalised recommendations")
    c1, c2, c3 = st.columns(3)
    max_user = int(user_counts.index.max())
    user_id = c1.number_input("User ID", min_value=1, max_value=max_user, value=1, step=1)
    top_n = c2.slider("Number of recommendations", 3, 30, 9, step=3)
    min_ratings = c3.slider("Minimum ratings a movie must have", 0, 5000, 500, step=50,
                            help="Filters out obscure movies with very few ratings.")

    all_genres = [g for g in genre_cols if g != "(no genres listed)"]
    f1, f2 = st.columns(2)
    chosen_genres = f1.multiselect("Filter by genre (optional)", all_genres)
    ymin, ymax = int(movies["year"].min()), int(movies["year"].max())
    year_range = f2.slider("Release year", ymin, ymax, (1980, ymax))

    if st.button("Get Recommendations", type="primary", key="btn_user"):
        if user_id not in user_counts.index:
            st.warning("This user ID has no ratings in the dataset. Showing results anyway.")
        seen = user_seen(pkg_id, pkg["ratings_data"], int(user_id))

        cand_mask = (
            (movies["n_ratings"] >= min_ratings)
            & (~movies["movieId"].isin(seen))
            & (movies["year"].between(*year_range) | movies["year"].isna())
        )
        for g in chosen_genres:
            cand_mask &= movies["genres"].str.contains(g, regex=False)

        cand = movies[cand_mask]
        if cand.empty:
            st.info("No movies match these filters. Try loosening them.")
        else:
            with st.spinner("Predicting ratings..."):
                preds = predict_ratings(
                    pkg,
                    int(user_id),
                    cand["movieId"].values,
                    genre_matrix[cand.index.values],
                )
            result = cand.assign(predicted=preds).sort_values(
                ["predicted", "n_ratings"], ascending=False
            ).head(top_n)

            st.success(
                f"User **{int(user_id)}** has rated **{len(seen)}** movies. "
                f"Here are {len(result)} movies they haven't seen."
            )
            show_movie_cards(result, "predicted", "predicted")
            with st.expander("View as table"):
                st.dataframe(
                    result[["title", "genres", "predicted", "n_ratings"]]
                    .rename(columns={"predicted": "Predicted rating", "n_ratings": "# ratings"})
                    .reset_index(drop=True),
                    use_container_width=True,
                )

# ----------------------------------------------------------------------------
# Tab 2: Similar movies (content-based, cosine similarity on genres)
# ----------------------------------------------------------------------------
with tab_similar:
    st.subheader("Find movies similar to one you like")
    st.caption("Uses cosine similarity on genre vectors.")

    popular_first = movies.sort_values("n_ratings", ascending=False)
    titles = popular_first["title"].tolist()
    default_idx = titles.index("Toy Story (1995)") if "Toy Story (1995)" in titles else 0

    c1, c2 = st.columns([3, 1])
    selected_title = c1.selectbox("Pick a movie (type to search)", titles, index=default_idx)
    n_similar = c2.slider("How many?", 3, 24, 9, step=3, key="n_similar")
    min_r2 = st.slider("Minimum ratings for similar movies", 0, 5000, 100, step=50, key="min_r2")

    if st.button("Find Similar Movies", type="primary", key="btn_similar"):
        row = movies.index[movies["title"] == selected_title][0]
        v = genre_matrix[row].astype("float32")
        norms = np.linalg.norm(genre_matrix, axis=1).astype("float32")
        denom = norms * (np.linalg.norm(v) or 1.0)
        denom[denom == 0] = 1.0
        sims = genre_matrix.astype("float32") @ v / denom

        out = movies.assign(similarity=sims)
        out = out[(out.index != row) & (out["n_ratings"] >= min_r2)]
        out = out.sort_values(["similarity", "n_ratings"], ascending=False).head(n_similar)

        st.markdown(
            f"**Selected:** {selected_title} — "
            f"{movies.loc[row, 'genres'].replace('|', ' • ')}"
        )
        cols_per_row = 3
        for i in range(0, len(out), cols_per_row):
            cols = st.columns(cols_per_row)
            for col, (_, m) in zip(cols, out.iloc[i : i + cols_per_row].iterrows()):
                with col.container(border=True):
                    st.markdown(f"**{m['title']}**")
                    st.caption(m["genres"].replace("|", " • "))
                    st.progress(float(m["similarity"]), text=f"Similarity {m['similarity']:.0%}")

# ----------------------------------------------------------------------------
# Tab 3: Predict a single rating
# ----------------------------------------------------------------------------
with tab_predict:
    st.subheader("Would this user like this movie?")
    c1, c2 = st.columns([1, 3])
    uid2 = c1.number_input("User ID", min_value=1, max_value=max_user, value=1, step=1, key="uid2")
    title2 = c2.selectbox("Movie", titles, key="title2")

    if st.button("Predict Rating", type="primary", key="btn_predict"):
        row = movies.index[movies["title"] == title2][0]
        pred = float(
            predict_ratings(
                pkg,
                int(uid2),
                movies.loc[[row], "movieId"].values,
                genre_matrix[[row]],
            )[0]
        )
        m1, m2 = st.columns(2)
        m1.metric("Predicted rating", f"{pred:.2f} / 5")
        m2.markdown(f"### {stars(pred)}")
        st.caption(movies.loc[row, "genres"].replace("|", " • "))
        st.progress(min(pred / 5, 1.0))
        if pred >= 4:
            st.success("Highly recommended for this user! 🍿")
        elif pred >= 3:
            st.info("Decent match — worth a watch.")
        else:
            st.warning("Probably not a great match.")

# ----------------------------------------------------------------------------
# Tab 4: Explore
# ----------------------------------------------------------------------------
with tab_explore:
    st.subheader("Dataset overview")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Most rated movies**")
        top = movies.sort_values("n_ratings", ascending=False).head(15)
        st.bar_chart(top.set_index("title")["n_ratings"], horizontal=True)

    with c2:
        st.markdown("**Genre distribution**")
        g_counts = (
            movies["genres"].str.split("|").explode().value_counts().sort_values(ascending=False)
        )
        st.bar_chart(g_counts)

    st.markdown("**Movies released per year**")
    per_year = movies["year"].dropna().astype(int).value_counts().sort_index()
    st.line_chart(per_year)

    st.markdown("**Most active users**")
    st.bar_chart(user_counts.head(15).rename("ratings").to_frame().astype(int).rename_axis("userId"))
