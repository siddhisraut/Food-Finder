
# Step 1: Import Libraries

import pickle
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from urllib.parse import quote_plus


# Step 2: Create FastAPI App

app = FastAPI(
    title="Food Finder API",
    description="Restaurant Recommendation API",
    version="2.1"
)


# Step 3: Load Model

with open("hybrid_model.pkl", "rb") as file:

    model_data = pickle.load(file)

restaurant_data = model_data["restaurant_data"].copy()

rating_matrix = model_data["rating_matrix"]

user_similarity = model_data["user_similarity"]

content_similarity = model_data["content_similarity"]


# Step 4: Prepare Restaurant Data

restaurant_data["placeID"] = (
    restaurant_data["placeID"].astype(str)
)

for column in ["name", "city", "price", "alcohol", "Rcuisine"]:

    if column not in restaurant_data.columns:

        restaurant_data[column] = "Not Available"

    restaurant_data[column] = (
        restaurant_data[column]
        .fillna("Not Available")
        .astype(str)
    )


# Step 5: Prepare Content Similarity DataFrame

content_similarity_df = pd.DataFrame(
    content_similarity,
    index=restaurant_data["placeID"],
    columns=restaurant_data["placeID"]
)


# Step 6: User Input

class UserInput(BaseModel):

    userID: str


# Step 7: Normalize Scores

def normalize_scores(scores):

    scores = scores.fillna(0)

    minimum = scores.min()

    maximum = scores.max()

    if maximum == minimum:

        return scores * 0

    return (scores - minimum) / (maximum - minimum)


# Step 8: Recommendation Function

@app.post("/recommend")

def recommend_restaurants(user: UserInput):

    user_id = user.userID

    if user_id not in rating_matrix.index:

        raise HTTPException(
            status_code=404,
            detail="Customer ID not found"
        )

    # Content-Based Filtering

    user_ratings = rating_matrix.loc[user_id]

    rated_places = user_ratings[
        user_ratings > 0
    ].index.tolist()

    available_rated_places = [
        place for place in rated_places
        if place in content_similarity_df.index
    ]

    if available_rated_places:

        content_scores = content_similarity_df.loc[
            available_rated_places
        ].mean(axis=0)

    else:

        content_scores = pd.Series(
            0.0,
            index=rating_matrix.columns
        )

    # Collaborative Filtering

    similar_users = user_similarity.loc[user_id].copy()

    similar_users = similar_users.drop(
        index=user_id,
        errors="ignore"
    )

    total_similarity = similar_users.sum()

    if total_similarity > 0:

        collaborative_scores = (
            rating_matrix.loc[similar_users.index].T
            .dot(similar_users)
            / total_similarity
        )

    else:

        collaborative_scores = pd.Series(
            0.0,
            index=rating_matrix.columns
        )

    # Align Scores

    all_places = rating_matrix.columns

    content_scores = content_scores.reindex(
        all_places,
        fill_value=0
    )

    collaborative_scores = collaborative_scores.reindex(
        all_places,
        fill_value=0
    )

    content_scores = normalize_scores(content_scores)

    collaborative_scores = normalize_scores(
        collaborative_scores
    )

    # Hybrid Recommendation

    hybrid_scores = (
        0.5 * content_scores
        + 0.5 * collaborative_scores
    )

    # Remove Already Rated Restaurants

    hybrid_scores = hybrid_scores.drop(
        index=rated_places,
        errors="ignore"
    )

    # Top 10 Recommendations

    top_recommendations = hybrid_scores.sort_values(
        ascending=False
    ).head(10)

    result = pd.DataFrame({
        "placeID": top_recommendations.index.astype(str),
        "Hybrid_Score": top_recommendations.values
    })

    # Add Restaurant Details

    result = pd.merge(
        result,
        restaurant_data.drop_duplicates(
            subset=["placeID"]
        ),
        on="placeID",
        how="left"
    )

    # Google Maps Link

    result["Google_Maps_Link"] = result.apply(
        lambda row:
        "https://www.google.com/maps/search/?api=1&query="
        + quote_plus(
            str(row["name"]) + ", " + str(row["city"])
        ),
        axis=1
    )

    result = result.fillna("Not Available")

    return {
        "userID": user_id,
        "total_recommendations": len(result),
        "recommendations": result.to_dict(
            orient="records"
        )
    }


# Step 9: All Restaurants API

@app.get("/restaurants")

def get_all_restaurants():

    all_restaurants = (
        restaurant_data
        .drop_duplicates(subset=["placeID"])
        .copy()
    )

    # Google Maps Link

    all_restaurants["Google_Maps_Link"] = (
        all_restaurants.apply(
            lambda row:
            "https://www.google.com/maps/search/?api=1&query="
            + quote_plus(
                str(row["name"]) + ", " + str(row["city"])
            ),
            axis=1
        )
    )

    return {
        "total_restaurants": len(all_restaurants),
        "restaurants": all_restaurants.to_dict(
            orient="records"
        )
    }


# Step 10: Home Route

@app.get("/")

def home():

    return {
        "message": "Food Finder API is running"
    }
