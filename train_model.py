
# Step 1: Import Libraries

import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Step 2: Load Datasets

restaurant = pd.read_csv("geoplaces2.csv")
rating = pd.read_csv("rating_final.csv")
cuisine = pd.read_csv("chefmozcuisine.csv")


# Step 3: Remove Duplicate Records

restaurant = restaurant.drop_duplicates()
rating = rating.drop_duplicates()
cuisine = cuisine.drop_duplicates()


# Step 4: Prepare Restaurant Data

restaurant_data = restaurant[
    ["placeID", "name", "city", "price", "alcohol"]
].copy()

restaurant_data = restaurant_data.drop_duplicates(
    subset=["placeID"]
)


# Step 5: Combine Restaurant Cuisines

food = cuisine.groupby("placeID")["Rcuisine"].apply(
    lambda values: " | ".join(
        values.dropna().astype(str).unique()
    )
).reset_index()

restaurant_data = pd.merge(
    restaurant_data,
    food,
    on="placeID",
    how="left"
)

restaurant_data["Rcuisine"] = restaurant_data[
    "Rcuisine"
].fillna("Unknown")


# Step 6: Create Features

restaurant_data["features"] = (
    restaurant_data["Rcuisine"].astype(str) + " " +
    restaurant_data["city"].astype(str) + " " +
    restaurant_data["price"].astype(str) + " " +
    restaurant_data["alcohol"].astype(str)
)


# Step 7: Content-Based Filtering

tfidf = TfidfVectorizer()

feature_matrix = tfidf.fit_transform(
    restaurant_data["features"]
)

content_similarity = cosine_similarity(
    feature_matrix
)


# Step 8: Collaborative Filtering

rating_matrix = rating.pivot_table(
    index="userID",
    columns="placeID",
    values="rating"
).fillna(0)

user_similarity = cosine_similarity(
    rating_matrix
)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=rating_matrix.index,
    columns=rating_matrix.index
)


# Step 9: Save Model

model_data = {
    "tfidf": tfidf,
    "content_similarity": content_similarity,
    "restaurant_data": restaurant_data,
    "rating_matrix": rating_matrix,
    "user_similarity": user_similarity_df
}

with open("hybrid_model.pkl", "wb") as file:

    pickle.dump(
        model_data,
        file
    )


# Step 10: Display Results

print("Model Training Completed")

print("Restaurant Data Shape:", restaurant_data.shape)

print("Rating Matrix Shape:", rating_matrix.shape)

print("Content Similarity Shape:", content_similarity.shape)

print("User Similarity Shape:", user_similarity_df.shape)

print("Total Restaurants:", restaurant_data["placeID"].nunique())

print("hybrid_model.pkl saved successfully")
