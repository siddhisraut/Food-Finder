
# Step 1: Import Libraries

import streamlit as st
import pandas as pd
import pickle
import requests
import matplotlib.pyplot as plt
import json
import os


# Step 2: Page Configuration

st.set_page_config(
    page_title="Food Finder",
    page_icon="🍽️",
    layout="wide"
)


# Step 3: Premium Purple-Pink Design

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #fff0f6, #f3e8ff, #e9d5ff);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #581c87, #9333ea, #db2777);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    color: #7e22ce;
}

.sub-title {
    text-align: center;
    color: #9333ea;
    font-size: 18px;
}

.restaurant-card {
    background: white;
    padding: 18px;
    border-radius: 18px;
    border: 1px solid #e9d5ff;
    box-shadow: 0px 4px 15px rgba(126, 34, 206, 0.12);
    margin-bottom: 15px;
}

.stButton button {
    background: linear-gradient(90deg, #9333ea, #db2777);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
}

h1, h2, h3 {
    color: #7e22ce;
}

</style>
""", unsafe_allow_html=True)


# Step 4: Load Trained Model

@st.cache_resource
def load_model():

    with open("hybrid_model.pkl", "rb") as file:
        model = pickle.load(file)

    return model


try:

    model = load_model()

    restaurant_data = model["restaurant_data"].copy()
    rating_matrix = model["rating_matrix"]

except Exception as e:

    st.error("Unable to load hybrid_model.pkl")
    st.error(str(e))
    st.stop()


# Step 5: Prepare Restaurant Data

restaurant_data = restaurant_data.copy()

restaurant_data["placeID"] = (
    restaurant_data["placeID"].astype(str)
)

for column in ["city", "price", "alcohol", "Rcuisine"]:

    if column not in restaurant_data.columns:
        restaurant_data[column] = "Unknown"

    restaurant_data[column] = (
        restaurant_data[column]
        .fillna("Unknown")
        .astype(str)
    )

restaurant_data = restaurant_data.drop_duplicates(
    subset=["placeID"]
)


# Step 6: Food Image Function

def get_food_image(cuisine):

    cuisine = str(cuisine).lower()

    image_list = {

        "indian":
        "https://images.unsplash.com/photo-1585937421612-70a008356fbe",

        "chinese":
        "https://images.unsplash.com/photo-1563245372-f21724e3856d",

        "seafood":
        "https://images.unsplash.com/photo-1559737558-2f5a35f4523b",

        "mexican":
        "https://images.unsplash.com/photo-1551504734-5ee1c4a1479b",

        "italian":
        "https://images.unsplash.com/photo-1579751626657-72bc17010498",

        "default":
        "https://images.unsplash.com/photo-1517248135467-4c7edcad34c4"
    }

    for key, image_url in image_list.items():

        if key != "default" and key in cuisine:
            return image_url

    return image_list["default"]


# Step 7: Restaurant Menu Function

def get_menu_items(cuisine):

    cuisine = str(cuisine).lower().replace(" ", "_")

    menu_data = {

        "indian": [
            "Paneer Butter Masala",
            "Veg Biryani",
            "Butter Naan",
            "Dal Tadka",
            "Masala Dosa"
        ],

        "chinese": [
            "Veg Fried Rice",
            "Hakka Noodles",
            "Manchurian",
            "Spring Rolls",
            "Schezwan Rice"
        ],

        "mexican": [
            "Tacos",
            "Burritos",
            "Quesadilla",
            "Nachos",
            "Mexican Rice"
        ],

        "italian": [
            "Pizza",
            "Pasta",
            "Lasagna",
            "Garlic Bread",
            "Risotto"
        ],

        "seafood": [
            "Fish Curry",
            "Grilled Fish",
            "Prawn Fry",
            "Seafood Rice"
        ],

        "fast_food": [
            "Burger",
            "French Fries",
            "Sandwich",
            "Pizza",
            "Wrap"
        ]

    }

    for key, items in menu_data.items():

        if key in cuisine:
            return items

    return ["Menu details not available"]


# Step 8: Favourite Restaurant Functions

FAVOURITE_FILE = "favourites.json"


def load_favourites():

    if os.path.exists(FAVOURITE_FILE):

        try:

            with open(FAVOURITE_FILE, "r") as file:
                return json.load(file)

        except (json.JSONDecodeError, OSError):

            return []

    return []


def save_favourites():

    with open(FAVOURITE_FILE, "w") as file:

        json.dump(
            st.session_state.favourites,
            file,
            indent=4
        )


if "favourites" not in st.session_state:

    st.session_state.favourites = load_favourites()


def add_favourite(place_id):

    place_id = str(place_id)

    if place_id not in st.session_state.favourites:

        st.session_state.favourites.append(place_id)
        save_favourites()


def remove_favourite(place_id):

    place_id = str(place_id)

    if place_id in st.session_state.favourites:

        st.session_state.favourites.remove(place_id)
        save_favourites()


# Step 9: Restaurant Card Function

def display_restaurant_card(row, key_prefix="restaurant"):

    place_id = str(row.get("placeID", ""))
    name = str(row.get("name", "Restaurant"))
    city = str(row.get("city", "Unknown"))
    cuisine = str(row.get("Rcuisine", "Unknown"))
    price = str(row.get("price", "Unknown"))
    alcohol = str(row.get("alcohol", "Unknown"))

    score = row.get("Hybrid_Score", None)

    image_url = get_food_image(cuisine)

    st.markdown(
        '<div class="restaurant-card">',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1, 2])

    with col1:

        st.image(
            image_url,
            use_container_width=True
        )

    with col2:

        st.subheader("🍴 " + name)

        st.write("📍 City:", city)
        st.write("🍽️ Cuisine:", cuisine)
        st.write("💰 Price:", price)
        st.write("🍹 Alcohol:", alcohol)

        if score is not None:

            try:

                st.write(
                    f"⭐ Hybrid Score: {float(score):.4f}"
                )

            except (ValueError, TypeError):

                pass

        # Restaurant Menu

        with st.expander("🍽️ View Restaurant Menu"):

            menu_items = get_menu_items(cuisine)

            st.markdown("### Popular Food Items")

            for item in menu_items:

                st.write("🍴", item)

            st.caption(
                "Sample dishes based on cuisine. "
                "These are not verified restaurant menus."
            )

        # Favourite Button

        if place_id in st.session_state.favourites:

            if st.button(
                "❤️ Remove Favourite",
                key=f"{key_prefix}_remove_{place_id}"
            ):

                remove_favourite(place_id)
                st.rerun()

        else:

            if st.button(
                "🤍 Add to Favourite",
                key=f"{key_prefix}_add_{place_id}"
            ):

                add_favourite(place_id)
                st.rerun()

        # Google Maps

        maps_url = (
            "https://www.google.com/maps/search/?api=1&query="
            + requests.utils.quote(name + ", " + city)
        )

        st.link_button(
            "📍 View on Google Maps",
            maps_url,
            key=f"{key_prefix}_maps_{place_id}"
        )

    st.markdown("</div>", unsafe_allow_html=True)


# Step 10: Sidebar Navigation

st.sidebar.title("🍽️ Food Finder")

st.sidebar.write(
    "Discover your favourite restaurants"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Find Recommendations",
        "All Restaurants",
        "Favourite Restaurants",
        "Restaurant Analytics",
        "About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.write("Premium Restaurant Discovery")


# Step 11: Home Page

if page == "Home":

    st.markdown(
        '<div class="main-title">🍽️ FOOD FINDER</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Discover Restaurants You Will Love</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Restaurants",
            restaurant_data["placeID"].nunique()
        )

    with col2:

        st.metric(
            "Total Customers",
            rating_matrix.shape[0]
        )

    with col3:

        st.metric(
            "Favourite Restaurants",
            len(st.session_state.favourites)
        )

    st.write("")

    st.image(
        "https://images.unsplash.com/photo-1517248135467-4c7edcad34c4",
        use_container_width=True
    )

    st.markdown("## Welcome to Food Finder!")

    st.write("""
    Food Finder helps you discover restaurants based on your
    preferences and customer rating patterns.

    Explore restaurant recommendations, view all restaurants,
    save your favourite places and analyse restaurant information.
    """)

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            "🍕 Discover restaurants based on your preferences."
        )

    with col2:

        st.info(
            "❤️ Save your favourite restaurants."
        )


# Step 12: Find Recommendations

elif page == "Find Recommendations":

    st.title("🔍 Find Your Restaurants")

    st.write(
        "Select your customer ID to get restaurant recommendations."
    )

    user_ids = rating_matrix.index.astype(str).tolist()

    selected_user = st.selectbox(
        "Select Customer ID",
        user_ids
    )

    if st.button("Get Recommendations"):

        try:

            response = requests.post(
                "http://127.0.0.1:8000/recommend",
                json={"userID": selected_user},
                timeout=30
            )

            if response.status_code == 200:

                result = response.json()

                recommendations = pd.DataFrame(
                    result["recommendations"]
                )

                st.session_state.recommendations = recommendations

                st.success(
                    "Recommendations generated successfully!"
                )

            else:

                st.error(
                    f"API Error: {response.text}"
                )

        except requests.exceptions.RequestException:

            st.error(
                "Cannot connect to FastAPI. "
                "Please start your API using uvicorn main:app --reload."
            )

    if "recommendations" in st.session_state:

        recommendations = (
            st.session_state.recommendations.copy()
        )

        if recommendations.empty:

            st.warning("No recommendations available.")

        else:

            st.markdown("## ✨ Recommended Restaurants")

            # Smart Filters

            st.markdown("### Smart Filters")

            col1, col2 = st.columns(2)

            with col1:

                cities = sorted(
                    recommendations["city"]
                    .fillna("Unknown")
                    .astype(str)
                    .unique()
                )

                selected_city = st.selectbox(
                    "Filter by City",
                    ["All"] + cities
                )

            with col2:

                cuisines = sorted(
                    recommendations["Rcuisine"]
                    .fillna("Unknown")
                    .astype(str)
                    .unique()
                )

                selected_cuisine = st.selectbox(
                    "Filter by Cuisine",
                    ["All"] + cuisines
                )

            col3, col4 = st.columns(2)

            with col3:

                prices = sorted(
                    recommendations["price"]
                    .fillna("Unknown")
                    .astype(str)
                    .unique()
                )

                selected_price = st.selectbox(
                    "Filter by Price",
                    ["All"] + prices
                )

            with col4:

                alcohol_options = sorted(
                    recommendations["alcohol"]
                    .fillna("Unknown")
                    .astype(str)
                    .unique()
                )

                selected_alcohol = st.selectbox(
                    "Alcohol Availability",
                    ["All"] + alcohol_options
                )

            # Apply Filters

            filtered_data = recommendations.copy()

            if selected_city != "All":

                filtered_data = filtered_data[
                    filtered_data["city"].astype(str)
                    == selected_city
                ]

            if selected_cuisine != "All":

                filtered_data = filtered_data[
                    filtered_data["Rcuisine"].astype(str)
                    == selected_cuisine
                ]

            if selected_price != "All":

                filtered_data = filtered_data[
                    filtered_data["price"].astype(str)
                    == selected_price
                ]

            if selected_alcohol != "All":

                filtered_data = filtered_data[
                    filtered_data["alcohol"].astype(str)
                    == selected_alcohol
                ]

            st.write(
                f"Showing {len(filtered_data)} recommended restaurants"
            )

            # Recommended Restaurant Cards

            for index, row in filtered_data.iterrows():

                display_restaurant_card(
                    row,
                    key_prefix="recommended"
                )


# Step 13: All Restaurants

elif page == "All Restaurants":

    st.title("🍽️ Explore All Restaurants")

    all_restaurants = restaurant_data.drop_duplicates(
        subset=["placeID"]
    ).copy()

    st.metric(
        "Total Available Restaurants",
        len(all_restaurants)
    )

    st.write(
        "Explore all restaurants available in the dataset."
    )

    # Search Restaurant

    search_name = st.text_input(
        "🔍 Search Restaurant by Name"
    )

    # City Filter

    cities = sorted(
        all_restaurants["city"].unique().tolist()
    )

    selected_city = st.selectbox(
        "Filter by City",
        ["All"] + cities,
        key="all_city"
    )

    # Cuisine Filter

    cuisines = sorted(
        all_restaurants["Rcuisine"].unique().tolist()
    )

    selected_cuisine = st.selectbox(
        "Filter by Cuisine",
        ["All"] + cuisines,
        key="all_cuisine"
    )

    # Filter Data

    display_data = all_restaurants.copy()

    if search_name:

        display_data = display_data[
            display_data["name"]
            .astype(str)
            .str.contains(
                search_name,
                case=False,
                na=False
            )
        ]

    if selected_city != "All":

        display_data = display_data[
            display_data["city"] == selected_city
        ]

    if selected_cuisine != "All":

        display_data = display_data[
            display_data["Rcuisine"] == selected_cuisine
        ]

    st.write(
        f"Showing {len(display_data)} restaurants"
    )

    if display_data.empty:

        st.warning("No restaurants found.")

    else:

        for index, row in display_data.iterrows():

            display_restaurant_card(
                row,
                key_prefix="all"
            )


# Step 14: Favourite Restaurants

elif page == "Favourite Restaurants":

    st.title("❤️ My Favourite Restaurants")

    if len(st.session_state.favourites) == 0:

        st.info(
            "You have not added any favourite restaurants yet."
        )

    else:

        favourite_data = restaurant_data[
            restaurant_data["placeID"].isin(
                st.session_state.favourites
            )
        ]

        if favourite_data.empty:

            st.warning(
                "Saved favourite restaurants were not found."
            )

        else:

            st.write(
                f"Total Favourite Restaurants: {len(favourite_data)}"
            )

            for index, row in favourite_data.iterrows():

                display_restaurant_card(
                    row,
                    key_prefix="favourite"
                )


# Step 15: Advanced Restaurant Analytics

elif page == "Restaurant Analytics":

    st.title("📊 Advanced Restaurant Analytics")

    total_restaurants = (
        restaurant_data["placeID"].nunique()
    )

    total_customers = rating_matrix.shape[0]

    total_ratings = (
        rating_matrix.astype(bool).sum().sum()
    )

    total_favourites = len(
        st.session_state.favourites
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Restaurants",
        total_restaurants
    )

    col2.metric(
        "Customers",
        total_customers
    )

    col3.metric(
        "Ratings",
        int(total_ratings)
    )

    col4.metric(
        "Favourites",
        total_favourites
    )

    st.markdown("---")

    # City Analytics

    st.subheader("📍 Restaurants by City")

    city_count = (
        restaurant_data["city"]
        .value_counts()
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    city_count.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("City")
    ax.set_ylabel("Number of Restaurants")
    ax.set_title("Top 10 Cities by Restaurant Count")

    plt.xticks(rotation=45)

    st.pyplot(fig)

    plt.close(fig)

    # Cuisine Analytics

    st.subheader("🍕 Cuisine Distribution")

    cuisine_count = (
        restaurant_data["Rcuisine"]
        .value_counts()
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    cuisine_count.plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )

    ax.set_ylabel("")

    st.pyplot(fig)

    plt.close(fig)

    # Price Analytics

    st.subheader("💰 Price Distribution")

    price_count = (
        restaurant_data["price"].value_counts()
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    price_count.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Price Category")
    ax.set_ylabel("Restaurant Count")

    st.pyplot(fig)

    plt.close(fig)

    # Alcohol Analytics

    st.subheader("🍹 Alcohol Availability")

    alcohol_count = (
        restaurant_data["alcohol"].value_counts()
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    alcohol_count.plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )

    ax.set_ylabel("")

    st.pyplot(fig)

    plt.close(fig)

    # Rating Analytics

    st.subheader("⭐ Customer Rating Distribution")

    rating_values = (
        rating_matrix.replace(0, pd.NA).stack()
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    rating_values.value_counts().sort_index().plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of Ratings")
    ax.set_title("Customer Rating Distribution")

    st.pyplot(fig)

    plt.close(fig)

    # Dataset Table

    st.subheader("📋 Restaurant Dataset")

    st.dataframe(
        restaurant_data,
        use_container_width=True
    )


# Step 16: About Page

elif page == "About":

    st.title("ℹ️ About Food Finder")

    st.write("""
    Food Finder is a restaurant recommendation application
    that helps customers discover restaurants.

    The application uses a Hybrid Recommendation System.
    """)

    st.subheader("Recommendation Techniques")

    st.write("1. Content-Based Filtering")

    st.write("2. Collaborative Filtering")

    st.write("3. Hybrid Recommendation")

    st.subheader("Hybrid Formula")

    st.latex(
        r"Hybrid\ Score = 0.5(Content\ Score) + 0.5(Collaborative\ Score)"
    )

    st.info(
        "The Hybrid Score is used to rank recommended restaurants. "
        "It is not a prediction accuracy percentage."
    )

    st.subheader("Main Features")

    st.write("""
    - Restaurant Recommendations
    - All Restaurants
    - Food Images
    - Sample Restaurant Menus
    - Smart Filters
    - Favourite Restaurants
    - Restaurant Analytics
    - Google Maps Navigation
    """)


# Step 17: Footer

st.markdown("---")

st.markdown(
    """
    <p style="text-align:center; color:#9333ea;">
        🍽️ Food Finder | Restaurant Recommendation System
    </p>
    """,
    unsafe_allow_html=True
)
