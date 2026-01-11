import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

st.set_page_config(page_title="ChatGPT Sentiment Analysis", layout="wide")

# LOAD DATA
@st.cache_data
def load_data():
    df = pd.read_csv(r"D:\AI SENTIMENT ANALYSIS\chatgpt_style_reviews_dataset.csv")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    return df

df = load_data()

st.title("AI-Powered Sentiment Analysis for ChatGPT Reviews")


# 1. Rating Distribution
st.subheader("Distribution of Review Ratings")
fig, ax = plt.subplots()
sns.countplot(x="rating", data=df, ax=ax)
ax.set_title("Rating Distribution (1–5 Stars)")
st.pyplot(fig)

# 2. Helpful Reviews
st.subheader("Helpful Reviews (Above Threshold)")
threshold = 10

helpful_count = df[df["helpful_votes"] > threshold].shape[0]
not_helpful_count = df.shape[0] - helpful_count

fig, ax = plt.subplots()
ax.pie(
    [helpful_count, not_helpful_count],
    labels=["Helpful", "Not Helpful"],
    autopct="%1.1f%%"
)
ax.set_title("Helpful Reviews Distribution")
st.pyplot(fig)


# 3. Word Clouds
st.subheader("Common Keywords: Positive vs Negative Reviews")

pos_text = " ".join(df[df["rating"] >= 4]["review"])
neg_text = " ".join(df[df["rating"] <= 2]["review"])

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Positive Reviews (4–5 stars)**")
    wc_pos = WordCloud(background_color="white").generate(pos_text)
    fig, ax = plt.subplots()
    ax.imshow(wc_pos)
    ax.axis("off")
    st.pyplot(fig)

with col2:
    st.markdown("**Negative Reviews (1–2 stars)**")
    wc_neg = WordCloud(background_color="black", colormap="Reds").generate(neg_text)
    fig, ax = plt.subplots()
    ax.imshow(wc_neg)
    ax.axis("off")
    st.pyplot(fig)

# 4. Rating Over Time
st.subheader("Average Rating Over Time")

trend = df.groupby(df["date"].dt.to_period("M"))["rating"].mean()
trend.index = trend.index.astype(str)

fig, ax = plt.subplots()
trend.plot(ax=ax)
ax.set_ylabel("Average Rating")
ax.set_xlabel("Month")
ax.set_title("Rating Trend Over Time")
st.pyplot(fig)


# 5. Ratings by Location
st.subheader("Ratings by User Location")

loc_avg = df.groupby("location")["rating"].mean().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10,4))
loc_avg.plot(kind="bar", ax=ax)
ax.set_ylabel("Average Rating")
st.pyplot(fig)

# 6. Platform Comparison
st.subheader("Platform Comparison (Web vs Mobile)")

platform_avg = df.groupby("platform")["rating"].mean()

fig, ax = plt.subplots()
platform_avg.plot(kind="bar", ax=ax)
ax.set_ylabel("Average Rating")
st.pyplot(fig)


# 7. Verified vs Non-Verified
st.subheader("Verified vs Non-Verified Users")

verified_avg = df.groupby("verified_purchase")["rating"].mean()

fig, ax = plt.subplots()
verified_avg.plot(kind="bar", ax=ax)
ax.set_ylabel("Average Rating")
st.pyplot(fig)


# 8. Review Length vs Rating
st.subheader("Review Length per Rating")

fig, ax = plt.subplots()
sns.boxplot(x="rating", y="review_length", data=df, ax=ax)
ax.set_ylabel("Review Length")
st.pyplot(fig)



# 9. Most Common Words in 1-Star Reviews
st.subheader("Common Words in 1-Star Reviews")

one_star_text = " ".join(df[df["rating"] == 1]["review"])

wc_one = WordCloud(background_color="white", colormap="Reds").generate(one_star_text)
fig, ax = plt.subplots()
ax.imshow(wc_one)
ax.axis("off")
st.pyplot(fig)

# 10. Best ChatGPT Version
st.subheader("Average Rating by ChatGPT Version")

version_avg = df.groupby("version")["rating"].mean().sort_values(ascending=False)

fig, ax = plt.subplots()
version_avg.plot(kind="bar", ax=ax)
ax.set_ylabel("Average Rating")
st.pyplot(fig)

