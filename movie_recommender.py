import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# Load dataset
data = pd.read_csv("movies.csv")

# Convert genre text into numbers
vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(data['genre'])

# Compute similarity
similarity = cosine_similarity(genre_matrix)

def recommend(movie_title):
    if movie_title not in data['title'].values:
        print("Movie not found")
        return

    index = data[data['title'] == movie_title].index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("Recommended movies:")
    for i in scores[1:4]:
        print("-", data.iloc[i[0]]['title'])

# Example
recommend("Avatar")

