# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 17:53:26 2026

@author: seano
"""

#Importing the required libraries
from pymongo import MongoClient
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import streamlit as st


# Creates a Title for GUI
st.title("Movie Recommender Based on 500 movies (KNN Machine Learning)")


#connects to Database and intakes required data
Client = MongoClient('mongodb+srv://seanodonnell869_db_user:Movie@movieset.udjxae1.mongodb.net/')
db = Client['Moviesdb']
collection = db['MoviesData']

# stores data in a dataframe
df = pd.DataFrame(list(collection.find()))

# stores a profile of each movie
profile = df['Genre'].fillna('') + " " + df['Director'].fillna('') + " " + df['Cast'].fillna('') + " " + df['Plot'].fillna('')

# tf-idf gets a vector rating from each profile
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(profile)


#plots each vector and returns the nearest movies when prompted
knn = NearestNeighbors(metric="cosine", algorithm="brute")
knn.fit(feature_vectors)


#model training 80:20 rule, uses 80% for training 
rng = np.random.RandomState(42)
test_idx = rng.choice(len(df), size=int(0.2 * len(df)), replace=False)
train_idx = np.setdiff1d(np.arange(len(df)), test_idx)


eval_vectorizer = TfidfVectorizer()                                  
train_vecs = eval_vectorizer.fit_transform(profile.iloc[train_idx])
test_vecs = eval_vectorizer.transform(profile.iloc[test_idx])

eval_knn = NearestNeighbors(n_neighbors=5, metric="cosine", algorithm="brute")
eval_knn.fit(train_vecs)
_, neighbour_rows = eval_knn.kneighbors(test_vecs)



# Displays text telling the user to choose an option
st.write("Please choose one of the below options: ")
choice = st.radio("Please Choose an option: ", ["Search Through Established Database", "Enter New Movie"], horizontal=True)

# when user selects to search the database it shows a scrollable / searchable drop down of movies
if choice == "Search Through Established Database":
    listTitles = df["Title"]
    choice = st.selectbox("scroll to find movie or type to search", listTitles)

    if choice in df['Title'].values:
        if st.button("Get Recommendations"):
            close_match = df.index[df['Title'] == choice][0]          

            # ask the KNN model for the 51 nearest movies (one of them is the selected movie itself)
            distances, indices = knn.kneighbors(feature_vectors[close_match], n_neighbors=51)

            # similarity = 1 - cosine distance; drop the selected movie itself
            simmilar = [(i, 1 - d) for i, d in zip(indices[0], distances[0]) if i != close_match]
            top50 = simmilar[:50]   # used for the bar chart visualsing

            st.header("Top 5 recommendations: ")
            for n in range(5):
                st.write(n + 1, '---', df.iloc[simmilar[n][0]]['Title'])

            # table that gives the chart its data
            chart_data = pd.DataFrame({"Title": [df.iloc[m[0]]['Title'] for m in top50], "Similarity": [m[1] for m in top50]})
            st.subheader("Top 50 recommendations")
            st.bar_chart(chart_data, x="Title", y="Similarity", horizontal=True, sort="-Similarity")

# when the user chooses to enter a new movie it shows a form
else:
    with st.form("new_movie"):
        title = st.text_input("Title")
        genre = st.text_input("Genre")
        director = st.text_input("Director")
        cast = st.text_input("Cast")
        plot = st.text_area("Plot")
        submitted = st.form_submit_button("Get Recommendations")

        if submitted:
            # build the new movie's feature vector with the same TF-IDF vectorizer
            newpro = title + " " + genre + " " + director + " " + cast + " " + plot
            provec = vectorizer.transform([newpro])

            # ask the KNN model for the 50 nearest movies
            distances, indices = knn.kneighbors(provec, n_neighbors=50)
            simmilar = [(i, 1 - d) for i, d in zip(indices[0], distances[0])]
            top50 = simmilar

            st.header("Top 5 recommendations: ")
            for n in range(5):
                st.write(n + 1, '---', df.iloc[simmilar[n][0]]['Title'])

            chart_data = pd.DataFrame({"Title": [df.iloc[m[0]]['Title'] for m in top50], "Similarity": [m[1] for m in top50]})
            st.subheader("Top 50 recommendations")
            st.bar_chart(chart_data, x="Title", y="Similarity", horizontal=True, sort="-Similarity")