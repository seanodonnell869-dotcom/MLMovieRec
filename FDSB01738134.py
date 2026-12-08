# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 17:53:26 2026

@author: seano
"""

#Importing the required libraries
from pymongo import MongoClient
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import confusion_matrix, accuracy_score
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




#80:20 split: 80% of movies for training, 20% held back for testing
rng = np.random.RandomState(42)
test = rng.choice(len(df), size=int(0.2 * len(df)), replace=False)
train = np.setdiff1d(np.arange(len(df)), test)

#tests without genre so genre doesnt make films seem more simmilar than they may be
evalpro = df['Director'].fillna('') + " " + df['Cast'].fillna('') + " " + df['Plot'].fillna('')

evaluatevec = TfidfVectorizer()                                
trainvec = evaluatevec.fit_transform(evalpro.iloc[train])
testvec = evaluatevec.transform(evalpro.iloc[test])

eval_knn = NearestNeighbors(n_neighbors=5, metric="cosine", algorithm="brute")
eval_knn.fit(trainvec)
_, neighbour_rows = eval_knn.kneighbors(testvec)                 

# label for each movie = its first listed genre (assumes genres are separated by commas)
first_genre = df['Genre'].fillna('').str.split(',').str[0].str.strip().str.lower().values

# keep the 6 most common genres in the training data, group everything else as "other"
top_genres = pd.Series(first_genre[train]).value_counts().head(6).index.tolist()
labels = np.array([g if g in top_genres else "other" for g in first_genre])
class_names = top_genres + ["other"]

# predicted genre = most common genre among the 5 neighbours (majority vote)
predicted = []
for row in neighbour_rows:
    votes = labels[train[row]]                                  
    predicted.append(pd.Series(votes).mode()[0])
actual = labels[test]                                            

# confusion matrix: rows = actual genre, columns = predicted genre, diagonal = correct predictions
cm = confusion_matrix(actual, predicted, labels=class_names)
accuracy = accuracy_score(actual, predicted)

# baseline: accuracy if the model always guessed the most common training genre
most_common = pd.Series(labels[train]).mode()[0]
baseline = (actual == most_common).mean()

with st.expander("Model evaluation (confusion matrix)"):
    st.write("Model: K-Nearest Neighbours (k=5, cosine distance) predicting genre from director, cast and plot")
    st.write("Training movies:", len(train), "| Test movies:", len(test))

    # draw the confusion matrix as a heatmap with the counts written in each cell
    fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
    ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks(range(len(class_names)))
    ax_cm.set_yticks(range(len(class_names)))
    ax_cm.set_xticklabels(class_names, rotation=45, ha="right")
    ax_cm.set_yticklabels(class_names)
    ax_cm.set_xlabel("Predicted genre")
    ax_cm.set_ylabel("Actual genre")
    ax_cm.set_title("Confusion matrix")
    for r in range(len(class_names)):
        for c in range(len(class_names)):
            ax_cm.text(c, r, cm[r, c], ha="center", va="center",
                       color="white" if cm[r, c] > cm.max() / 2 else "black")
    fig_cm.tight_layout()
    st.pyplot(fig_cm)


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

            # similarity is 1 - cosine distance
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