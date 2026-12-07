# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 17:53:26 2026

@author: seano
"""
#Importing required libraries 
from pymongo import MongoClient
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st


#Creates a Title for GUI
st.title("Movie Reccomeder Based on 500 movies")


    
#Connect to the online database and intake the required Data
Client=MongoClient('mongodb+srv://seanodonnell869_db_user:Movie@movieset.udjxae1.mongodb.net/')
db= Client['Moviesdb']
collection=db['MoviesData']

#stores data in a dataframe
df= pd.DataFrame(list(collection.find()))


#creates a user profile of each movie, storing it as 1 long string and fillna helps clean the data and stop empty values from breaking program
profile=df['Genre'].fillna('') + " " + df['Director'].fillna('') + " " + df['Cast'].fillna('') + " " + df['Plot'].fillna('')

#tf-idf converter
vectorizer = TfidfVectorizer()

#learns and converts all profile data to a vector and compares movies 
feature_vectors= vectorizer.fit_transform(profile)
similarity = cosine_similarity(feature_vectors, feature_vectors)

#Displays text telling user to chose an option, then gives the option of how to search a movie, buttons displayed beside each other as it looks better
st.write("Please choose one of the below options: ")
choice=st.radio("Please Choose an option: ", ["Search Through Established Database", "Enter New Movie"], horizontal=True)

#when user selects to search the database of movies it displays a drop down scrollable menu of movies, aswell as giving them the option to search for a movie
if choice=="Search Through Established Database":
    listTitles=df["Title"]
    choice=st.selectbox("scroll to find movie or type to search",listTitles)
    
    #when movie has been selected, it finds the row of the selected movie and sorts a list of movies from most simmilar to least
    if choice in df['Title'].values:
        if st.button("Get Reccomendations"):
            close_match = df.index[df['Title']== choice][0]
            scores = list(enumerate(similarity[close_match]))
            simmilar= [s for s in sorted(scores, key=lambda x:x[1], reverse = True)if s[0]!=close_match]
            top50 = simmilar[:50]  #used for the bar graph
            st.header("Top 5 reccomendations: ")
            i=0
        #loops through the top 5 closest movies and displays them
            st.header("Top 5 reccomendations: ")
            for n in range(5):
                st.write(n + 1, '---', df.iloc[simmilar[n][0]]['Title'])
                
                #builds table that gives the chart its data of the top 50 movies, chart displays header and 2 labelled axis aswell as being sorted by most to least popular
            chart_data= pd.DataFrame({"Title": [df.iloc[m[0]]['Title'] for m in top50], "Similarity": [m[1] for m in top50]})
            st.subheader("Top 50 reccomendations")
            st.bar_chart(chart_data, x="Title", y="Similarity",horizontal=True, sort="-Similarity")
                   
    #When user chooses to enter a new movie it displays a form that prompts the user to enter a new movie
else:
    with st.form("new_movie"):
        title= st.text_input("Title")
        genre = st.text_input("Genre")
        director = st.text_input("Director")
        cast = st.text_input("Cast")
        plot = st.text_area("Plot")
        submitted = st.form_submit_button("Get Recommendations")
        #once user clicks get reccomendations it creates a profile of the movie and calculates simmialrity using the tf-idf converter shown earlier
        
        if submitted:
        
            newpro =title + " " + genre + " " + director + " " + cast + " " + plot
            provec = vectorizer.transform([newpro])
            simmilarity=cosine_similarity(provec, feature_vectors).flatten()
        
            scores= list(enumerate(simmilarity))
            simmilar= sorted(scores, key=lambda x:x[1], reverse = True)
            top50 = simmilar[:50]
        
            i=1
            #displays top 5 movies closest to user entered movie aswell as the top 50
            st.header("Top 5 reccomendations: ")
        
            for movies in simmilar:
                index=movies[0]
                movietitle=df[df.index==index]['Title'].values[0]
                if(i<6):
                    st.write(i, '---', movietitle)
                    i+=1
            chart_data= pd.DataFrame({"Title": [df.iloc[m[0]]['Title'] for m in top50], "Similarity": [m[1] for m in top50]})
            st.subheader("Top 50 reccomendations")
            st.bar_chart(chart_data, x="Title", y="Similarity",horizontal=True, sort="-Similarity")