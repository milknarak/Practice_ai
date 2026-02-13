# Import necessary libraries
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')

# Load your data into a DataFrame
df = pd.read_csv('example_data.csv')

# Display the original data
print("Original Data:")
print(df)

# Introduce missing values for testing
df_with_missing = df.copy()
df_with_missing['numeric_column'].iloc[1:3] = np.nan
df_with_missing['text_column'].iloc[3:5] = np.nan

# Check for missing values in the new DataFrame
missing_values_with_missing = df_with_missing.isnull().sum()
print("\nColumns with missing values in the new DataFrame:")
print(missing_values_with_missing[missing_values_with_missing > 0])

# Replace missing values in numeric columns with the mean
numeric_columns = df_with_missing.select_dtypes(include=[np.number]).columns
df_with_missing[numeric_columns] = df_with_missing[numeric_columns].fillna(df_with_missing[numeric_columns].mean())

# Remove duplicate rows
df_with_missing.drop_duplicates(inplace=True)

# Convert a column to datetime format
df_with_missing['date_column'] = pd.to_datetime(df_with_missing['date_column'])

# Identify and handle outliers using z-score
from scipy.stats import zscore
z_scores = np.abs(zscore(df_with_missing['numeric_column']))
df_no_outliers = df_with_missing[(z_scores < 3)]

# One-hot encoding for categorical variables
df_encoded = pd.get_dummies(df_with_missing, columns=['categorical_column'])

# Clean text data
stop_words = set(stopwords.words('english'))
df_with_missing['text_column'] = df_with_missing['text_column'].apply(lambda x: ' '.join([word for word in word_tokenize(str(x)) if word.lower() not in stop_words]))

# Save the cleaned data to a new CSV file
df_with_missing.to_csv('cleaned_example_data_with_missing.csv', index=False)
