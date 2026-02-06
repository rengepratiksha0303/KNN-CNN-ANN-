import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten

st.set_page_config(page_title="ANN | CNN | KNN App", layout="wide")

st.title("🧠 ANN | CNN | KNN Prediction App")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    target_column = st.selectbox("Select Target Column", df.columns)

    # Drop rows with missing values
    df = df.dropna()

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Encode target if categorical
    if y.dtype == "object":
        le = LabelEncoder()
        y = le.fit_transform(y)

    # Train-test split (NO stratify)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model_type = st.selectbox("Choose Model", ["ANN", "CNN", "KNN"])

    if st.button("Train Model"):
        if model_type == "ANN":
            model = Sequential([
                Dense(64, activation="relu", input_shape=(X_train.shape[1],)),
                Dropout(0.3),
                Dense(32, activation="relu"),
                Dense(1, activation="sigmoid")
            ])

            model.compile(
                optimizer="adam",
                loss="binary_crossentropy",
                metrics=["accuracy"]
            )

            model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

            y_pred = (model.predict(X_test) > 0.5).astype(int)

        elif model_type == "CNN":
            X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
            X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

            model = Sequential([
                Conv1D(32, 3, activation="relu", input_shape=(X_train.shape[1], 1)),
                MaxPooling1D(2),
                Flatten(),
                Dense(64, activation="relu"),
                Dense(1, activation="sigmoid")
            ])

            model.compile(
                optimizer="adam",
                loss="binary_crossentropy",
                metrics=["accuracy"]
            )

            model.fit(X_train_cnn, y_train, epochs=20, batch_size=32, verbose=0)

            y_pred = (model.predict(X_test_cnn) > 0.5).astype(int)

        else:  # KNN
            model = KNeighborsClassifier(n_neighbors=5)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        st.success("✅ Model trained successfully")
        st.metric("Accuracy", f"{acc:.2f}")
