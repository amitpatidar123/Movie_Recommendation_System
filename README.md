# 🎬 Movie Recommendation System

## 📌 About the Project
The Movie Recommendation System is a Machine Learning based project that recommends movies to users based on their preferences and rating patterns.

This project uses different Machine Learning algorithms to predict movie ratings and recommend movies to users.

## 🎯 Objectives
- Build a Movie Recommendation System using Machine Learning.
- Analyze movie ratings and genres.
- Train and compare different ML models.
- Recommend movies based on predicted ratings.
- Create an interactive web application using Streamlit.

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit

## 🤖 Machine Learning Algorithms

1. **Random Forest Regressor** – Predicts movie ratings using multiple decision trees.
2. **XGBoost Regressor** – Uses boosting to improve prediction performance.
3. **Nearest Neighbors** – Finds similar data points and predicts ratings using neighboring records.

## ⚙️ Project Workflow
1. Load the movie and ratings datasets.
2. Perform data preprocessing.
3. Select a sample of rating records.
4. Extract and encode movie genres.
5. Create input features (X) and target variable (y).
6. Split data into training and testing sets.
7. Train three Machine Learning models.
8. Evaluate models using RMSE, MAE and R² Score.
9. Select the best-performing model.
10. Save the model using Pickle.
11. Build a Streamlit web application.

## 📊 Model Evaluation
The models are evaluated using the following metrics:

- **RMSE:** Root Mean Squared Error
- **MAE:** Mean Absolute Error
- **R² Score:** Measures model performance.

The model with the lowest RMSE is selected as the best model.

## 📂 Project Structure

```text
Movie_Recommendation_System/
│
├── app.py
├── model.pkl
├── movies.csv
├── ratings.csv
├── movie_recommendation_system.ipynb
├── requirements.txt
└── README.md
```

## 💻 Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/amitpatidar123/Movie_Recommendation_System.git
```

### 2. Open Project Folder

```bash
cd Movie-Recommendation-System
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

## 🚀 Features
- Movie rating prediction.
- Multiple ML model comparison.
- Personalized movie recommendations.
- Interactive Streamlit interface.

## 🔮 Future Improvements
- Improve recommendation accuracy.
- Add movie posters and descriptions.
- Add movie search functionality.
- Implement collaborative filtering.
- Improve the user interface.

## 👨‍💻 Author
**Amit Patidar**

Machine Learning Project – Movie Recommendation System
