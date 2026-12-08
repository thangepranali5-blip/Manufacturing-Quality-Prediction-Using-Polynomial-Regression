
# Manufacturing Quality Prediction Using Polynomial Regression

## About the Project

This project uses Machine Learning to predict the quality rating of manufactured products using Polynomial Regression.

The main goal of this project is to understand how different manufacturing parameters affect product quality and build a model that can predict the quality rating based on input values.

I have also created a Streamlit web application where users can upload a dataset, view model performance, and make predictions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Machine Learning Algorithm

**Polynomial Regression**

- Polynomial Degree: 3
- Feature Scaling: StandardScaler
- Train-Test Split: 80:20
- Model: Linear Regression

## Project Workflow

1. Import the required Python libraries.
2. Load the manufacturing dataset.
3. Perform data preprocessing.
4. Separate input features and target variable.
5. Split the dataset into training and testing data.
6. Apply feature scaling.
7. Transform features using Polynomial Features.
8. Train the Polynomial Regression model.
9. Evaluate model performance.
10. Create a Streamlit application for predictions.

## Model Evaluation

The model performance is evaluated using:

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## Streamlit Application

The Streamlit application provides the following features:

- Upload manufacturing dataset.
- View dataset information.
- Display model performance metrics.
- Visualize actual vs predicted values.
- Enter new input values.
- Predict manufacturing quality ratings.

## Project Structure

```text
Manufacturing-Quality-Prediction/
│
├── app.py
├── polynomialregression.ipynb
├── manufacturing.csv
├── requirements.txt
└── README.md
```

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 3: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 4: Open the Application

Open the local URL displayed in your terminal.

Usually:

```text
http://localhost:8501
```

Upload your manufacturing CSV dataset and start making predictions.

## Learning Outcomes

Through this project, I learned:

- Data preprocessing and cleaning.
- Feature scaling.
- Polynomial feature transformation.
- Machine Learning model training.
- Model evaluation.
- Data visualization.
- Building a web application using Streamlit.

## Future Improvements

- Compare different Machine Learning algorithms.
- Improve model performance.
- Add more interactive visualizations.
- Deploy the application online.

---

**Thank you for visiting my project!**
