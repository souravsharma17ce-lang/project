# Insurance Premium Prediction

# Project Overview

Insurance Premium Prediction is a Machine Learning project that predicts the expected insurance charges of a person based on their personal and lifestyle-related information.

The model uses features such as **age, sex, BMI, number of children, smoking status, and region** to estimate the expected insurance premium/charges.

The trained Machine Learning model is integrated with a **FastAPI backend**, and a **Streamlit frontend** can be used to provide a simple interface for users.

# Features

* Predict insurance charges using Machine Learning
* Prediction based on personal and lifestyle information
* FastAPI REST API
* Pydantic input validation
* Streamlit frontend
* Pre-trained model stored using Pickle
* Swagger UI for API testing
* Error handling and input validation

# Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* FastAPI
* Pydantic
* Uvicorn
* Streamlit
* Pickle

# Input Features

The model uses the following features:

| Feature    | Description                    |
| ---------- | ------------------------------ |
| `age`      | Age of the person              |
| `sex`      | Gender of the person           |
| `bmi`      | Body Mass Index                |
| `children` | Number of children/dependents  |
| `smoker`   | Whether the person is a smoker |
| `region`   | Region where the person lives  |

### Example

```text
Age       → 30
Sex       → male
BMI       → 25.5
Children  → 2
Smoker    → no
Region    → southeast
```

These details are provided to the Machine Learning model, which predicts the expected insurance charges.

# Project Workflow

```text
User Details
     ↓
Streamlit Frontend
     ↓
FastAPI API
     ↓
Pydantic Validation
     ↓
Machine Learning Model
     ↓
Predicted Insurance Charges
     ↓
Result Displayed to User
```

## Machine Learning Model

The Machine Learning model is trained using insurance-related data.

The model learns the relationship between the input features:

```text
age
sex
bmi
children
smoker
region
```

and the target variable:

```text
charges
```

After training, the model is saved as a `.pkl` file and loaded into the FastAPI application.

## Project Structure

```text
Insurance-Premium-Prediction/
│
├── model.pkl
├── main.py
├── frontend.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
```

### 2. Navigate to the Project

```bash
cd Insurance-Premium-Prediction
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run FastAPI Backend

Start the FastAPI server using:

```bash
uvicorn main:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Swagger API documentation:

```text
http://127.0.0.1:8000/docs
```

##  Run Streamlit Frontend

Open another terminal and run:

```bash
streamlit run frontend.py
```

The Streamlit application will open in your browser.

## 📡 API Endpoint

### Predict Insurance Premium

```text
POST /predict
```

### Request Body

```json
{
    "age": 30,
    "sex": "male",
    "bmi": 25.5,
    "children": 2,
    "smoker": "no",
    "region": "southeast"
}
```

### Response

```json
{
    "predicted_charges": 4500.25
}
```

The value shown above is only an example. The actual prediction depends on the trained Machine Learning model.

## Data Validation

The FastAPI application uses **Pydantic** to validate user input.

For example:

* `age` must be greater than 0 and less than 120
* `bmi` must be greater than 0
* `children` cannot be negative
* `sex` accepts only `male` or `female`
* `smoker` accepts only `yes` or `no`

This helps prevent invalid data from being passed to the Machine Learning model.

##  Prediction Process

The FastAPI endpoint receives the user's information and creates a Pandas DataFrame:

```python
input_df = pd.DataFrame([{
    "age": data.age,
    "sex": data.sex,
    "bmi": data.bmi,
    "children": data.children,
    "smoker": data.smoker,
    "region": data.region
}])
```

The trained model then makes the prediction:

```python
prediction = INSURENCE.predict(input_df)[0]
```

Finally, the predicted insurance charges are returned to the user:

```json
{
    "predicted_charges": 4500.25
}
```

## Future Improvements

* Deploy the application online
* Add JWT authentication
* Add prediction history
* Connect the application to a database
* Improve the Streamlit user interface
* Compare multiple Machine Learning models
* Improve prediction accuracy

##  Author

NAME = Sourav Sharma
Gmail = souravsharma17ce@gmail.com

| Python | Machine Learning | FastAPI | Streamlit

