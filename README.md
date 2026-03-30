ML Text Classification API

A FastAPI-based backend service that classifies text messages as spam or ham using a machine learning model built with TF-IDF and logistic regression.

Usage:

1. Install dependencies
pip install -r requirements.txt

2. Train the model
python train.py

3. Run the API
uvicorn app:app --reload

4. Test the API
Open in your browser: http://127.0.0.1:8000/docs
OR
Run: python test.py

Example request:
{
  "text": "Win a FREE iPhone now!!!"
}

Example response:
{
  "prediction": "spam",
  "confidence": 0.8511,
  "empty_input": false
}
