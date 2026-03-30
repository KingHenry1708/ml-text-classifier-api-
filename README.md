# ML Text Classification API

A FastAPI service that classifies text messages as spam or ham using TF-IDF and logistic regression.

## Usage

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Train the model**
```bash
python train.py
```

**3. Run the API**
```bash
uvicorn app:app --reload
```

**4. Test the API**

Open in your browser: http://127.0.0.1:8000/docs

Or run:
```bash
python test.py
```

## Example

Request:
```json
{ "text": "Win a FREE iPhone now!!!" }
```

Response:
```json
{
  "prediction": "spam",
  "confidence": 0.8511,
  "empty_input": false
}
```
