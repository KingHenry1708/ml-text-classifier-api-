import os
import requests

URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

def test_prediction(session: requests.Session, text: str):
    try:
        response = session.post(URL, json={"text": text}, timeout=5)

        if response.status_code == 200:
            data = response.json()
            prediction = data.get("prediction", "N/A")
            confidence = data.get("confidence", "N/A")
            empty_input = data.get("empty_input", False)
            print(f"Input: {text}")
            print(f"Prediction: {prediction} (confidence: {confidence})")
            if empty_input:
                print("Warning: Empty input - prediction may not be meaningful")
        else:
            print(f"Error {response.status_code}: {response.text}")

    except requests.exceptions.Timeout:
        print(f"Request timed out for input: {text}")
    except requests.exceptions.ConnectionError:
        print("Could not connect to the API. Is the server running?")

    print("-" * 40)


if __name__ == "__main__":
    test_cases = [
        "Congratulations! You have won a free prize",
        "Hey, are we still meeting tomorrow?",
        "Win a FREE iPhone now!!!",
        "Can you call me when you're free?",
        "",          # edge case: empty input
        "a" * 10000, # edge case: very long input
    ]

    with requests.Session() as session:
        for text in test_cases:
            test_prediction(session, text)