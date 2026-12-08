# Text Summarization App

A web-based text summarization application built using Python, T5 Transformer and FastAPI.

## About the Project

This application takes lengthy text or conversations as input and generates a shorter, meaningful summary using a locally saved T5 model.

## Features

- Text input for summarization
- Automatic summary generation
- T5 Transformer model
- FastAPI backend
- Simple web interface

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- T5
- FastAPI
- HTML and CSS
- Jupyter Notebook

## Project Structure

```text
Text-Summarization-App/
├── app.py
├── index.html
├── requirements.txt
├── notebooks/
├── datasets/
├── screenshots/
├── demo/
└── model/
```

## Screenshots

Screenshots of the application will be added here.

## Demo Video

Project demonstration video will be linked here.

## Installation

Clone the repository:

```bash
git clone https://github.com/dayapatel78/Text-Summarization-App.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m uvicorn app:app --reload
```

Open your browser and visit:

`http://127.0.0.1:8000`

**Note:** The saved T5 model must be available locally at the model path configured in `app.py`.

## Author

GitHub: https://github.com/dayapatel78
