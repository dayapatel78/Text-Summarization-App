
from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re

from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

# Initialize FastAPI
app = FastAPI(
    title="Text Summarizer App",
    description="Text Summarization Using T5",
    version="1.0"
)

# Load model and tokenizer
model = T5ForConditionalGeneration.from_pretrained(
    "./save_summary_model"
)

tokenizer = T5Tokenizer.from_pretrained(
    "./save_summary_model"
)

# Select device
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Device:", device)

# Prepare model for inference
model.to(device)
model.eval()

# Template configuration
templates = Jinja2Templates(directory=".")

# Input schema
class DialogueInput(BaseModel):
    dialogue: str


# Clean input text
def clean_data(text: str) -> str:
    text = re.sub(r"\r\n?", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.strip().lower()

    return text


# Generate summary
def summarize_dialogue(dialogue: str) -> str:

    dialogue = clean_data(dialogue)

    # Tokenization
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # Generate summary
    with torch.inference_mode():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            num_beams=4,
            early_stopping=True
        )

    # Decode token IDs into text
    summary = tokenizer.decode(
        targets[0],
        skip_special_tokens=True
    )

    return summary


# Summarization API
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):

    summary = summarize_dialogue(dialogue_input.dialogue)

    return {"summary": summary}


# Homepage
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request}
    )
