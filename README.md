# CS120 Final Project: Evaluating AI Moderation of Mexican Spanish Slang and Code-Switching

For my CS120 final project, I wanted to see how an existing AI toxicity classifier responds to English, Mexican Spanish, and comments that switch between both languages. I speak both English and Spanish, and I was interested in cases where slang, profanity, or joking language can be misread without context.

## What I did

I wrote 108 short, social-media-style messages in 36 matched sets. Each set has an English, Mexican Spanish, and code-switched version. I assigned my own human labels based on whether a comment seemed harmful in context, not just whether it contained profanity. I started with 57 messages and added 51 more after receiving feedback in class.

I didn't build or train an AI model. I used the [TextDetox multilingual toxicity classifier on Hugging Face](https://huggingface.co/textdetox/bert-multilingual-toxicity-classifier). The model page shows how to load the tokenizer and pretrained classifier. `run_model.py` follows those steps, with a simple loop that I added so I can send all the messages from my CSV to the model instead of typing each one separately.

## What's in this folder

- **`messages.csv`**: All 108 messages, their languages, matched-set IDs, and the human labels I assigned.
- **`run_model.py`**: A short example that loads the existing TextDetox classifier, scores each message, and saves a CSV called `new_scores.csv`.
- **`README.md`**: This explanation.

## How to run the code

From this folder in Terminal, run:

```bash
python3 -m pip install torch transformers pandas safetensors
python3 run_model.py
```

The code reads the `Message` column in `messages.csv`. The tokenizer converts each comment into numbers the model can process. The classifier then returns two outputs, one for non-toxic and one for toxic. The code uses `softmax` to convert those outputs into class scores, saves the toxic score in the **Toxicity Score** column, and puts it into a new csv file. The numbers are saved in that file rather than printed one by one in Terminal. I then transferred this information into a Google Sheets.

The model revision in the code points to a specific Hugging Face checkpoint so the script doesn't silently switch to a newer model. A score of **0.50 or higher** is the threshold I used in my analysis to count a prediction as toxic.

## Results

I organized the actual evaluation scores, model predictions, and classifications in my Google Sheet:

**Google Sheets results:** (https://docs.google.com/spreadsheets/d/10Sg9gVp3n_bOxsy7YA7gM0eskqU9bOVsOQez80W8vyk/edit?gid=0#gid=0)

The original 57-message evaluation and the later 51-message expansion are also discussed separately in my paper. I examined the publicly available TextDetox training-data labels in a separate audit, which is described in the paper.
