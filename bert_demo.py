import truststore
truststore.inject_into_ssl()

from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

texts = [
    "I barely liked it.",
    "It was not bad.",
    "It was fine.",
    "It exceeded expectations."
]

results = classifier(texts)

for text, result in zip(texts, results):
    print(f"Text: {text}")
    print(f"Label: {result['label']}, Score: {result['score']:.4f}")
    #print("|")
    print(">", "-" * 40, "<")
    print("a", 2*"b", "c")
    #print("|")