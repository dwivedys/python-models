import truststore
truststore.inject_into_ssl()

import torch
from transformers import AutoTokenizer, AutoModel

model_name = "bert-base-uncased"

# get tokenizer and model basis the model_name we are planning to use

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)


sentences = [
    "The movie was bad.",
    "The movie was not bad."
]

inputs = tokenizer(sentences, return_tensors="pt", padding=True)

with torch.no_grad():
    outputs = model(**inputs)

hidden_states = outputs.last_hidden_state

tokens = [tokenizer.convert_ids_to_tokens(ids) for ids in inputs["input_ids"]]

for i, sentence in enumerate(sentences):
    print(f"\nSentence: {sentence}")
    print("Tokens: ", tokens[i])

    bad_index = tokens[i].index("bad")
    print("\nVector for 'bad' (first 10 values):")
    print(hidden_states[i, bad_index, :10])


