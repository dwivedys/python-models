import truststore

truststore.inject_into_ssl()

import torch 
from transformers import AutoTokenizer, AutoModel

model_name = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

sentences = [
    "He sat on the banks of ganges.",
    "banks have become a pain to visit."
]

# split the sentences into tokens
inputs = tokenizer(sentences, return_tensors="pt", padding=True)

print("input keys: ")
print(inputs.keys())
print(inputs)


with torch.no_grad():
    outputs = model(**inputs) #pass the inputs tokens array to base model

hidden_states = outputs.last_hidden_state

tokens = [tokenizer.convert_ids_to_tokens(ids) for ids in inputs["input_ids"]]

for i, sentence in enumerate(sentences):
    print(f"\nSentence: {sentence}")
    print(f"Tokens: {tokens[i]}")

    banks_index = tokens[i].index("banks")
    print("\nVector for 'banks' (first 10 values):")
    print(hidden_states[i, banks_index, :10])


