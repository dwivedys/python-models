import truststore
truststore.inject_into_ssl()

from transformers import AutoTokenizer

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

text = "BERT is surprisingly useful for beginners."

encoded = tokenizer(text)

print("Original text:")
print(text)
print()

print("Tokens:")
print(tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
print()

print("Input IDs:")
print(encoded["input_ids"])
print()

print("Attention Mask:")
print(encoded["attention_mask"])