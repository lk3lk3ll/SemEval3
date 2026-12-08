from classifier_model import predict_from_sentence

lemma = "click"
sentence = "I clicked on a mouse button"
year = 2000

sense_id, example_sentence = predict_from_sentence(lemma, year, sentence)

print(f"lemma '{lemma}' in sentence '{sentence}'")
print(f"has sense id '{sense_id}' like in sentence '{example_sentence}'")