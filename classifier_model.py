import torch
import torch.nn as nn
import math
from prepare_data import LemmaMetaData, SenseInfo, get_bert_tokenizer, get_tokenized_data, get_bert_model, get_lemma_embedding

MODEL_FILENAME = "classifier.mod"

def get_encoded_year(year: int) -> torch.tensor:
    means = [1800, 1850, 1900, 1950, 2000]
    std = 25.0
    year_vec = []
    for mu in means:
        weight = math.exp(-0.5 * ((year - mu) / std) ** 2)
        year_vec.append(weight)
    return torch.tensor(year_vec, dtype=torch.float32)

def get_classifier_input(lemma_emb: torch.tensor, year: int):
    # concat emb and year vector
    return torch.cat((lemma_emb, get_encoded_year(year)), dim=0)

class SenseClassifier(nn.Module):
    def __init__(self, hidden_layers: list[int] = [512, 512]):
        super(SenseClassifier, self).__init__()

        self.metadata = LemmaMetaData()
        self.metadata.read()
        self.input_dim = 773 # bert tensor size + 5 values to coded the year
        self.num_classes = self.metadata.num_senses()
        
        layers = []
        current_dim = self.input_dim
        
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim
            
        layers.append(nn.Linear(current_dim, self.num_classes))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

    def load(self):
        self.load_state_dict(torch.load(MODEL_FILENAME, weights_only=True))

    def save(self):
        torch.save(self.state_dict(), MODEL_FILENAME)

    def get_lemmas_mask(self, lemmas: list[str]) -> torch.tensor:
        ret = torch.zeros(len(lemmas), self.num_classes)
        for i in range(len(lemmas)):
            for j in self.metadata.get_sense_indices(lemmas[i]):
                ret[i][j] = 1.0
        return ret

def load_classifier() -> SenseClassifier:
    model = SenseClassifier()
    model.load()
    return model

classifier = None
bert_tokenizer = None
bert_model = None

def get_metadata() -> LemmaMetaData:
    global classifier
    if classifier is None:
        classifier = load_classifier()
    return classifier.metadata

def predict_from_sentence(lemma: str, year: int, sentence: str) -> tuple[str, str]:
    global classifier
    global bert_tokenizer
    global bert_model
    if classifier is None:
        classifier = load_classifier()
    if bert_tokenizer is None:
        bert_tokenizer = get_bert_tokenizer()
    if bert_model is None:
        bert_model = get_bert_model()
    variants = classifier.metadata.get_variants(lemma)
    found_variant = None
    for word in sentence.split():
        for variant in variants:
            if word.lower() == variant.lower():
                found_variant = variant
    if found_variant == None:
        raise RuntimeError("Lemma not found in sentence")
    token_ids, word_begin, word_end = get_tokenized_data(bert_tokenizer, sentence, word)
    lemma_emb = get_lemma_embedding(bert_model, token_ids, word_begin, word_end)
    input = get_classifier_input(lemma_emb, year)
    output = classifier.forward(input)
    output = torch.exp(output) * torch.squeeze(classifier.get_lemmas_mask([lemma]))
    sense_index = torch.argmax(output)
    sense: SenseInfo = classifier.metadata.get_sense_by_index(sense_index)
    return sense.sense_id, sense.example
