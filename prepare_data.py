import base64
import io
import json
import os
import time
from typing import Iterator, Tuple
from itertools import batched
import torch
from transformers import BertTokenizer, BertModel
import Levenshtein
import functools

class LemmaInfo:
    def __init__(self, lemma: str):
        self.lemma = lemma
        self.senses = []
        self.variants = []


class LemmaMetaData:
    lemmas: dict[str, LemmaInfo]

    def __init__(self):
        self.lemmas = {}

    def add_sense(self, lemma: str, sense_id: str):
        if sense_id is None or sense_id == "":
            raise RuntimeError(f"sense <{sense_id}> is empty")
        if ";" in sense_id or "\t" in sense_id:
            raise RuntimeError(f"sense <{sense_id}> contains invalid characters")
        if lemma not in self.lemmas:
            self.lemmas[lemma] = LemmaInfo(lemma)
        if sense_id not in self.lemmas[lemma].senses:
            self.lemmas[lemma].senses.append(sense_id)

    def add_variant(self, lemma: str, variant: str):
        if variant is None or variant == "":
            raise RuntimeError(f"variant <{variant}> is empty")
        if ";" in variant or "\t" in variant:
            raise RuntimeError(f"variant <{variant}> contains invalid characters")
        if lemma not in self.lemmas:
            self.lemmas[lemma] = LemmaInfo(lemma)
        if variant not in self.lemmas[lemma].variants:
            self.lemmas[lemma].variants.append(variant)

    def get_variants(self, lemma: str) -> list[str]:
        return self.lemmas[lemma].variants

    def write(self):
        with open(os.path.join('prepared_data', 'lemmas.txt'), 'w', encoding="utf-8") as f:
            for _, info in self.lemmas.items():
                f.write(info.lemma + ';' + "\t".join(info.senses) + ';' + "\t".join(info.variants) + '\n')

    def read(self):
        self.lemmas = {}
        with open(os.path.join('prepared_data', 'lemmas.txt'), 'r', encoding="utf-8") as f:
            for line in f:
                lemma, senses, variants = line.strip("\n").split(";")
                self.lemmas[lemma] = LemmaInfo(lemma)
                self.lemmas[lemma].senses = senses.split("\t")
                self.lemmas[lemma].variants = variants.split("\t")

# {"lemma": "ablute", "sense_id": "ablute_vb01-8301542", "start": 80, "end": 86, "pos": "VB", "year": 1810, "text": "How oft the tear steals down my cheek, And thro' the pool of grief does weep to ablute My soul with pure delight."}
class OriginalSentence:
    lemma: str
    sense_id: str
    start: int
    end: int
    year: int
    text: str

    def __init__(self, record: dict):
        self.lemma = record["lemma"]
        self.sense_id = record["sense_id"]
        self.start = record["start"]
        self.end = record["end"]
        self.year = record["year"]
        self.text = record["text"]

    def get_lemma_variant(self) -> str:
        return self.text[self.start:self.end]

class TokenizedData:
    lemma: str
    sense_id: str
    year: int
    token_ids: list[int]
    lemma_begin: int
    lemma_end: int

def read_all_data() -> list[OriginalSentence]:
    ret= []
    for root, _, files in os.walk("./generated_sentences"):
        for file in files:
            if file.endswith(".jsonl"):
                with open(os.path.join(root, file), "r") as f:
                    for line in f:
                        record = json.loads(line)
                        sentence = OriginalSentence(record)
                        if sentence.start >= 0 and sentence.end > sentence.start:
                            ret.append(sentence)
    return ret

def write_meta_data(data: list[OriginalSentence]):
    meta = LemmaMetaData()
    for sentence in data:
        try:
            meta.add_sense(sentence.lemma, sentence.sense_id)
            meta.add_variant(sentence.lemma, sentence.get_lemma_variant())
        except RuntimeError as e:
            raise RuntimeError(sentence.text + ": " + str(e))
    meta.write()

def get_word_from_tokens(tokens: list[str], start: int, end: int) -> str:
    ret = ""
    for i in range(start, end):
        token = tokens[i]
        if token.startswith("##"):
            token = token[2:]
        ret += token
    return ret

def generate_tokenized_data(data: list[OriginalSentence], bert_model_name: str) -> Iterator[TokenizedData]:
    tokenizer = BertTokenizer.from_pretrained(bert_model_name)
    # load lemmas
    lemmas = LemmaMetaData()
    lemmas.read()
    for sentence in data:
        # tokenization
        tokenized_txt = tokenizer.tokenize("[CLS] " + sentence.text + " [SEP]")
        if len(tokenized_txt) > 512:
            tokenized_txt = tokenized_txt[:512]
        # get the ids of the tokens
        token_ids = tokenizer.convert_tokens_to_ids(tokenized_txt)
        word_begin = None
        word_end = None
        min_distance = 10000
        # find lemma variant in tokenized sentence
        lemma_variant = sentence.get_lemma_variant()
        for i in range(len(tokenized_txt)):
            if word_begin is not None and word_end is not None:
                break
            for j in range(i + 1, len(tokenized_txt)):
                word = get_word_from_tokens(tokenized_txt, i, j)
                dist = Levenshtein.distance(lemma_variant, word)
                if dist < min_distance:
                    word_begin = i
                    word_end = j
                    min_distance = dist
        if word_begin is None or word_end is None:
            raise RuntimeError(sentence.lemma + " " + sentence.get_lemma_variant() + " s: " + sentence.text + " t: " + str(tokenized_txt))
        result = TokenizedData()
        result.lemma = sentence.lemma
        result.sense_id = sentence.sense_id
        result.year = sentence.year
        result.token_ids = token_ids
        result.lemma_begin = word_begin
        result.lemma_end = word_end
        yield result

def write_training_data(sentence_list: list[OriginalSentence], device: torch.device, bert_model_name: str, batch_size: int = 100):
    # Load pre-trained model with the weights
    model = BertModel.from_pretrained(bert_model_name).to(device)
    # Put the model in "evaluation" mode, meaning feed-forward operation.
    model.eval()
    start_sec = time.time()
    padding_id = BertTokenizer.from_pretrained(bert_model_name).convert_tokens_to_ids(["[PAD]"])
    with open(os.path.join("prepared_data", "data.csv"), "w") as f:
        f.truncate()
        for batch_index, batch in enumerate(batched(generate_tokenized_data(sentence_list, bert_model_name), batch_size)):
            max_len = functools.reduce(max, [len(data.token_ids) for data in batch])
            token_data = [data.token_ids + padding_id * (max_len - len(data.token_ids)) for data in batch]
            token_tensor = torch.tensor(token_data).to(device)
            segment_tensor = torch.full_like(token_tensor, 1).to(device)
            # process sentense
            with torch.no_grad():
                try:
                    outputs = model(input_ids=token_tensor, token_type_ids=segment_tensor)
                except RuntimeError as e:
                    print(token_tensor.shape, segment_tensor.shape)
                    raise e
            hidden_states = outputs.last_hidden_state
            for i, data in enumerate(batch):
                token_embeddings = hidden_states[i]
                lemma_tokens = token_embeddings[data.lemma_begin:data.lemma_end]
                lemma_emb = torch.mean(lemma_tokens, dim=0)
                buffer = io.BytesIO()
                torch.save(lemma_emb, buffer)
                buffer.seek(0)
                lemma_emb_base64: str = base64.b64encode(buffer.read()).decode("ascii")
                if len(lemma_emb_base64) == 0:
                    raise RuntimeError("lemma_emb_base64 empty")
                f.write(data.lemma + ";" + data.sense_id + ";" + str(data.year) + ";" + lemma_emb_base64 + "\n")
            if (batch_index + 1) % 10 == 0:
                elapsed_sec = time.time() - start_sec
                print(f"{(batch_index + 1) * batch_size} of {len(sentence_list)} done, elapsed time: {elapsed_sec} sec.")

# write metadata and training data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {device}")

data = read_all_data()
print(f"Loaded {len(data)} sentences")

write_meta_data(data)
write_training_data(data, device, 'bert-base-uncased')
