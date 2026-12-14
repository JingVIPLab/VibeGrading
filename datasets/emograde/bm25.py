"""Standard-library BM25, matching knowledge/knowledge_retrieval.py."""

import math
import re
from collections import Counter


def tokenize(text):
    return re.findall(r"[a-z0-9]+|[一-鿿]", text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.doc_len = [len(doc) for doc in docs]
        self.avgdl = sum(self.doc_len) / len(docs) if docs else 0.0
        self.tf = [Counter(doc) for doc in docs]
        df = Counter()
        for document in self.tf:
            df.update(document.keys())
        self.idf = {
            term: math.log(1 + (len(docs) - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def scores(self, query):
        output = []
        for index, document in enumerate(self.tf):
            score = 0.0
            for term in tokenize(query):
                if term not in document:
                    continue
                tf = document[term]
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * self.doc_len[index] / (self.avgdl or 1.0)
                )
                score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denominator
            output.append(score)
        return output
