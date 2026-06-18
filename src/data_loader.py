from datasets import load_dataset
from src.config import N_DOCS, N_QUERIES, DATASET_NAME


def load_squad():
    """
    Returns:
        docs          — list of N_DOCS context paragraphs
        queries       — list of N_QUERIES questions
        ground_truth  — list of ints; ground_truth[i] is the index in docs
                        that contains the answer to queries[i]
    """
    train = load_dataset(DATASET_NAME)["train"]

    docs    = list(train["context"][:N_DOCS])
    queries = list(train["question"][:N_QUERIES])

    # Each query at position i was written for train["context"][i].
    # Find where that context lives in our docs list (first occurrence).
    ground_truth = [docs.index(train["context"][i]) for i in range(N_QUERIES)]

    return docs, queries, ground_truth
