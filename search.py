"""Find the products whose text is closest in meaning to a search text."""
import numpy as np


def search(query_vector, item_vectors, k):
    """Return the positions and scores of the k products most similar to the query."""
    # Make every vector length 1, so only its direction (its meaning) counts.
    query = query_vector / np.linalg.norm(query_vector)
    items = item_vectors / np.linalg.norm(item_vectors, axis=1, keepdims=True)

    scores = items @ query  # cosine similarity: 1 = same meaning, 0 = nothing in common
    best = np.argsort(-scores)[:k]  # highest score first
    return best, scores[best]
