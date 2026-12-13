# 🎧 Model Card: Music Recommender Simulation

## 1. Model Name  

**Applied AI Music Recommendation System**

- **Original implementation:** ScoreMatch 1.0 (Rule-Based Recommender)
- **Current implementation:** Semantic Retrieval + LLM Reranking (RAG Pipeline)

---

## 2. Intended Use  

This project explores the design, implementation, and evaluation of an AI-powered music recommendation system. It demonstrates the progression from traditional rule-based recommendation logic to semantic retrieval and large language model (LLM) integration.

The current system accepts a user's music preferences, retrieves relevant songs using SentenceTransformer embeddings and cosine similarity, and uses Anthropic's Claude API to rerank candidates and generate natural-language recommendation explanations.

The project is intended for educational experimentation with recommendation architectures, retrieval-augmented generation (RAG), LLM integration, software testing, and system evaluation. It is not intended for production deployment or as a validated commercial recommendation platform.

The system operates on a fixed song catalog and a user-provided preference profile. It does not learn from listening history, track user behavior, or automatically update preferences over time.

---

## 3. Development History

The project evolved through two primary stages.

### ScoreMatch 1.0 - Rule-Based Recommendation

The original implementation ranked songs using six user preference dimensions: genre, mood, energy, acousticness, valence, and danceability.

Each feature contributed to a weighted score. Genre accounted for 30% of the total, mood for 25%, energy for 18%, acousticness for 12%, valence for 10%, and danceability for 5%.

This approach provided transparent and interpretable recommendations because every feature's contribution could be inspected. However, it relied on exact categorical matches and fixed weights, limiting its ability to recognize nuanced preferences and relationships between different genres or moods.

### Current Implementation - Semantic Retrieval and LLM Integration

The system was expanded into a Retrieval-Augmented Generation (RAG) pipeline using SentenceTransformer embeddings and Claude.

Instead of relying on the original fixed weighted scoring function to determine rankings, the current implementation retrieves candidate songs based on semantic similarity and passes those candidates to Claude for reranking and explanation generation.

The original `score_song()` function remains in the codebase as a separate implementation of the original scoring approach. However, the current `recommend_songs()` function does not call it.

This transition allowed the project to explore the tradeoffs between deterministic, interpretable recommendation logic and more flexible AI-driven approaches.

---

## 4. Architecture and How the Model Works  

The current implementation follows a three-stage RAG pipeline: semantic retrieval, context augmentation, and LLM-based reranking.

### Stage 1: Semantic Retrieval

The system converts the user's preference profile and individual song entries into text representations.

A SentenceTransformer model (all-MiniLM-L6-v2) generates normalized vector embeddings for the user query and each song in the catalog.

Cosine similarity is calculated between the user preference embedding and each song embedding. The system then selects the most semantically relevant candidates.

The candidate pool is determined by the requested number of recommendations (k), using a target of `max(k * 2, 8)` candidates, capped by the total number of songs in the catalog.

This retrieval stage reduces the number of songs passed to the language model while prioritizing candidates that are semantically related to the user's preferences.

### Stage 2: Context Augmentation

The retrieved candidate songs, including their metadata and retrieval similarity scores, are passed to Claude alongside the original user preference profile.

This provides the language model with a focused set of relevant options rather than requiring it to evaluate the entire catalog.

The retrieval scores help preserve information about semantic similarity in the candidate context, although the current implementation does not explicitly require Claude to use them as ranking weights.

### Stage 3: LLM-Based Reranking and Explanation

The system sends the user preferences and retrieved candidates to Anthropic's Claude API.

Claude evaluates the candidates, selects the best matches, and ranks them according to their relevance to the user's stated preferences.

For each recommendation, Claude generates:

- A recommendation score between 0.0 and 1.0.
- Two to four concise natural-language reasons explaining the selection.

The response follows a structured JSON schema containing song titles, scores, and explanations. The application parses the response and maps the recommended titles back to the original song records before returning the final ranked list.

The scores are LLM-generated relevance judgments rather than calibrated probabilities or independently measured accuracy values.

### Original Rule-Based Scoring Function

The original `score_song()` function remains available in `src/recommender.py`.

It calculates a weighted score using exact genre and mood matches and inverse absolute distance for four numeric features:

| Feature | Original Weight |
| ------- | --------------- |
| Genre | 30% |
| Mood | 25% |
| Energy | 18% |
| Acousticness | 12% |
| Valence | 10% |
| Danceability | 5% |
| Total | 100% |

This function also generates feature-level explanations showing how individual preferences contribute to a song's score.

Although retained for comparison and future experimentation, this function is not called by the current `recommend_songs()` implementation and does not determine the current RAG pipeline's final rankings.

---

## 5. Data  

The original song catalog contains 18 songs stored in `data/songs.csv`. 

The catalog includes genres such as pop, rock, lofi, ambient, jazz, synthwave, indie pop, metal, edm, r&b, reggae, and folk. 

Moods categories include happy, chill, intense, focused, relaxed, moody, romantic, uplifting, dark, euphoric, and melancholic. 

The original ScoreMatch 1.0 implementation uses genre, mood, energy, acousticness, valence, and danceability as recommendation features.

The current implementation converts song information and user preferences into text representations before generating semantic embeddings. Consequently, retrieval depends on the quality and descriptive content of those representations.

The dataset was not modified from the starter version during the original implementation. It contains several limitations:

- Only 18 songs are available, restricting recommendation diversity.
- Most genres appear only once or twice.
- Classical, country, hip-hop, and many non-Western music traditions are absent.
- The catalog does not represent the full diversity of musical styles, cultures, or listening preferences.
- The numeric attributes reflect a limited set of music characteristics and may not adequately capture subjective listening experiences.

These limitations affect both the original rule-based implementation and the current semantic retrieval system.

---

## 6. Strengths  

The current architecture offers several advantages over the original implementation.

**Semantic Retrieval**

SentenceTransformer embeddings allow the system to compare user preferences and song descriptions through vector similarity rather than relying exclusively on exact categorical matches.

**LLM-Based Reranking**

Claude evaluates a smaller pool of retrieved candidates and produces a ranked list based on the user's stated preferences. This introduces a more flexible recommendation stage than the original fixed weighted scoring approach.

**Natural-Language Explanations**

Each recommendation includes explanations describing why a song was selected. This makes the output easier to interpret than a ranking that provides only numerical scores.

**Modular Architecture**

The retrieval and generation stages are separated into distinct responsibilities. This makes it easier to experiment with embedding models, retrieval strategies, language models, and recommendation logic independently.

**Reduced Candidate Context**

Retrieving a smaller candidate pool before calling Claude avoids sending the entire catalog to the language model for every request. This can reduce prompt size and associated token costs, although the overall system still depends on embedding computation and external API usage.

**Transparent Original Baseline**

Retaining ScoreMatch 1.0 provides a documented example of deterministic recommendation logic. Its explicit scoring weights and feature-level explanations offer a useful reference point for evaluating alternative recommendation approaches.

---

## 7. Limitations and Bias  

### Catalog Limitations

The catalog is too small to represent most music preferences adequately. With only 18 songs, relevant recommendations may be unavailable regardless of the retrieval or reranking approach.

A limited catalog can also create systematic representation gaps. Users whose preferences involve underrepresented genres or musical traditions may receive less relevant recommendations.

### Semantic Retrieval Limitations

SentenceTransformer embeddings capture semantic relationships between text representations, but semantic similarity does not necessarily correspond to musical similarity or personal enjoyment.

The retrieval stage may overlook songs that would be good recommendations if their descriptions are not sufficiently aligned with the user's preference representation.

Because the current implementation limits the candidate pool before sending results to Claude, relevant songs excluded during retrieval cannot be recovered during reranking.

### LLM Limitations

Claude-generated recommendations and explanations may vary across requests. The model may interpret preferences differently, rank candidates inconsistently, or generate explanations that do not fully reflect the underlying song metadata.

The generated recommendation scores are subjective model outputs and should not be interpreted as objective measures of recommendation quality.

The current implementation also depends on access to the Anthropic API, introducing external service availability, latency, and usage-cost considerations.

### Original Rule-Based Scoring Limitations

The original ScoreMatch 1.0 implementation assigned 55% of its total score to genre and mood matching.

This created a systematic disadvantage for cross-genre listeners. For example, a user who prefers high-energy acoustic folk could receive higher rankings for songs matching the preferred genre, even when another genre offers a closer match across the numeric attributes.

The original implementation also assumed a single fixed preference profile, which cannot represent different listening contexts or changing preferences.

These limitations motivated exploration of semantic retrieval and LLM-based reranking, although the newer architecture introduces its own limitations rather than eliminating recommendation bias entirely.

### Preference Representation

The current system relies on user-provided preference descriptions. Ambiguous, incomplete, or overly broad descriptions can affect embedding quality, retrieval relevance, and the language model's interpretation.

The system does not maintain a persistent user profile or adapt recommendations based on listening behavior.

---

## 8. Evaluation and Testing

The project includes testing of the original rule-based implementation and automated testing of the expanded AI system.

### Original ScoreMatch 1.0 Evaluation

Nine user profiles were tested: three baseline profiles (indie listener, intense listener, and study listener) and six adversarial cases designed to expose edge behavior. 

For the baseline profiles, the expected top result appeared at #1 in all three cases with scores above 0.95. 

The adversarial tests demonstrated several behaviors: 

- **Ghost profile:** A genre and mood absent from the catalog still returned five recommendations without errors. Rankings were determined by numeric proximity, with a maximum possible score of 0.45.
- **Contradictory profile:** A lofi genre preference paired with high-energy numeric preferences consistently ranked lofi songs above alternatives, confirming the influence of categorical weights.
- **Minimal profile:** A profile without numeric fields completed without a `KeyError`, confirming that the scoring function handled missing numeric preferences.
- **All-zeros and all-ones profiles:** Both produced valid outputs without negative scores.

These results demonstrate the original scoring function's predictable behavior and handling of several edge cases. They do not establish the performance or accuracy of the current semantic retrieval and LLM-based pipeline.

### Current AI Pipeline Evaluation

The expanded system includes automated unit tests and adversarial test profiles to examine system behavior and reliability.

Relevant evaluation areas include:

- Whether semantic retrieval returns relevant candidate songs.
- Whether the candidate pool contains songs that align with the user's preferences.
- Whether Claude produces reasonable rankings from the retrieved candidates.
- Whether generated explanations correspond to the recommended songs.
- Whether the system handles unusual or contradictory preference profiles.
- Whether structured responses can be parsed and mapped back to the original catalog.

The existence of automated tests establishes a foundation for evaluating system behavior, but passing tests alone does not demonstrate recommendation accuracy or real-world user satisfaction.

Quantitative evaluation of retrieval relevance, ranking consistency, and recommendation quality remains an area for further development.

---

## 9. Ethical Considerations

Music recommendation systems influence what users discover and which musical styles receive visibility.

A limited or unrepresentative catalog can reinforce existing patterns of underrepresentation by repeatedly prioritizing available genres over those missing from the dataset.

Semantic embedding models and large language models may also reflect biases present in their training data. Their interpretations of genre, mood, and musical descriptions may not represent all cultural perspectives equally.

The system's generated explanations should therefore be treated as descriptions of model-generated judgments, not objective justifications for why a song is necessarily the best recommendation.

Maintaining awareness of catalog diversity, representation, and the limitations of AI-generated rankings is important when developing recommendation systems.

---

## 10. Future Work  

Several improvements could increase the usefulness, reliability, and evaluation quality of the system.

**Expand the Song Catalog**

Increasing the number and diversity of songs would improve coverage across genres, moods, and musical traditions. A larger catalog would also make retrieval and ranking evaluation more meaningful.

**Improve Preference Representation**

Adding additional attributes, such as tempo range, instrumentation, lyrical themes, or listening context, could provide a more complete representation of user preferences.

**Evaluate Retrieval Quality**

Testing alternative embedding models and similarity approaches could help determine which retrieval methods produce the most relevant candidate pools.

**Improve Reranking Evaluation**

Comparing Claude's rankings against human judgments or defined evaluation criteria would provide stronger evidence of recommendation quality and consistency.

**Introduce Recommendation Diversity**

A diversity-aware ranking approach could reduce the tendency for recommendations to cluster around similar songs or genres.

**Explore Adaptive Recommendations**

Incorporating user feedback, such as liked or rejected recommendations, could allow the system to adapt to changing preferences rather than relying entirely on a single static profile.

**Improve Reliability and Reproducibility**

Additional testing could examine API failures, malformed model responses, missing catalog information, and variations in LLM-generated rankings.

---

## 11. Personal Reflection  

The most significant lesson from developing this project was understanding how much recommendation quality depends on architectural choices.

The original ScoreMatch 1.0 implementation made these choices particularly visible. Its fixed weights showed how heavily genre and mood influenced rankings, sometimes overriding numeric similarities that could have represented a better match for a user's preferences.

Moving toward semantic retrieval and LLM-based reranking provided an opportunity to explore a different approach. Rather than relying exclusively on predefined weights, the expanded system uses embedding similarity to identify candidates and a language model to interpret preferences and evaluate those candidates.

However, this evolution also introduced new challenges. Semantic retrieval can exclude relevant songs before reranking, and LLM-generated judgments are not inherently consistent or objectively accurate.

The project reinforced that incorporating more advanced AI models does not automatically eliminate bias or improve recommendation quality. Each component introduces its own assumptions, limitations, and potential failure points.

Building both approaches made the importance of testing, transparency, and thoughtful architectural decisions much clearer. It also demonstrated the value of treating AI development as an iterative process in which different approaches can be compared, evaluated, and improved rather than assuming that a more sophisticated model is always the better solution.
