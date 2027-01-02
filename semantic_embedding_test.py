from sentence_transformers import SentenceTransformer
import torch
# Corpus with example documents
corpus = [
    "Machine learning is a field of study that gives computers the ability to learn without being explicitly programmed.",
    "Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning.",
    "Neural networks are computing systems vaguely inspired by the biological neural networks that constitute animal brains.",
    "Mars rovers are robotic vehicles designed to travel on the surface of Mars to collect data and perform experiments.",
    "The James Webb Space Telescope is the largest optical telescope in space, designed to conduct infrared astronomy.",
    "SpaceX's Starship is designed to be a fully reusable transportation system capable of carrying humans to Mars and beyond.",
    "Global warming is the long-term heating of Earth's climate system observed since the pre-industrial period due to human activities.",
    "Renewable energy sources include solar, wind, hydro, and geothermal power that naturally replenish over time.",
    "Carbon capture technologies aim to collect CO2 emissions before they enter the atmosphere and store them underground.",]

queries = [
    "How do artificial neural networks work?",
    "What technology is used for modern space exploration?",
    "How can we address climate change challenges?",
]

# we embedd the vectors the coprus and also the queries 
# we import the emedding model 
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
#corpus
embedded_corpus = model.encode_document(corpus, convert_to_tensor=True)


#query the problem is we have mupltiple and the goal is to find what the the doc relevent for each one form the query 
for q in queries:
    embedded_q = model.encode_query(q, convert_to_tensor=True)

    # semetic texual semilarty  between q and corpus whole  kept in copus order 
    similarity_scores = model.similarity(embedded_q, embedded_corpus)[0]

    # to take the top k tokens  ereturn a tuple ()
    scores , indexs = torch.topk(similarity_scores, 3)

    print(f"{q} ")
    for score , index in zip(scores, indexs):
        print(f"score : {score}", corpus[index])
        





