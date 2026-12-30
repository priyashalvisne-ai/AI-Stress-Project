import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# SAHAARA — Local NLP Stress-Relief Chatbot (TF-IDF + Memory)
# ============================================================

DATA = {
    "exams": (
        [
            "Exam pressure can make the whole syllabus feel like an emergency, but you only need to handle one piece at a time.",
            "One exam is an event, not a definition of your ability."
        ],
        [
            "Make a must-do / should-do / can-wait list.",
            "Choose one chapter or question type and work on it for 20–30 minutes.",
            "Use active recall or practice questions instead of only rereading.",
            "Protect your sleep instead of trying to cram everything at the last minute."
        ]
    ),
    "marks": (
        [
            "A mark is information about one assessment, not a measurement of your entire worth.",
            "It is okay to be disappointed without deciding that you are incapable."
        ],
        [
            "Separate mistakes caused by knowledge gaps from careless errors.",
            "Make a short error list and revise those areas first.",
            "Ask your teacher about anything you genuinely do not understand."
        ]
    ),
    "study": (
        [
            "You do not need to study perfectly. You need a method you can actually repeat.",
            "A huge syllabus becomes less scary when it becomes one small task."
        ],
        [
            "Write the exact topic you will finish in the next 20–30 minutes.",
            "Keep your phone physically away during the study block.",
            "Take a proper short break instead of scrolling while pretending to study."
        ]
    ),
    "deadlines": (
        [
            "Several deadlines together can make everything feel urgent at once.",
            "The goal is to reduce the pile one task at a time."
        ],
        [
            "Write every deadline down with its actual due date.",
            "Do the nearest important deadline first.",
            "Break a large assignment into the smallest possible first step."
        ]
    ),
    "procrastination": (
        [
            "Procrastination often means the task feels too large or unclear, not that you are lazy.",
            "You do not need motivation before starting."
        ],
        [
            "Use a five-minute start.",
            "Open the exact book, document, or question before starting the timer.",
            "Remove one distraction instead of trying to be perfectly disciplined."
        ]
    ),
    "anxiety": (
        [
            "Anxiety can make a possibility feel like a certainty.",
            "When your body feels stressed, slowing things down can help you think more clearly."
        ],
        [
            "Take a few slow breaths and relax your shoulders.",
            "Write down what you can control and what you cannot.",
            "Do one ordinary grounding activity such as washing your face or walking for 5 minutes."
        ]
    ),
    "sleep": (
        [
            "Poor sleep can make every other stressor feel louder.",
            "Rest is not laziness; it is part of being able to function."
        ],
        [
            "Keep your wake-up time reasonably consistent.",
            "Reduce stimulating screens before bed.",
            "If you cannot sleep for a long time, switch to something quiet instead of checking the clock."
        ]
    ),
    "parents": (
        [
            "Parent pressure can feel intense because their opinion matters to you.",
            "You deserve support while you are figuring things out."
        ],
        [
            "Talk when everyone is calmer, not during an argument.",
            "Show a realistic plan if your parents are worried about your work.",
            "If conversations become overwhelming, involve a trusted teacher or counselor."
        ]
    ),
    "friends": (
        [
            "That sounds hurtful. You deserve friendships where respect goes both ways.",
            "You can care about someone and still decide that their behavior is not okay."
        ],
        [
            "Look at the pattern rather than one isolated moment.",
            "Give yourself time before sending an angry message.",
            "If bullying or harassment is involved, tell a trusted adult."
        ]
    ),
    "overthinking": (
        [
            "Overthinking can feel like problem-solving even when the same thought goes in circles.",
            "A possibility is not the same thing as a fact."
        ],
        [
            "Write the thought down and label it fact, possibility, or fear.",
            "Ask what action is actually available right now.",
            "Do something concrete and ordinary to bring attention back to the present."
        ]
    ),
    "generic": (
        [
            "That sounds like a lot to carry. You do not have to solve everything at once.",
            "A stressful moment can make everything feel urgent, even when only a few things need attention now."
        ],
        [
            "Write the exact problem in one sentence.",
            "Separate what you can control from what you cannot.",
            "Choose one small action you can complete today.",
            "Talk to a trusted adult, teacher, or counselor if it feels like too much to carry alone."
        ]
    )
}

# Training phrases for semantic matching (TF-IDF + Cosine Similarity)
INTENT_EXAMPLES = {
    "exams": ["exam stress", "my board exams are coming", "so scared of the test tomorrow", "failing my paper"],
    "marks": ["got bad marks", "my grades dropped", "disappointed with my result", "low score in test"],
    "study": ["cannot finish the syllabus", "too much to revise", "how should I study", "behind on homework"],
    "deadlines": ["too many assignments due", "backlog piling up", "missed my deadline", "everything is due tomorrow"],
    "procrastination": ["I keep delaying work", "can't bring myself to start", "procrastinating all day", "no motivation to begin"],
    "anxiety": ["feeling super anxious", "having a panic attack", "heart racing", "overwhelmed and nervous"],
    "sleep": ["can't fall asleep", "insomnia before exams", "sleeping too late", "exhausted and no sleep"],
    "parents": ["parents are pressuring me", "argued with mom and dad", "family expectations are too high"],
    "friends": ["fight with my friend", "friends are ignoring me", "classmate being mean or rude"],
    "overthinking": ["cannot stop overthinking", "mind racing at night", "stuck thinking about the worst case"],
}

_corpus = []
_corpus_labels = []
for label, phrases in INTENT_EXAMPLES.items():
    for phrase in phrases:
        _corpus.append(phrase)
        _corpus_labels.append(label)

_vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
_tfidf_matrix = _vectorizer.fit_transform(_corpus)

def safety_check(message: str) -> bool:
    text = message.lower()
    phrases = ["kill myself", "want to die", "end my life", "suicide", "self harm", "self-harm", "hurt myself"]
    return any(p in text for p in phrases)

def safety_response() -> str:
    return (
        "I'm really sorry you're dealing with something this painful. "
        "Please reach out to a trusted adult right now—such as a parent, guardian, teacher, "
        "or school counselor—and try to stay with someone rather than being alone. "
        "If you are in immediate danger, contact your local emergency service or a helpline."
    )

def detect_category(message: str, threshold: float = 0.18):
    user_vec = _vectorizer.transform([message.lower()])
    scores = cosine_similarity(user_vec, _tfidf_matrix)[0]
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])

    if best_score < threshold:
        return "generic", best_score
    return _corpus_labels[best_idx], best_score

def generate_response(message: str, stress_level: str = None, previous_category: str = None):
    if safety_check(message):
        return safety_response(), "safety"

    category, confidence = detect_category(message)
    if category == "generic" and previous_category:
        category = previous_category

    calm, solutions = DATA.get(category, DATA["generic"])
    opening = random.choice(calm)

    stress_note = ""
    if stress_level == "High":
        stress_note = " Your current stress check is on the higher side, so let's focus on reducing the immediate load first."
    elif stress_level == "Moderate":
        stress_note = " Your stress check shows moderate pressure, so tackling one small step first can help."

    chosen = random.sample(solutions, min(3, len(solutions)))
    reply = f"{opening}{stress_note}\n\nHere are a few practical steps you could try:"
    for i, step in enumerate(chosen, 1):
        reply += f"\n{i}. {step}"

    return reply, category
