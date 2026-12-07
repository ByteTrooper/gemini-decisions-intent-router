"""Labeled utterances for the intent-router evaluation.

Each item: (utterance, expected_intent, optional history).
Keep utterances messy on purpose: a voice agent hears hesitations,
code-switching and STT artifacts, not clean typed sentences.
"""

EVAL_SET = [
    # new_booking
    ("hi i want to book a flight to goa for two people next weekend", "new_booking", None),
    ("can i get a quote for a new broadband connection at my flat", "new_booking", None),
    ("yeah so i need three tickets for the concert on the 20th", "new_booking", None),
    # modify_booking
    ("i need to move my thursday flight to friday morning", "modify_booking", None),
    ("can you add an extra bag to my booking", "modify_booking", None),
    ("my seat selection is wrong, i wanted a window seat not aisle", "modify_booking", None),
    # cancel_booking
    ("i want to cancel my trip to delhi, something came up", "cancel_booking", None),
    ("if i cancel my hotel booking will i get the full refund back", "cancel_booking", None),
    # billing
    ("you charged my card twice for the same order last week", "billing", None),
    ("i still havent received the refund you promised two weeks ago", "billing", None),
    ("why is my bill higher this month, it was 999 before and now its 1400", "billing", None),
    # technical_support
    ("the app keeps crashing whenever i try to make a payment", "technical_support", None),
    ("my internet has been down since yesterday evening", "technical_support", None),
    ("i cant log in, it says invalid otp every single time", "technical_support", None),
    # speak_to_human
    ("get me a real person on the line right now", "speak_to_human", None),
    ("i dont want to talk to a bot, transfer me to an agent please", "speak_to_human", None),
    # other
    ("what time does your office close today", "other", None),
    ("do you guys have a branch in whitefield", "other", None),
    # multi-turn context (history matters)
    ("actually make it two bags instead of one", "modify_booking",
     [{"role": "caller", "text": "hi, i want to add a bag to my booking"},
      {"role": "agent", "text": "Sure, your booking is HX2241. One extra bag?"}]),
    ("yes cancel it, i cant make it anymore", "cancel_booking",
     [{"role": "caller", "text": "i have a flight to mumbai on monday"},
      {"role": "agent", "text": "Found it, 6E-5321. What would you like to do with it?"}]),
]
